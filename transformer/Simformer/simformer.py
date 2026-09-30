import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Add, Softmax, LayerNormalization, Reshape, Permute,
)
from tensorflow.keras.optimizers import Adam

from qkeras import QDense, QActivation, quantized_bits, quantized_relu
from aie4ml.simulation import read_aie_report
import hls4ml
from keras.utils import plot_model

# Custom layers (QMatMul) + their hls4ml/AIE registration.
# The AIE backend keeps this multi-head-attention architecture intact and lowers
# the batched 4-D QMatMul into per-head rank-2 matmul instances automatically.
from aie_vit_ext import QMatMul, register_aie_vit_extensions
register_aie_vit_extensions()

np.random.seed(42)
tf.random.set_seed(42)


PLATFORM = 'xilinx_vek280_base_202520_1'

# Base name; a "_s{SEQ_LEN}_d{EMBED_DIM}_h{NUM_HEADS}" suffix is appended once the
# config constants are defined, so the project dir always reflects the real shapes.
# === SIMformer: 1 layer, d=128, 8 heads, head_dim=16, FFN 2x (hidden=256), seq_len=128 ===
# Same shape as Jetformer (128 tokens, 8x16). The 256-token build (200 valid points)
# needed 184 cores in 34 kernels and found no placement.
# Reference SIMformer uses 16 heads x head_dim 8. The AIE backend cannot slice heads
# narrower than one 16-int8 vector out of the Q/K/V projection (each head's port is
# padded to 16, so logical head offsets 8h miss the padded ports), so this build uses
# 8 heads x 16. Paper Fig. 5: 8 heads is within ~0.5% of 16 on Porto. Weights from a
# 16-head checkpoint are NOT interchangeable; train with --n_heads 8 and trajectories
# capped at 128 points (reference max_seq_len is 200).
PROJECT_NAME = 'Simformer'

# Quantized SIMformer encoder (QKeras)
# SIMformer (Yang et al., 2024, arXiv:2410.14629) is a 1-layer vanilla transformer
# encoder that maps a trajectory of (lon, lat) points to a 128-d embedding. Reference
# PyTorch model: SIMformer/simformer/model.py.
#
#   PyTorch forward                         where it runs here
#   ------------------------------------    ---------------------------------------
#   Linear(2 → 128) point embedding         host  (a 2-wide input fails PLIO alignment)
#   + learnable positional encoding [128]   host
#   nn.TransformerEncoderLayer (post-norm)  AIE   (this model)
#   masked mean pooling over valid points   host  (like the ViT class-token slice)
#   ReLU                                    host
#
# The transformer math maps onto the AIE4ML op library:
#   * **MatMul**      → `QMatMul` (Q·Kᵀ and attn·V)
#   * **Softmax**     → `keras.layers.Softmax`
#   * **LayerNorm**   → `keras.layers.LayerNormalization`
#   * **Elementwise** → `keras.layers.Add` (the residual `+` in the encoder)

# ---- Shared quantizers (keep consistent with the rest of the tutorial) ----
KQ = quantized_bits(8, 0, alpha=1)   # kernels, [-1, 1)
BQ = quantized_bits(8, 2, alpha=1)   # biases, [-4, 4)
AQ = quantized_bits(8, 2)            # generic activations (signed), [-4, 4)
SQ = quantized_relu(8, 0)            # softmax outputs: unsigned [0, 1), full 8-bit resolution
SCQ = quantized_bits(8, 4)           # attention scores / logits, [-16, 16) — calibrate on real data

# QMatMul is imported from aie_vit_ext (registered with hls4ml + the AIE backend).


def mlp_block(x, dim, hidden, prefix):
    """Encoder FFN: Dense → ReLU → Dense (PyTorch linear1 / activation / linear2)."""
    x = QDense(hidden, name=f"{prefix}_fc1",
               kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    x = QActivation(quantized_relu(8, 0), name=f"{prefix}_act")(x)
    x = QDense(dim, name=f"{prefix}_fc2",
               kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    return QActivation(AQ, name=f"{prefix}_out")(x)


def multi_head_attention(x, dim, heads, prefix):
    """Scaled dot-product multi-head attention.

    head_dim = 16 keeps 1/sqrt(head_dim) = 1/4 a power of two, as required by the fused
    matmul output-scale (shift-based scaling only).
    """
    head_dim = dim // heads
    scale = 1.0 / np.sqrt(head_dim)
    n = x.shape[1]

    def project(name):
        # Linear → (batch, N, D) → (batch, N, H, Dh) → (batch, H, N, Dh)
        p = QDense(dim, name=f"{prefix}_{name}",
                   kernel_quantizer=KQ, bias_quantizer=BQ)(x)
        p = QActivation(AQ, name=f"{prefix}_{name}_q")(p)
        p = Reshape((n, heads, head_dim), name=f"{prefix}_{name}_split")(p)
        return Permute((2, 1, 3), name=f"{prefix}_{name}_perm")(p)

    q, k, v = project("q"), project("k"), project("v")

    # Q·Kᵀ / sqrt(d)  (first MatMul + Scale)
    scores = QMatMul(transpose_b=True, scale=scale, name=f"{prefix}_qk")([q, k])
    scores = QActivation(SCQ, name=f"{prefix}_scores_q")(scores)

    # SoftMax over the key axis
    attn = Softmax(axis=-1, name=f"{prefix}_softmax")(scores)
    attn = QActivation(SQ, name=f"{prefix}_attn_q")(attn)

    # attn·V  (second MatMul)
    ctx = QMatMul(name=f"{prefix}_av")([attn, v])          # (batch, H, N, Dh)
    ctx = QActivation(AQ, name=f"{prefix}_ctx_q")(ctx)

    # Merge heads: (batch, H, N, Dh) → (batch, N, H, Dh) → (batch, N, D)
    ctx = Permute((2, 1, 3), name=f"{prefix}_merge_perm")(ctx)
    ctx = Reshape((n, dim), name=f"{prefix}_merge")(ctx)

    # Output projection (PyTorch self_attn.out_proj)
    out = QDense(dim, name=f"{prefix}_proj",
                 kernel_quantizer=KQ, bias_quantizer=BQ)(ctx)
    return QActivation(AQ, name=f"{prefix}_proj_out")(out)


def encoder_block(x, dim, heads, mlp_hidden, idx):
    """Post-norm Transformer Encoder Block (nn.TransformerEncoderLayer, norm_first=False).

    Unlike the pre-norm ViT block, LayerNorm is applied AFTER each residual add:
        x = LN1(x + MHA(x))
        x = LN2(x + FFN(x))
    """
    p = f"enc{idx}"

    # MHA → residual add → Norm
    h = multi_head_attention(x, dim, heads, prefix=f"{p}_attn")
    x = Add(name=f"{p}_res1")([x, h]) # Residual
    x = LayerNormalization(epsilon=2**-10, name=f"{p}_ln1")(x)

    # MLP → residual add → Norm
    h = mlp_block(x, dim, mlp_hidden, prefix=f"{p}_mlp")
    x = Add(name=f"{p}_res2")([x, h]) # Residual
    x = LayerNormalization(epsilon=2**-10, name=f"{p}_ln2")(x)
    return x


def build_simformer(
    seq_len=128,        # trajectory points (SIMformer reference max_seq_len = 200)
    embed_dim=128,      # SIMformer hidden_dim
    heads=8,            # SIMformer reference: 16 (head_dim 8); 8 for the AIE, see header
    depth=1,            # SIMformer num_layers
    mlp_hidden=None,    # defaults to 2 × embed_dim (SIMformer dimfeedforward = 256)
    batch_size=1,
):
    assert embed_dim % heads == 0, "embed_dim must be divisible by heads"
    if mlp_hidden is None:
        mlp_hidden = 2 * embed_dim

    # (batch, seq_len, embed_dim) — pre-embedded points: Linear(2→128)(x) + pos_enc,
    # computed on the host (see the inference block).
    inp = tf.keras.Input(batch_size=batch_size, shape=(seq_len, embed_dim), name='inp')
    x = QActivation(AQ, name="embed_q")(inp)

    # Transformer encoder stack
    for i in range(depth):
        x = encoder_block(x, embed_dim, heads, mlp_hidden, idx=i)

    # No on-device head. The graph ends at the last post-norm LayerNorm and returns the
    # per-token encoder output (b, seq_len, embed_dim); the host does the masked mean
    # pooling over the valid points + ReLU. A token-axis reduction on-device would, like
    # the ViT class-token slice, collapse the token-parallel LN's cascade outputs onto
    # one port. embed_dim = 128 is already a multiple of the 16-int8 PLIO word.
    return Model(inp, x, name="simformer")

# SIMformer at 128 points, no padding (SEQ_VALID == SEQ_LEN).
#
# The reference max_seq_len is 200, but 200 points must be padded to 256 to tile (224
# leaves a 56-wide attn·V K split that aligns to 64 and overruns the softmax buffer),
# and 256 tokens need 4 cores per head per attention stage (a 256x256 int8 score matrix
# is 64 KB = 4 banks): 184 cores in 34 kernels, which does not place. 128 tokens is
# Jetformer's shape. Trajectories longer than 128 points (datasets average ~50-80) are
# resampled or truncated on the host.
#
# cols_valid is a compile-time constant, so the AIE masks exactly SEQ_VALID keys. A
# trajectory shorter than 128 points still has its zero rows [len, 128) attended to,
# which differs from PyTorch's per-trajectory src_key_padding_mask. For exact results
# either feed 128-point trajectories (resample on the host) or set SEQ_VALID to the
# real length.
SEQ_LEN = 128                      # physical sequence length (mult of 32 -> softmax/tiling legal)
SEQ_VALID = 128                    # real points (all tokens valid, no padding)
EMBED_DIM = 128                    # d = NUM_HEADS * head_dim
NUM_HEADS = 8                      # head_dim = EMBED_DIM // NUM_HEADS = 16 (reference: 16 heads)
BATCH = 1
ITERS = 4
NUM_ENCODERS = 1                   # transformer layers
FFN_MULT = 2                       # FFN hidden = FFN_MULT * EMBED_DIM = 256
FEAT_DIM = 2                       # (lon, lat) per trajectory point

# The VEK280 catalog reserves the leftmost columns (ColumnStart=7), leaving 31 of 38
# usable. Start at 1 for the extra width (37 usable columns).
COLUMN_START = 1

# Ping-pong depth of the materialized shared buffers. The default 2 costs two DMA
# buffer descriptors per port, and the K/V/Q buffers each carry 1 writer + H readers;
# at this size that exhausts the memtile's fixed BD pool (aiecompiler 77-4352).
# 1 halves the BD demand, trading the producer/consumer write-read overlap for budget.
SHARED_BUFFER_NUM_BUFFERS = 1

# Make the project dir reflect the real shapes (see PROJECT_NAME note above).
PROJECT_NAME = f'{PROJECT_NAME}_s{SEQ_LEN}_d{EMBED_DIM}_h{NUM_HEADS}'

model = build_simformer(
    seq_len=SEQ_LEN,
    embed_dim=EMBED_DIM,
    heads=NUM_HEADS,
    depth=NUM_ENCODERS,
    mlp_hidden=FFN_MULT * EMBED_DIM,
    batch_size=BATCH,
)

model.compile(optimizer=Adam(1e-3), loss="mse")

model.summary()

plot_model(
    model,
    to_file=PROJECT_NAME + ".png",
    show_shapes=True,
    show_dtype=False,
    show_layer_names=True,
    rankdir="TB",   # vertical layout
)

model.save(PROJECT_NAME + ".h5")

# ---- Inference ----
# Host pre-processing (SIMformer project_inp + pos_enc). A z-score-normalised trajectory
# (BATCH, n_points, 2) is embedded to (BATCH, SEQ_LEN, EMBED_DIM). W_emb / b_emb / pos_emb
# are random stand-ins here; load them from a trained SIMformer checkpoint
# (project_inp.weight.T, project_inp.bias, pos_enc.pe[0]).
W_emb = np.random.uniform(-0.5, 0.5, size=(FEAT_DIM, EMBED_DIM)).astype(np.float32)
b_emb = np.zeros(EMBED_DIM, dtype=np.float32)
pos_emb = np.random.uniform(-0.02, 0.02, size=(SEQ_VALID, EMBED_DIM)).astype(np.float32)

# Trajectories longer than SEQ_VALID points must be reduced on the host first, e.g.
# uniform resampling: traj = traj[:, np.linspace(0, len - 1, SEQ_VALID).astype(int)].
n_points = SEQ_VALID
traj = np.random.normal(0, 1, size=(BATCH, n_points, FEAT_DIM)).astype(np.float32)

# Rows [n_points, SEQ_LEN) are padding and MUST be zeroed. The softmax masks the pad
# *keys* [SEQ_VALID, SEQ_LEN) out of attention, but the pad rows still flow through
# every per-token op, so leaving them as noise wastes range in the int8 activations.
tokens = np.zeros((BATCH, SEQ_LEN, EMBED_DIM), dtype=np.float32)
tokens[:, :n_points] = traj @ W_emb + b_emb + pos_emb[:n_points]

# NOTE: this Keras model is NOT a valid oracle for the padded AIE build. It has no
# attention mask, so it attends over the pad keys while the AIE excludes them via
# cols_valid. To check the AIE output against float, build the model at
# seq_len=SEQ_VALID and run it on the real points. Use the padded model only to
# exercise shapes.
seq_out = model.predict(tokens)                      # (BATCH, SEQ_LEN, EMBED_DIM)

# Host post-processing (SIMformer mean_pooling + act): average only the valid points,
# then ReLU, giving the trajectory embedding v used by the similarity function.
emb = np.maximum(seq_out[:, :n_points].mean(axis=1), 0.0)   # (BATCH, EMBED_DIM)
print("embedding shape:", emb.shape, "  nonzero dims:", int((emb[0] > 0).sum()))

# ---- Reloading the saved .h5 later ----
# The file contains custom + QKeras layers, so load_model needs custom_objects:
#
#   from qkeras.utils import _add_supported_quantized_objects
#   co = {}
#   _add_supported_quantized_objects(co)
#   co["QMatMul"] = QMatMul
#   model = tf.keras.models.load_model(PROJECT_NAME + ".h5", custom_objects=co)

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')

# int8 storage matching QKeras quantized_bits(8, 2): signed, 5 fractional bits.
# (ap_fixed<8,3> == 8 bits, 3 integer → 5 fractional == quantized_bits(8,2).)
INT8 = 'fixed<8,3,RND_CONV,SAT,0>'

# HCCS integer-softmax approximation parameters. cols == SEQ_LEN, and the kernel
# needs cols*B <= 32767 (the score sum must fit int16) and B - S*Dmax >= 0. B is
# therefore capped by the sequence length: 255 at SEQ_LEN=128. CALIBRATE these on real
# data for accuracy — the values below are only known-legal placeholders.
HCCS = {'B': min(200, 32767 // SEQ_LEN), 'S': 1, 'Dmax': 100}


def _pin(name, prec):
    if name in cfg['LayerName']:
        cfg['LayerName'][name].setdefault('Precision', {})['result'] = prec


def _ln_min_cas_num(rows, feat, elem_bytes=1, bank_bytes=16384, max_cas=8):
    """Smallest LayerNorm cas_num that fits one core's tile in a single bank.

    The int8 LN kernel needs the whole feature row per core, so only the token
    (row) axis is split across `cas_num` cores; each core then holds
    (rows / cas_num) * feat * elem_bytes and that must be <= one 16 KB bank.
    We take the SMALLEST cas_num that fits (not the resolver's default, which is
    the largest): fewer cores means fewer memtile stream ports, and an 8-way LN
    maxes out the memtile's 8 ports and makes the router fail (aiecompiler
    35-3166). cas_num must also divide `rows` exactly.
    """
    for d in range(1, max_cas + 1):
        if rows % d == 0 and (rows // d) * feat * elem_bytes <= bank_bytes:
            return d
    raise ValueError(
        f'LayerNorm rows={rows} feat={feat} does not fit one {bank_bytes}B bank '
        f'even split across {max_cas} cores; SEQ_LEN is too large for on-core LN.'
    )


# int8 LN, so 1 byte/elem. All LayerNorms here normalise over EMBED_DIM, so one
# value applies to every LN (encoder ln1/ln2). 1 at SEQ_LEN=128.
LN_CAS_NUM = _ln_min_cas_num(SEQ_LEN, EMBED_DIM)


# Q/K/V projections feed the per-head matmuls. The fused QActivation leaves the
# Dense output at int16 unless int8 is pinned on BOTH the Dense and its _linear.
# Address them by exact name so the softmax-output activation ("enc{i}_attn_attn_q",
# which must stay unsigned for HCCS) is NOT caught by an "_attn_q" suffix match.
for i in range(NUM_ENCODERS):
    for nm in ('q', 'k', 'v'):
        base = f'enc{i}_attn_{nm}'
        _pin(base, INT8)
        _pin(base + '_linear', INT8)

for name in list(cfg['LayerName']):
    if name.endswith('_softmax'):
        # Batched Softmax; the AIE backend copies these knobs to each per-head
        # Softmax it emits when decomposing the batched attention.
        cfg['LayerName'][name].update({'approximation': 'hccs', 'hccs': dict(HCCS)})
        # Pad-key masking: the kernel excludes lanes [SEQ_VALID, SEQ_LEN) from both the
        # max and the sum and writes 0 for them, so attn·V's reduction over the padded
        # keys contributes nothing. With SEQ_VALID == SEQ_LEN nothing is masked.
        cfg['LayerName'][name]['cols_valid'] = SEQ_VALID
    elif name.endswith(('_res1', '_res2')):
        _pin(name, INT8)          # residual Add needs lhs/rhs/output to share storage
        # Pin the Add to the TOKEN axis. By default an elementwise op inherits its LHS
        # producer's contract, and the residual LHS is a Dense — feature-partitioned. The
        # MLP row decomposition (DecomposeMlpRows, needed above ~170 tokens) slices this
        # add's output on rows, and a row-slice of a feature-partitioned buffer is not
        # expressible: every port spans the full token range. Forcing 'outer' re-stages
        # the mismatched inputs through a memtile so the ports partition tokens instead.
        cfg['LayerName'][name]['staging_contract'] = 'outer'
        cfg['LayerName'][name]['cas_num'] = LN_CAS_NUM
    elif name.endswith(('_ln1', '_ln2')):
        _pin(name, INT8)          # int8 LayerNorm so epsilon 2**-10 is representable
        # LayerNorm cascade width, set to the SMALLEST value that fits a bank
        # (see _ln_min_cas_num). The resolver's own default is the LARGEST that
        # fits (it scans cas_num 8→1), which makes both the LN output buffer and
        # the graph-input distribution buffer 8-way ported; a memtile has only 8
        # stream ports (MaxMemTileInPorts=8), so an 8-way LN maxes the memtile
        # switch and the router fails (aiecompiler 35-3166).
        cfg['LayerName'][name]['cas_num'] = LN_CAS_NUM
        cfg['LayerName'][name]['cas_length'] = 1

# NOTE: the head/port alignment needed to slice each attention head out of the
# single Q/K/V projection (cas_num=H on Q/K/V, cas_length=H on the output proj) is
# applied automatically by the DecomposeBatchedMatmul backend pass.

print('\nLayer precision summary:')
for nm, lc in cfg.get('LayerName', {}).items():
    print(f"  {nm}: {lc.get('Precision', {})}")


# ── AIE conversion ──
aie_model = hls4ml.converters.convert_from_keras_model(
    model,
    hls_config=cfg,
    output_dir='proj_aie_' + PROJECT_NAME,
    backend='aie',
    project_name='proj_aie_' + PROJECT_NAME,
    batch_size=BATCH,
    iterations=ITERS,
    part=PLATFORM,
    column_start=COLUMN_START,
    shared_buffer_num_buffers=SHARED_BUFFER_NUM_BUFFERS,
    trace_ir=True,  # dump logical IR after every pass
    target='hardware',  # hardware | aie
    pl_memory='uram',  # uram | bram
    enable_pl_timing=True,  # True | False
    pl_data_mover_mode='memory_stream',  # benchmark | memory_stream | external_stream
)

aie_model.write()
aie_model.compile() # x86/ simulation
aie_model.build() # target AI Engine simulation, cycle accurate

# Same padded token input the Keras reference used: (BATCH, SEQ_LEN, EMBED_DIM).
# predict() repeats it across ITERS and returns (ITERS*BATCH, SEQ_LEN, EMBED_DIM).

y_aie = aie_model.predict(tokens, simulator='aie')[:BATCH]

report = read_aie_report(aie_model)

print('\n' + '=' * 60)
print('AIE SIMULATION REPORT')
print('=' * 60)

if 'throughput' in report:
    t = report['throughput']
    print('\n[Throughput]')
    print(f"  Avg : {t['Avg_GOPs']} GOPs")
    print(f"  Min : {t['Min_GOPs']} GOPs")
    print(f"  Max : {t['Max_GOPs']} GOPs")

if 'output_interval' in report:
    ii = report['output_interval']
    print('\n[Output Interval (ns)]')
    for name, vals in ii.items():
        if isinstance(vals, dict):
            print(f'  {name}:')
            for k, v in vals.items():
                print(f'    {k}: {v} ns')
