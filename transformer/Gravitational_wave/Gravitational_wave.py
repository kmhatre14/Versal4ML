"""Gravitational-wave transformer (Jiang 2025), NUM_ENCODERS encoder blocks, for the AIE4ML flow.

Paper architecture (post-LN; the paper stacks PAPER_DEPTH blocks):

    h = LN(x + MHA(x, x, heads=H, key_dim=32/H))
    y = LN(h + Dense(2)(Dense(F1, relu)(h)))

    before: no embedding; the input is 100 time steps x 2 detectors
    after : 2 Dense -> Dense(1) -> sigmoid (applied per time step, as written)

The paper does not state H, F1 or the two head widths. The values below are
assumptions (NUM_HEADS, FFN_HIDDEN, HEAD_WIDTHS); change them to match a checkpoint.

What runs where
---------------
* AIE  : every Dense / Add / MatMul and the head Dense layers.
* PL   : both LayerNorms (PL_LAYERNORM) and the attention softmax (PL_SOFTMAX),
         per the "Ops for PL" column.
* Host : the sigmoid. It has no AIE kernel, and the model output cannot be a PL cut
         (a PL layer needs an AIE consumer). The model returns the logit.

Inference-time rewrites (exact for a trained checkpoint)
--------------------------------------------------------
* 1/sqrt(KEY_DIM) is folded into W_q when it is not a power of two (QMatMul scale 1).

Physical padding (the AIE kernels have minimum tile widths)
-----------------------------------------------------------
* SEQ_LEN : 100 padded to 112 (a multiple of 16). Pad rows must be zero.
* D_PAD   : the 2-lane model width is padded to 16 lanes by TILING the 2 real lanes 8x
            (lanes [a, b, a, b, ...]), not by zero-filling. 16 because the PL LayerNorm
            streams whole 16-lane (128-bit) beats per row. A LayerNorm over the
            tiled lanes has exactly the 2-lane mean and variance, so both LNs stay exact.
            To load a checkpoint, the host tiles the input, every Dense that writes the
            model width tiles its output columns, and every Dense that reads the model
            width keeps the real rows for lanes 0-1 and zeros the rest.
* HEAD_DIM: KEY_DIM padded to 16 if needed (smaller head dims have no matmul variant).
* output  : Dense(1) padded to 16 lanes (the output stream needs 16 int8 per row).

NOTE: the PL softmax does not honour `cols_valid`, so the 12 pad keys take softmax mass
while it is on the PL. `cols_valid` is set so an AIE softmax would be exact.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Add, Softmax, LayerNormalization, Reshape, Permute
from tensorflow.keras.optimizers import Adam

from qkeras import QDense, QActivation, quantized_bits, quantized_relu

import hls4ml
from keras.utils import plot_model

from aie_vit_ext import QMatMul, register_aie_vit_extensions
register_aie_vit_extensions()

np.random.seed(42)
tf.random.set_seed(42)

PLATFORM = 'xilinx_vek280_base_202520_1'
PROJECT_NAME = 'Gravitational_wave'

# ── Paper hyper-parameters ──
PAPER_DEPTH = 2          # encoder blocks in the paper
NUM_ENCODERS = 3         # built here (deliberately deeper than the paper)
SEQ_VALID = 100
D_MODEL = 2
ATTN_WIDTH = 32          # H * key_dim ("inner width 32")
NUM_HEADS = 2            # ASSUMED (not stated)
KEY_DIM = ATTN_WIDTH // NUM_HEADS
FFN_HIDDEN = 16          # ASSUMED F1 (not stated)
HEAD_WIDTHS = [32, 16]   # ASSUMED widths of the 2 head Dense layers (not stated)


def align(n, a):
    return -(-n // a) * a


# ── Physical (padded) shapes ──
SEQ_LEN = align(SEQ_VALID, 16)
D_PAD = align(D_MODEL, 16)          # PL LayerNorm rows must fill a 16-lane stream beat
HEAD_DIM = align(KEY_DIM, 16)
OUT_LANES = 16                     # Dense(1) padded to one 16-byte output word per row
BATCH = 1
ITERS = 4
COLUMN_START = 1
SHARED_BUFFER_NUM_BUFFERS = 1

PROJECT_NAME = f'{PROJECT_NAME}_{NUM_ENCODERS}enc_s{SEQ_LEN}_d{D_MODEL}_h{NUM_HEADS}'

# ---- Quantizers ----
KQ = quantized_bits(8, 0, alpha=1)   # kernels, [-1, 1)
BQ = quantized_bits(8, 2, alpha=1)   # biases, [-4, 4)
AQ = quantized_bits(8, 2)            # activations, [-4, 4)
SQ = quantized_relu(8, 0)            # softmax outputs, [0, 1)
SCQ = quantized_bits(8, 4)           # attention scores / logits, [-16, 16)


def qdense(x, units, name, relu=False, out_q=AQ):
    """QDense + output quantizer (ReLU fuses into the Dense on the AIE)."""
    x = QDense(units, name=name, kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    return QActivation(quantized_relu(8, 0) if relu else out_q, name=f'{name}_act')(x)


def attention_scale(key_dim):
    """(matmul scale, factor folded into W_q). The fused matmul scale must be 2^-k."""
    s = 1.0 / np.sqrt(key_dim)
    return (s, 1.0) if float(np.log2(s)).is_integer() else (1.0, s)


QK_SCALE, WQ_FOLD = attention_scale(KEY_DIM)


def multi_head_attention(x, prefix):
    n = x.shape[1]
    inner = NUM_HEADS * HEAD_DIM

    def project(nm):
        p = QDense(inner, name=f'{prefix}_{nm}', kernel_quantizer=KQ, bias_quantizer=BQ)(x)
        p = QActivation(AQ, name=f'{prefix}_{nm}_act')(p)
        p = Reshape((n, NUM_HEADS, HEAD_DIM), name=f'{prefix}_{nm}_split')(p)
        return Permute((2, 1, 3), name=f'{prefix}_{nm}_perm')(p)

    q, k, v = project('q'), project('k'), project('v')
    s = QMatMul(transpose_b=True, scale=QK_SCALE, name=f'{prefix}_qk')([q, k])
    s = QActivation(SCQ, name=f'{prefix}_scores_q')(s)
    a = Softmax(axis=-1, name=f'{prefix}_softmax')(s)
    a = QActivation(SQ, name=f'{prefix}_attn_q')(a)
    c = QMatMul(name=f'{prefix}_av')([a, v])
    c = QActivation(AQ, name=f'{prefix}_ctx_q')(c)
    c = Permute((2, 1, 3), name=f'{prefix}_merge_perm')(c)
    c = Reshape((n, inner), name=f'{prefix}_merge')(c)
    return qdense(c, D_PAD, f'{prefix}_proj')


def layer_norm(x, name):
    return LayerNormalization(epsilon=2**-10, name=name)(x)


def encoder_block(x, idx):
    p = f'enc{idx}'
    h = Add(name=f'{p}_res1')([x, multi_head_attention(x, prefix=f'{p}_attn')])
    h = layer_norm(h, f'{p}_ln1')
    f = qdense(h, FFN_HIDDEN, f'{p}_ffn_fc1', relu=True)
    f = qdense(f, D_PAD, f'{p}_ffn_fc2')                  # Dense(2), tiled to D_PAD lanes
    y = Add(name=f'{p}_res2')([h, f])
    return layer_norm(y, f'{p}_ln2')


def build_model():
    inp = tf.keras.Input(batch_size=BATCH, shape=(SEQ_LEN, D_PAD), name='inp')
    x = QActivation(AQ, name='inp_q')(inp)
    for i in range(NUM_ENCODERS):
        x = encoder_block(x, i)
    for i, width in enumerate(HEAD_WIDTHS):               # per time step, as in the paper table
        x = qdense(x, width, f'head_fc{i}', relu=True)
    out = qdense(x, OUT_LANES, 'head_out', out_q=SCQ)     # logit in lane 0; sigmoid on host
    return Model(inp, out, name=f'gw_{NUM_ENCODERS}enc')


def init_inference_weights(model):
    if WQ_FOLD != 1.0:
        for i in range(NUM_ENCODERS):
            wq = model.get_layer(f'enc{i}_attn_q')
            wq.set_weights([w * WQ_FOLD for w in wq.get_weights()])


model = build_model()
init_inference_weights(model)
model.compile(optimizer=Adam(1e-3), loss='mse')
model.summary()
plot_model(model, to_file=PROJECT_NAME + '.png', show_shapes=True, show_layer_names=True, rankdir='TB')
model.save(PROJECT_NAME + '.h5')

# ---- Inference ----
strain = np.random.uniform(-1, 1, size=(BATCH, SEQ_VALID, D_MODEL)).astype(np.float32)
seq = np.zeros((BATCH, SEQ_LEN, D_PAD), np.float32)       # pad rows stay zero
seq[:, :SEQ_VALID] = np.tile(strain, (1, 1, D_PAD // D_MODEL))   # lane tiling keeps LN exact
logits = model.predict(seq)[:, :SEQ_VALID, 0]
prob = 1.0 / (1.0 + np.exp(-logits))                      # host sigmoid
print('sigmoid output per step:', prob.shape, ' mean:', float(prob.mean()))

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')
INT8 = 'fixed<8,3,RND_CONV,SAT,0>'


def hccs(cols):
    """HCCS integer-softmax knobs; needs cols*B <= 32767. Calibrate on real data."""
    return {'B': min(200, 32767 // cols), 'S': 1, 'Dmax': 100}


def _pin(name, prec):
    if name in cfg['LayerName']:
        cfg['LayerName'][name].setdefault('Precision', {})['result'] = prec


PL_SOFTMAX = {f'enc{i}_attn_softmax' for i in range(NUM_ENCODERS)}
PL_LAYERNORM = {f'enc{i}_{ln}' for i in range(NUM_ENCODERS) for ln in ('ln1', 'ln2')}

for i in range(NUM_ENCODERS):
    for nm in ('q', 'k', 'v'):
        _pin(f'enc{i}_attn_{nm}', INT8)
        _pin(f'enc{i}_attn_{nm}_linear', INT8)

for name in list(cfg['LayerName']):
    lc = cfg['LayerName'][name]
    if name.endswith('_attn_softmax'):
        lc.update({'approximation': 'hccs', 'hccs': hccs(SEQ_LEN)})
        lc['cols_valid'] = SEQ_VALID
        if name in PL_SOFTMAX:
            lc['run_on'] = 'pl'
    elif name.endswith(('_res1', '_res2')):
        _pin(name, INT8)
    elif name in PL_LAYERNORM:
        _pin(name, INT8)          # int8 LN; a PL cut streams one element width
        lc['run_on'] = 'pl'

print('\nLayer precision summary:')
for nm, lc in cfg['LayerName'].items():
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
    trace_ir=True,
    target='hardware',                     # hardware | aie
    pl_memory='uram',                      # uram | bram
    enable_pl_timing=True,
    pl_data_mover_mode='memory_stream',    # benchmark | memory_stream | external_stream
)

aie_model.compile()   # x86 simulation
aie_model.build()     # AIE build
