"""Engine anomaly transformer (Jiang 2025), NUM_ENCODERS encoder blocks, for the AIE4ML flow.

Paper architecture (the paper stacks PAPER_DEPTH blocks):

    h = x + MHA(x, x, heads=H, key_dim=16/H)
    y = h + Dense(1)(Dense(F1, relu)(h))

    before: no embedding; the input is a 50-step, 1-channel sequence
    after : Flatten -> 2 Dense -> Dense(2) -> softmax

The paper does not state H, F1 or the two head widths. The values below are
assumptions (NUM_HEADS, FFN_HIDDEN, HEAD_WIDTHS); change them to match a checkpoint.

What runs where
---------------
* AIE  : every Dense / Add / MatMul, the head and the output softmax.
* PL   : the attention softmax (PL_SOFTMAX), per the "Ops for PL" column.
* Host : row 0 of the output (see Flatten below) and the 2 real classes.

Inference-time rewrites (exact for a trained checkpoint)
--------------------------------------------------------
* Flatten of a (50, 1) tensor equals a transpose to (1, 50). The backend has no
  standalone reshape but does lower a transpose view, so Flatten is a Permute and the
  head runs on row 0 of the transposed tensor. The other rows are the padded model
  lanes and are discarded by the host.
* 1/sqrt(KEY_DIM) is folded into W_q when it is not a power of two (QMatMul scale 1).

Physical padding (the AIE kernels have minimum tile widths)
-----------------------------------------------------------
* SEQ_LEN  : 50 padded to 64 (a multiple of 16). Pad rows must be zero, and the head
             Dense rows for time steps >= 50 must be zero.
* D_PAD    : the 1-channel model width padded to 16 lanes. 8 would do for the Dense
             ops, but the residual Add and the Dense input reads work in 16-lane
             tiles; an 8-wide buffer boundary then needs write-side DMA padding
             (aiecompiler 77-6406) and read-side padding that exhausts the memtile
             buffer descriptors (77-4352). The host puts the signal in lane 0 and
             zero-fills the rest.
* HEAD_DIM : KEY_DIM padded to 16 (smaller head dims have no matmul variant).
* classes  : padded to 32 lanes for the output softmax; `cols_valid` masks the pad.
When loading a trained checkpoint, zero-fill every padded weight row/column.

NOTE: the PL softmax does not honour `cols_valid`, so the 14 pad keys take softmax mass
while it is on the PL. `cols_valid` is set so an AIE softmax would be exact.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Add, Softmax, Reshape, Permute
from tensorflow.keras.optimizers import Adam

from qkeras import QDense, QActivation, quantized_bits, quantized_relu

import hls4ml
from keras.utils import plot_model

from aie_vit_ext import QMatMul, register_aie_vit_extensions
register_aie_vit_extensions()

np.random.seed(42)
tf.random.set_seed(42)

PLATFORM = 'xilinx_vek280_base_202520_1'
PROJECT_NAME = 'Engine_anomaly'

# ── Paper hyper-parameters ──
PAPER_DEPTH = 3          # encoder blocks in the paper
NUM_ENCODERS = PAPER_DEPTH
SEQ_VALID = 50
D_MODEL = 1
ATTN_WIDTH = 16          # H * key_dim ("inner width 16")
NUM_HEADS = 2            # ASSUMED (not stated)
KEY_DIM = ATTN_WIDTH // NUM_HEADS
FFN_HIDDEN = 16          # ASSUMED F1 (not stated)
HEAD_WIDTHS = [32, 16]   # ASSUMED widths of the 2 head Dense layers (not stated)
NUM_CLASSES = 2


def align(n, a):
    return -(-n // a) * a


# ── Physical (padded) shapes ──
SEQ_LEN = align(SEQ_VALID, 16)
D_PAD = align(D_MODEL, 16)
HEAD_DIM = align(KEY_DIM, 16)
OUT_LANES = align(NUM_CLASSES, 32)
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


def encoder_block(x, idx):
    p = f'enc{idx}'
    h = Add(name=f'{p}_res1')([x, multi_head_attention(x, prefix=f'{p}_attn')])
    f = qdense(h, FFN_HIDDEN, f'{p}_ffn_fc1', relu=True)
    f = qdense(f, D_PAD, f'{p}_ffn_fc2')                  # Dense(1), padded to D_PAD lanes
    return Add(name=f'{p}_res2')([h, f])


def build_model():
    inp = tf.keras.Input(batch_size=BATCH, shape=(SEQ_LEN, D_PAD), name='inp')
    x = QActivation(AQ, name='inp_q')(inp)
    for i in range(NUM_ENCODERS):
        x = encoder_block(x, i)
    x = Permute((2, 1), name='flatten_t')(x)               # (D_PAD, SEQ_LEN); row 0 == Flatten
    for i, width in enumerate(HEAD_WIDTHS):
        x = qdense(x, width, f'head_fc{i}', relu=True)
    x = qdense(x, OUT_LANES, 'head_out', out_q=SCQ)
    out = Softmax(axis=-1, name='out_softmax')(x)
    return Model(inp, out, name=f'engine_anomaly_{NUM_ENCODERS}enc')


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
signal = np.random.uniform(-1, 1, size=(BATCH, SEQ_VALID)).astype(np.float32)
seq = np.zeros((BATCH, SEQ_LEN, D_PAD), np.float32)       # pad rows / lanes stay zero
seq[:, :SEQ_VALID, 0] = signal
probs = model.predict(seq)[:, 0, :NUM_CLASSES]            # row 0 = the real channel
print('softmax:', probs[0], ' predicted class:', int(np.argmax(probs[0])))

# ── HLS config ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')
INT8 = 'fixed<8,3,RND_CONV,SAT,0>'
UINT8_PROB = 'ufixed<8,0,RND_CONV,SAT,0>'


def hccs(cols):
    """HCCS integer-softmax knobs; needs cols*B <= 32767. Calibrate on real data."""
    return {'B': min(200, 32767 // cols), 'S': 1, 'Dmax': 100}


def _pin(name, prec):
    if name in cfg['LayerName']:
        cfg['LayerName'][name].setdefault('Precision', {})['result'] = prec


PL_SOFTMAX = {f'enc{i}_attn_softmax' for i in range(NUM_ENCODERS)}

for i in range(NUM_ENCODERS):
    for nm in ('q', 'k', 'v'):
        _pin(f'enc{i}_attn_{nm}', INT8)
        _pin(f'enc{i}_attn_{nm}_linear', INT8)

for name in list(cfg['LayerName']):
    lc = cfg['LayerName'][name]
    if name.endswith('_attn_softmax'):
        lc.update({'approximation': 'hccs', 'hccs': hccs(SEQ_LEN)})
        lc['cols_valid'] = SEQ_VALID
        # if name in PL_SOFTMAX:
        #     lc['run_on'] = 'pl'
    elif name.endswith(('_res1', '_res2')):
        _pin(name, INT8)
    elif name == 'out_softmax':
        lc.update({'approximation': 'hccs', 'hccs': hccs(OUT_LANES)})
        lc['cols_valid'] = NUM_CLASSES
        _pin(name, UINT8_PROB)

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
