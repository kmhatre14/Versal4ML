"""B-tagging transformer (Jiang 2023 and 2025), NUM_ENCODERS encoder blocks, for the AIE4ML flow.

Paper architecture (the paper stacks PAPER_DEPTH blocks):

    h = x + MHA(x, x, heads=2, key_dim=32)
    y = h + Dense(6)(Dense(8, relu)(h))

    before: no embedding; the input is 15 tracks x 6 features
    after : Flatten (90) -> Dense(32) -> Dense(16) -> Dense(8) -> Dense(3) -> softmax
            (the head activations are not stated; ReLU is assumed)

What runs where
---------------
* AIE  : the encoder block's Dense / Add / MatMul layers.
* PL   : the attention softmax (PL_SOFTMAX), per the "Ops for PL" column.
* Head : HEAD_ON_AIE selects where Flatten -> MLP -> softmax runs.
         False (default): the model outputs the encoder block and the host runs the
         head. This builds today.
         True: the head is part of the model. Flatten(15 x 6 -> 90) is a real reshape
         (not a transpose, the model width is 6), and the backend has no standalone
         reshape kernel, so conversion stops with "No family resolver registered for
         op_type='reshape'" until one is added.

Inference-time rewrites (exact for a trained checkpoint)
--------------------------------------------------------
* 1/sqrt(32) is not a power of two, so it is folded into W_q (QMatMul scale 1).

Physical padding (the AIE kernels have minimum tile widths)
-----------------------------------------------------------
* SEQ_LEN : 15 padded to 16. The pad row must be zero.
* D_PAD   : the 6-feature model width padded to 16 lanes. 8 would do for the Dense ops,
            but the residual Add computes in 16-lane vectors, and with the head on the
            host its output is a graph output: an 8-wide boundary on a 16-wide tile
            needs write-side DMA padding (aiecompiler 77-6406/77-5589). The host
            zero-fills lanes 6..15.
* classes : padded to 64 lanes (a single output row must fill a 64 B stream word).
When loading a trained checkpoint, zero-fill every padded weight row/column.

NOTE: the PL softmax does not honour `cols_valid`, so the pad key takes softmax mass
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
PROJECT_NAME = 'B_tagging'

# ── Paper hyper-parameters ──
PAPER_DEPTH = 3          # encoder blocks in the paper
NUM_ENCODERS = PAPER_DEPTH
SEQ_VALID = 15           # tracks
D_MODEL = 6              # features per track
NUM_HEADS = 2
KEY_DIM = 32
FFN_HIDDEN = 8
HEAD_WIDTHS = [32, 16, 8]
NUM_CLASSES = 3

HEAD_ON_AIE = False      # True puts Flatten + MLP head on the AIE (needs a reshape kernel)


def align(n, a):
    return -(-n // a) * a


# ── Physical (padded) shapes ──
SEQ_LEN = align(SEQ_VALID, 16)
D_PAD = align(D_MODEL, 16)
HEAD_DIM = align(KEY_DIM, 16)
OUT_LANES = align(NUM_CLASSES, 64)   # one output row must fill a 64 B stream word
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
    f = qdense(f, D_PAD, f'{p}_ffn_fc2')                  # Dense(6), padded to D_PAD lanes
    return Add(name=f'{p}_res2')([h, f])


def build_model():
    inp = tf.keras.Input(batch_size=BATCH, shape=(SEQ_LEN, D_PAD), name='inp')
    x = QActivation(AQ, name='inp_q')(inp)
    for i in range(NUM_ENCODERS):
        x = encoder_block(x, i)
    if not HEAD_ON_AIE:
        return Model(inp, x, name=f'btag_{NUM_ENCODERS}enc')
    x = Reshape((1, SEQ_LEN * D_PAD), name='flatten')(x)   # needs a backend reshape kernel
    for i, width in enumerate(HEAD_WIDTHS):
        x = qdense(x, width, f'head_fc{i}', relu=True)
    x = qdense(x, OUT_LANES, 'head_out', out_q=SCQ)
    out = Softmax(axis=-1, name='out_softmax')(x)
    return Model(inp, out, name=f'btag_{NUM_ENCODERS}enc')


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
def host_head(enc):
    """Flatten(90) -> ReLU MLP -> Dense(3) -> softmax; random weights stand in."""
    z = enc[:, :SEQ_VALID, :D_MODEL].reshape(len(enc), -1)
    for width in HEAD_WIDTHS:
        z = np.maximum(z @ np.random.uniform(-1, 1, (z.shape[-1], width)) / np.sqrt(z.shape[-1]), 0)
    z = z @ np.random.uniform(-1, 1, (z.shape[-1], NUM_CLASSES))
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


tracks = np.zeros((BATCH, SEQ_LEN, D_PAD), np.float32)    # pad row / lanes stay zero
tracks[:, :SEQ_VALID, :D_MODEL] = np.random.uniform(-1, 1, size=(BATCH, SEQ_VALID, D_MODEL))
out = model.predict(tracks)
probs = out[:, 0, :NUM_CLASSES] if HEAD_ON_AIE else host_head(out)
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
        if name in PL_SOFTMAX:
            lc['run_on'] = 'pl'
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
