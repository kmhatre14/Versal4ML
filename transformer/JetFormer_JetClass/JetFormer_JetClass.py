"""JetFormer-JetClass (JetFormer paper), single encoder block, for the AIE4ML flow.

Paper architecture (one encoder block; the paper stacks PAPER_DEPTH of them):

    a = MHA(BN(x), BN(x), heads=8, key_dim=16, qkv_bias=False, out_bias=True)
    h = x + a
    y = h + Dense(128, bias=False)(ReLU(BN(Dense(256, bias=False)(ReLU(BN(h))))))

    before: Dense(17 -> 128) per particle, then prepend a learned CLS token
    after : take CLS -> BN -> Dense(10) -> log_softmax

What runs where
---------------
* Host  : the Dense(17 -> 128) particle embedding and the CLS prepend. The CLS token
          is a learned constant inserted AFTER the embedding, and the backend
          supports a single model input, so the model consumes pre-embedded tokens
          (token 0 = CLS), the same convention as the other ViT scripts here.
* AIE   : every Dense / Add / MatMul, the head Dense and the output softmax.
* AIE/PL: the attention softmax. SOFTMAX_ON_PL picks the side (default: AIE).
* Host  : row 0 (CLS) of the output and log() of the probabilities.

Inference-time rewrites (all exact for a trained checkpoint)
------------------------------------------------------------
* BN(x) feeding the Q/K/V projections is folded into W_q/W_k/W_v (+ a bias).
* BN(h) -> ReLU is a per-feature affine, emitted as a diagonal Dense with a fused
  ReLU (`{p}_ffn_bn`).
* BN after Dense(16) is folded into that Dense (it gains a bias).
* The head BN is folded into the head Dense.
* log_softmax = log(softmax): the AIE computes softmax, the host takes the log.

Physical padding (the AIE kernels have minimum tile widths)
-----------------------------------------------------------
* SEQ_LEN  : SEQ_VALID padded up to a multiple of 32 (129 -> 160). Pad rows must be zero.
             32 is also the AIE softmax's key-axis multiple, so the same length is legal
             whether the softmax runs on the AIE or the PL.
* HEAD_DIM : KEY_DIM padded up to 16 (smaller head dims have no matmul variant).
             The 1/sqrt(KEY_DIM) scale uses the LOGICAL key dim.
* classes  : padded to 32 lanes for the output softmax; `cols_valid` masks the pad.
When loading a trained checkpoint, zero-fill every padded weight row/column so the
padded lanes contribute nothing. The random weights below do not enforce that.

Pad-key masking: `cols_valid = SEQ_VALID` makes the AIE softmax exclude the pad keys
from the max and the sum and write 0 for them, so the padding is exact on the AIE.
The PL softmax (hls4ml nnet::softmax) ignores `cols_valid`, so with SOFTMAX_ON_PL the
pad keys still take softmax mass.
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
PROJECT_NAME = 'JetFormer_JetClass_1enc'

# ── Paper hyper-parameters ──
PAPER_DEPTH = 10         # encoder blocks in the paper; built here: 1
SEQ_VALID = 129          # 128 particles + CLS
D_MODEL = 128
NUM_HEADS = 8
KEY_DIM = 16
FFN_HIDDEN = 256        # 2x
NUM_CLASSES = 10

# ── Physical (padded) shapes ──
def align(n, a):
    return -(-n // a) * a

# Where the attention softmax runs. The AIE softmax needs a key axis that is a multiple
# of 32 (its vec_size); 160 already satisfies that, so padding does not change.
SOFTMAX_ON_PL = False
SEQ_LEN = align(SEQ_VALID, 32)   # 129 -> 160 (see the FFN cas_num note in the HLS config)
HEAD_DIM = align(KEY_DIM, 16)
OUT_LANES = align(NUM_CLASSES, 32)
BATCH = 1
ITERS = 4
COLUMN_START = 1
SHARED_BUFFER_NUM_BUFFERS = 1

PROJECT_NAME = f'{PROJECT_NAME}_s{SEQ_LEN}_d{D_MODEL}_h{NUM_HEADS}'

# ---- Quantizers ----
KQ = quantized_bits(8, 0, alpha=1)   # kernels, [-1, 1)
BQ = quantized_bits(8, 2, alpha=1)   # biases, [-4, 4)
AQ = quantized_bits(8, 2)            # activations, [-4, 4)
SQ = quantized_relu(8, 0)            # softmax outputs, [0, 1)
SCQ = quantized_bits(8, 4)           # attention scores / logits, [-16, 16)


def qdense(x, units, name, use_bias=True, relu=False):
    """QDense + output quantizer (ReLU fuses into the Dense on the AIE).

    use_bias=False keeps a zero bias: the AIE Dense lowering always expects a bias
    tensor, and a zero bias is exact.
    """
    x = QDense(units, name=name, kernel_quantizer=KQ, bias_quantizer=BQ,
               bias_initializer='zeros')(x)
    if not use_bias:
        ZERO_BIAS_LAYERS.append(name)
    return QActivation(quantized_relu(8, 0) if relu else AQ, name=f'{name}_act')(x)


def attention_scale(key_dim):
    """(matmul scale, factor folded into W_q). The fused matmul scale must be 2^-k."""
    s = 1.0 / np.sqrt(key_dim)
    return (s, 1.0) if float(np.log2(s)).is_integer() else (1.0, s)


QK_SCALE, WQ_FOLD = attention_scale(KEY_DIM)
ZERO_BIAS_LAYERS = []   # paper layers without a bias (kept at zero)


def multi_head_attention(x, prefix):
    """MHA with the (folded) BN on its input. Q/K/V carry the BN-fold bias."""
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
    return qdense(c, D_MODEL, f'{prefix}_proj')                       # out_bias=True


def encoder_block(x, idx):
    p = f'enc{idx}'
    a = multi_head_attention(x, prefix=f'{p}_attn')                  # BN(x) folded into Q/K/V
    h = Add(name=f'{p}_res1')([x, a])
    f = qdense(h, D_MODEL, f'{p}_ffn_bn', relu=True)                 # ReLU(BN(h)) as diagonal Dense
    f = qdense(f, FFN_HIDDEN, f'{p}_ffn_fc1', relu=True)             # ReLU(BN(Dense16)), BN folded
    f = qdense(f, D_MODEL, f'{p}_ffn_fc2', use_bias=False)
    return Add(name=f'{p}_res2')([h, f])


def build_model():
    inp = tf.keras.Input(batch_size=BATCH, shape=(SEQ_LEN, D_MODEL), name='inp')
    x = QActivation(AQ, name='embed_q')(inp)
    x = encoder_block(x, 0)
    # Head over every token (a single-token slice strands cascade ports on the AIE);
    # the host keeps row 0. The head BN is folded into this Dense.
    x = QDense(OUT_LANES, name='head', kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    x = QActivation(SCQ, name='head_act')(x)
    out = Softmax(axis=-1, name='out_softmax')(x)
    return Model(inp, out, name='jetformer_1enc')


def init_inference_weights(model):
    """Make the rewrites concrete: diagonal BN affine, 1/sqrt(d) fold into W_q."""
    for i in range(1):
        bn = model.get_layer(f'enc{i}_ffn_bn')
        _, b = bn.get_weights()
        bn.set_weights([np.diag(np.random.uniform(0.5, 1.0, D_MODEL)).astype(np.float32), b])
        if WQ_FOLD != 1.0:
            wq = model.get_layer(f'enc{i}_attn_q')
            wq.set_weights([w * WQ_FOLD for w in wq.get_weights()])


model = build_model()
init_inference_weights(model)
model.compile(optimizer=Adam(1e-3), loss='mse')
model.summary()
plot_model(model, to_file=PROJECT_NAME + '.png', show_shapes=True, show_layer_names=True, rankdir='TB')
model.save(PROJECT_NAME + '.h5')

# ---- Inference (host side of the pipeline) ----
particles = np.random.uniform(-1, 1, size=(BATCH, SEQ_VALID - 1, 17)).astype(np.float32)
W_embed = np.random.uniform(-0.5, 0.5, size=(17, D_MODEL)).astype(np.float32)  # Dense(17 -> 128)
cls_token = np.zeros((BATCH, 1, D_MODEL), np.float32)                          # learned in training
tokens = np.zeros((BATCH, SEQ_LEN, D_MODEL), np.float32)                       # pad rows stay zero
tokens[:, :SEQ_VALID] = np.concatenate([cls_token, particles @ W_embed], axis=1)
probs = model.predict(tokens)[:, 0, :NUM_CLASSES]                              # CLS row, real classes
log_probs = np.log(np.maximum(probs, 1e-12))
print('log_softmax:', log_probs[0], ' predicted class:', int(np.argmax(log_probs[0])))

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


# Attention softmaxes offloaded to the PL (one PL kernel per head after the split).
PL_SOFTMAX = {'enc0_attn_softmax'} if SOFTMAX_ON_PL else set()

for i in range(1):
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
            # hls4ml ReuseFactor of each per-head PL softmax (multipliers = SEQ_LEN / RF). The
            # default RF=1 is fully parallel: 320 DSP per head, 8 heads = 2560 > the VEK280's 1312.
            # RF=16 (the board-verified ViT setting) needs ~1/16 of that.
            lc['pl_reuse_factor'] = 16
    elif name.endswith(('_res1', '_res2')):
        _pin(name, INT8)          # residual Add: lhs/rhs/output share int8 storage
    elif name.endswith('_ffn_fc1'):
        # Split the 256-wide FFN hidden layer 4 ways (64 each). The resolver's default
        # split pads it to 288, and fc2 then cannot tile its K axis exactly over that
        # buffer ("no valid parallelism fits tile memory"). 8 ways runs out of memtiles.
        lc['cas_num'] = 4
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

aie_model.compile()   # x86 simulation (ModelGraph.compile() rewrites the whole project)

# ── Local stack-size fix (project-level; the compiler and backend are unchanged) ──
# The AIE softmax at 160 key columns needs 1120 B of stack (its run() frame alone is
# 1024 B), over aiecompiler's 1024 B default, so the hw compile stops with
# "Stack Overflow" (aiecompiler 77-22645) on the softmax tiles. x86sim does not check
# the stack, so raise it in the generated aie.cfg AFTER compile() (which regenerates
# the project) and BEFORE build() (which does not). The Makefile rebuilds libadf.a
# because aie.cfg is one of its dependencies.
AIE_STACK_BYTES = 1536
aie_cfg = f'proj_aie_{PROJECT_NAME}/aie.cfg'
with open(aie_cfg) as f:
    cfg_text = f.read()
if 'stacksize=' not in cfg_text:
    with open(aie_cfg, 'w') as f:
        f.write(cfg_text.rstrip('\n') + f'\nstacksize={AIE_STACK_BYTES}\n')

aie_model.build()     # AIE build
