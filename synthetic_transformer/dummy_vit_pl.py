"""Dummy ViT encoders at fixed parameter budgets, with LayerNorm + Softmax on the PL (rest on the AIE).

Same architecture as transformer/vit/vit_qkeras_k_enc196.py (QKeras ViT encoder block:
LN -> MHA (Q/K/V/proj, QMatMul, HCCS softmax) -> residual -> LN -> MLP(4x, ReLU) -> residual;
encoder-only, no classifier head), scaled to different sizes.

Parameters per encoder block = 12*d^2 + 13*d (Q/K/V/proj + biases, 4x MLP + biases, two LNs);
the sequence length adds no parameters. Heads are 64 wide so the 1/sqrt(64) = 1/8 attention scale
stays a power of two (the fused AIE matmul scale is a shift).

Same five networks as dummy_vit.py; every softmax (one PL kernel per head) and both LayerNorms of every
encoder block run on the PL (run_on='pl'); Q/K/V/proj, QK^T, attn.V, residual Adds and the MLP stay on the AIE.

Usage:  python dummy_vit_pl.py <config>      config in CONFIGS below (e.g. dvitpl_200k)
"""
import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Add, Softmax, LayerNormalization, Reshape, Permute
from tensorflow.keras.optimizers import Adam

from qkeras import QDense, QActivation, quantized_bits, quantized_relu

import hls4ml

from aie_vit_ext import QMatMul, register_aie_vit_extensions
register_aie_vit_extensions()

np.random.seed(42)
tf.random.set_seed(42)

# name: (EMBED_DIM, NUM_HEADS, NUM_ENCODERS, SEQ_LEN)
CONFIGS = {
    'dvitpl_100k': (64, 1, 2, 64),     #  99,968 params
    'dvitpl_200k': (128, 2, 1, 128),   # 198,272
    'dvitpl_500k': (192, 3, 1, 256),   # 444,864 (the reference ViT-Tiny encoder shape)
    'dvitpl_750k': (256, 4, 1, 128),   # 789,760
    'dvitpl_1m':   (192, 3, 2, 128),   # 889,728
}
CONFIG = sys.argv[1] if len(sys.argv) > 1 else 'dvitpl_100k'
EMBED_DIM, NUM_HEADS, NUM_ENCODERS, SEQ_LEN = CONFIGS[CONFIG]
SEQ_VALID = SEQ_LEN          # no padding: every length here is already a multiple of 32
PARAMS = NUM_ENCODERS * (12 * EMBED_DIM * EMBED_DIM + 13 * EMBED_DIM)

PLATFORM = 'xilinx_vek280_base_202520_1'
BATCH = 1
ITERS = 4
COLUMN_START = 1                 # as in the reference: 37 usable columns
SHARED_BUFFER_NUM_BUFFERS = 1    # as in the reference: halves memtile BD demand
# PROJ_SUFFIX: build into a separate project dir (e.g. '_upstream') so earlier builds stay untouched.
PROJECT_NAME = f'{CONFIG}_s{SEQ_LEN}_d{EMBED_DIM}_h{NUM_HEADS}_L{NUM_ENCODERS}' + os.environ.get('PROJ_SUFFIX', '')

# ---- Quantizers (same as the reference) ----
KQ = quantized_bits(8, 0, alpha=1)
BQ = quantized_bits(8, 2, alpha=1)
AQ = quantized_bits(8, 2)
SQ = quantized_relu(8, 0)
SCQ = quantized_bits(8, 4)


def mlp_block(x, dim, hidden, prefix):
    x = QDense(hidden, name=f"{prefix}_fc1", kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    x = QActivation(quantized_relu(8, 0), name=f"{prefix}_act")(x)
    x = QDense(dim, name=f"{prefix}_fc2", kernel_quantizer=KQ, bias_quantizer=BQ)(x)
    return QActivation(AQ, name=f"{prefix}_out")(x)


def multi_head_attention(x, dim, heads, prefix):
    head_dim = dim // heads
    scale = 1.0 / np.sqrt(head_dim)
    n = x.shape[1]

    def project(name):
        p = QDense(dim, name=f"{prefix}_{name}", kernel_quantizer=KQ, bias_quantizer=BQ)(x)
        p = QActivation(AQ, name=f"{prefix}_{name}_q")(p)
        p = Reshape((n, heads, head_dim), name=f"{prefix}_{name}_split")(p)
        return Permute((2, 1, 3), name=f"{prefix}_{name}_perm")(p)

    q, k, v = project("q"), project("k"), project("v")
    scores = QMatMul(transpose_b=True, scale=scale, name=f"{prefix}_qk")([q, k])
    scores = QActivation(SCQ, name=f"{prefix}_scores_q")(scores)
    attn = Softmax(axis=-1, name=f"{prefix}_softmax")(scores)
    attn = QActivation(SQ, name=f"{prefix}_attn_q")(attn)
    ctx = QMatMul(name=f"{prefix}_av")([attn, v])
    ctx = QActivation(AQ, name=f"{prefix}_ctx_q")(ctx)
    ctx = Permute((2, 1, 3), name=f"{prefix}_merge_perm")(ctx)
    ctx = Reshape((n, dim), name=f"{prefix}_merge")(ctx)
    out = QDense(dim, name=f"{prefix}_proj", kernel_quantizer=KQ, bias_quantizer=BQ)(ctx)
    return QActivation(AQ, name=f"{prefix}_proj_out")(out)


def encoder_block(x, dim, heads, mlp_hidden, idx):
    p = f"enc{idx}"
    h = LayerNormalization(epsilon=2**-10, name=f"{p}_ln1")(x)
    h = multi_head_attention(h, dim, heads, prefix=f"{p}_attn")
    x = Add(name=f"{p}_res1")([x, h])
    h = LayerNormalization(epsilon=2**-10, name=f"{p}_ln2")(x)
    h = mlp_block(h, dim, mlp_hidden, prefix=f"{p}_mlp")
    return Add(name=f"{p}_res2")([x, h])


def build_model():
    inp = tf.keras.Input(batch_size=BATCH, shape=(SEQ_LEN, EMBED_DIM), name='inp')
    x = QActivation(AQ, name="embed_q")(inp)
    for i in range(NUM_ENCODERS):
        x = encoder_block(x, EMBED_DIM, NUM_HEADS, 4 * EMBED_DIM, idx=i)
    return Model(inp, x, name=f"{CONFIG}_encoder")


model = build_model()
model.compile(optimizer=Adam(1e-3), loss="mse")
n_params = model.count_params()
print(f'\n{CONFIG}: seq={SEQ_LEN} d={EMBED_DIM} heads={NUM_HEADS} layers={NUM_ENCODERS} '
      f'params={n_params:,} (formula {PARAMS:,})')
assert n_params == PARAMS, 'parameter formula out of sync with the model'

# ── HLS config (same rules as the reference) ──
cfg = hls4ml.utils.config_from_keras_model(model, granularity='name')
INT8 = 'fixed<8,3,RND_CONV,SAT,0>'
HCCS = {'B': min(200, 32767 // SEQ_LEN), 'S': 1, 'Dmax': 100}


def _pin(name, prec):
    if name in cfg['LayerName']:
        cfg['LayerName'][name].setdefault('Precision', {})['result'] = prec


def _ln_min_cas_num(rows, feat, elem_bytes=1, bank_bytes=16384, max_cas=8):
    """Smallest LayerNorm cas_num whose per-core row slice fits one 16 KB bank."""
    for d in range(1, max_cas + 1):
        if rows % d == 0 and (rows // d) * feat * elem_bytes <= bank_bytes:
            return d
    raise ValueError(f'LayerNorm rows={rows} feat={feat} does not fit a bank across {max_cas} cores.')


LN_CAS_NUM = _ln_min_cas_num(SEQ_LEN, EMBED_DIM)

for i in range(NUM_ENCODERS):
    for nm in ('q', 'k', 'v'):
        _pin(f'enc{i}_attn_{nm}', INT8)
        _pin(f'enc{i}_attn_{nm}_linear', INT8)

for name in list(cfg['LayerName']):
    if name.endswith('_softmax'):
        cfg['LayerName'][name].update({'approximation': 'hccs', 'hccs': dict(HCCS)})
        cfg['LayerName'][name]['cols_valid'] = SEQ_VALID
        cfg['LayerName'][name]['run_on'] = 'pl'           # one PL softmax kernel per head
        cfg['LayerName'][name]['pl_reuse_factor'] = 16    # the setting that fit + closed timing on the ViT
    elif name.endswith(('_res1', '_res2')):
        _pin(name, INT8)
        # NO_STAGING_CONTRACT=1 (opt-in): let the merged upstream add pick its operands' layout itself
        # (upstream add.v1 has no forced 'staging_contract'). Default: force 'outer' as before.
        if os.environ.get('NO_STAGING_CONTRACT') != '1':
            cfg['LayerName'][name]['staging_contract'] = 'outer'
        cfg['LayerName'][name]['cas_num'] = LN_CAS_NUM
    elif name.endswith(('_ln1', '_ln2')):
        _pin(name, INT8)
        cfg['LayerName'][name]['cas_num'] = LN_CAS_NUM
        cfg['LayerName'][name]['cas_length'] = 1
        cfg['LayerName'][name]['run_on'] = 'pl'           # LayerNorm on the PL

# PIN_FROM_OLD=1 (opt-in): pin every layer to the cas_num/cas_length its pre-merge build chose (read from that
# build's aie_pipeline.json), so the merged compiler's parallelism search has nothing left to explode on.
# The per-head QK^T score matmuls inherit no directive from any config layer, so the search still sizes those.
if os.environ.get('PIN_FROM_OLD') == '1':
    import json
    import re
    _old = json.load(open(f'proj_aie_{PROJECT_NAME[: -len(os.environ.get("PROJ_SUFFIX", ""))] or PROJECT_NAME}/aie_pipeline.json'))
    for _e in _old['execution']:
        _node, _par = _e['node'], _e['config']['parallelism']
        _m = re.match(r'(enc\d+_attn)_qk_aie_h\d+_(score|softmax|ctx)_aie$', _node)
        if _m and _m.group(2) == 'score':
            continue
        _layer = (_m.group(1) + {'softmax': '_softmax', 'ctx': '_av'}[_m.group(2)]) if _m else re.sub(r'_aie(_g\d+)?$', '', _node)
        if _layer in cfg['LayerName']:
            cfg['LayerName'][_layer]['cas_num'] = int(_par['cas_num'])
            cfg['LayerName'][_layer]['cas_length'] = int(_par['cas_length'])
        else:
            print(f'PIN_FROM_OLD: no config layer for old node {_node!r} ({_layer!r}); left to the search')

# ── AIE conversion: LN + softmax on the PL, everything else on the AIE ──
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
    target='hardware',
    pl_memory='uram',
    enable_pl_timing=True,
    pl_data_mover_mode='memory_stream',
    # AIE_OPTIMIZE (opt-in): the parallelism search's ranking, 'resource' (compiler default) or 'performance'.
    **({'optimize': os.environ['AIE_OPTIMIZE']} if 'AIE_OPTIMIZE' in os.environ else {}),
)
aie_model.write()
