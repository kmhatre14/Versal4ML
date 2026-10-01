# Copyright 2026 Advent Lab, aie4ml

"""Whole-model PL target (``target='pl'``): the entire network runs as ONE hls4ml kernel on the PL.

hls4ml converts the source Keras model itself (Vitis backend, io_parallel); aie4ml only wraps the
generated top in an AXI-stream kernel and supplies the DDR movers, host, clocks and board build.

The stock Keras-2 -> Vitis path needs five corrections for a quantized (QKeras) transformer, all
applied to the parsed layer list / HLS config BEFORE hls4ml builds the model (hls4ml unmodified):

  1. ``BatchedMatMul`` (from ``QMatMul``) has no HLS code -> an hls4ml ``Einsum``.
  2. A multi-dimensional ``Softmax`` is applied row-wise over the last axis (``n_outer``); the Keras-2
     parser leaves it over the whole tensor and names its config inconsistently.
  3. QKeras clips weights to the quantizer range; the hls4ml weight types must saturate, not wrap
     (a weight of exactly +1.0 in ``fixed<8,1>`` would otherwise become -1.0).
  4. hls4ml folds a QKeras output quantizer back into its producer chain (QDense -> *_linear -> *_act)
     and loses its precision there; the precision is written on every 'auto' layer of that chain.
  5. The stable softmax's ``max - x`` type drops one integer bit (wraps) and its 1/sum lookup is too
     coarse for short rows; both are sized from the input type and row length.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List


def _result(cfg, name: str) -> str:
    prec = cfg['LayerName'].get(name, {}).get('Precision', {})
    return prec.get('result', 'auto') if isinstance(prec, dict) else str(prec)


def _sources(layers: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Input layer names of each layer. hls4ml's rule: a layer without 'inputs' reads the previous one."""
    return {L['name']: (L.get('inputs') or ([layers[i - 1]['name']] if i else [])) for i, L in enumerate(layers)}


def _to_einsum(layers, shapes) -> None:
    for L in layers:
        if L['class_name'] != 'BatchedMatMul':
            continue
        if float(L.get('scale', 1.0)) != 1.0:
            raise NotImplementedError(
                f"{L['name']}: a PL matmul cannot apply scale={L['scale']}; fold it into the preceding "
                'weights (e.g. 1/sqrt(d) into W_q) and use scale=1.'
            )
        a, b = (tuple(shapes[n][1:]) for n in L['inputs'])
        rank = len(a)
        batch = 'abcdefgh'[: rank - 2]
        eq = f'{batch}ik,{batch}jk->{batch}ij' if L.get('transpose_b') else f'{batch}ik,{batch}kj->{batch}ij'
        L.update(class_name='Einsum', equation=eq, inp0_shape=a, inp1_shape=b, out_shape=tuple(shapes[L['name']][1:]))


def _quantizer_chains(layers, cfg, src) -> None:
    consumers: Dict[str, int] = {}
    for names in src.values():
        for n in names:
            consumers[n] = consumers.get(n, 0) + 1
    kind = {L['name']: L['class_name'] for L in layers}
    for L in layers:
        if L['class_name'] != 'Activation' or L.get('activation') != 'linear' or _result(cfg, L['name']) == 'auto':
            continue
        res = _result(cfg, L['name'])
        cur = src[L['name']][0] if src[L['name']] else None
        while cur and _result(cfg, cur) == 'auto' and consumers.get(cur, 0) == 1:
            cfg['LayerName'].setdefault(cur, {}).setdefault('Precision', {})['result'] = res
            if kind[cur] != 'Activation':
                break
            cur = src[cur][0] if src[cur] else None


def _softmaxes(layers, cfg, src, shapes) -> None:
    for L in layers:
        if L['class_name'] != 'Softmax':
            continue
        in_shape = shapes[src[L['name']][0]][1:]
        L.update(activation='softmax', n_outer=int(math.prod(in_shape[:-1])), n_inner=1)
        m = re.match(r'u?fixed<\s*(\d+)\s*,\s*(-?\d+)', _result(cfg, src[L['name']][0]))
        if not m:
            continue  # input type unknown here: keep hls4ml's defaults
        width, integer = int(m.group(1)), int(m.group(2))
        # max - x of a signed fixed<W,I> spans [0, 2^I): ap_ufixed<W,I> (hls4ml would pick <W-1,I-1>).
        L['inp_norm_t'] = SimpleNamespace(name=f'ap_ufixed<{width},{integer}>')
        sum_int = math.ceil(math.log2(int(in_shape[-1]) + 1))  # the sum of a row of values in (0, 1]
        L['exp_table_size'], L['inv_table_size'] = 2**width, 1024
        lc = cfg['LayerName'].setdefault(L['name'], {})
        lc['Precision'] = {**lc.get('Precision', {}), 'accum': f'ufixed<18,{sum_int},RND,SAT>'}
        lc.update({'exp_table_t': 'ufixed<18,1,RND,SAT>', 'inv_table_t': 'ufixed<18,1,RND,SAT>',
                   'inv_inp_t': f'ufixed<18,{sum_int},RND,SAT>'})


def _saturating_parameters(cfg) -> None:
    for lc in cfg['LayerName'].values():
        prec = lc.get('Precision', {})
        if isinstance(prec, dict):
            for key in ('weight', 'bias'):
                if isinstance(prec.get(key), str):
                    prec[key] = prec[key].replace('WRAP', 'SAT')


def build_pl_hls_model(source_model, *, output_dir: Path, project_name: str, part: str):
    """Convert the whole source Keras model to an hls4ml Vitis io_parallel ModelGraph (written to
    ``output_dir``) with the corrections above. Returns the ModelGraph."""
    import copy

    from hls4ml.converters.keras_v2_to_hls import get_model_arch, parse_keras_model
    from hls4ml.model.graph import ModelGraph

    source_cfg = source_model.config.config
    if 'KerasModel' not in source_cfg:
        raise NotImplementedError("target='pl' currently needs a Keras model (convert_from_keras_model).")
    cfg = copy.deepcopy({k: v for k, v in source_cfg['HLSConfig'].items()})
    conf = {'KerasModel': source_cfg['KerasModel'], 'OutputDir': str(output_dir), 'ProjectName': project_name,
            'Backend': 'Vitis', 'Part': part, 'IOType': 'io_parallel', 'HLSConfig': cfg}

    arch, reader = get_model_arch(conf)
    layers, inputs, outputs, shapes = parse_keras_model(arch, reader)
    src = _sources(layers)
    _to_einsum(layers, shapes)
    _quantizer_chains(layers, cfg, src)
    _softmaxes(layers, cfg, src, shapes)  # after the chains: a softmax reads its input's settled type
    _saturating_parameters(cfg)

    model = ModelGraph.from_layer_list(conf, layers, inputs, outputs)
    model.write()
    return model


# --------------------------------------------------------------------------------------------------
# System plan for a PL-only design:  DDR -> mm2s -> <kernel> -> s2mm -> DDR  (no AIE graph, no PLIO)
# --------------------------------------------------------------------------------------------------
PL_KERNEL_NAME = 'pl_net'
_DDR_WORD_BYTES = 64  # the movers move whole 512-bit words


_BEAT_BYTES = 16      # one 128-bit AXIS beat
_FIFO_MAX_BITS = 4096  # hls::stream element limit (one row travels as one stream element)


def _tensor_io(var, batch: int):
    """IO layout of one iteration = ``batch`` rows (samples) of one IO variable.

    Returns (elements per row, bit width, beats per row, pad beats per iteration, bytes per iteration).
    Each row starts on a beat boundary (rows are padded to whole beats); the iteration is padded to
    whole DDR words, and those trailing pad beats are streamed too (the kernel skips / zero-fills them).
    """
    n = int(math.prod(int(d) for d in var.shape))
    bits = int(var.type.precision.width)
    if bits % 8 or 128 % bits:
        raise NotImplementedError(f'{var.name}: {bits}-bit elements; the PL stream packing needs 8/16/32/64-bit.')
    if n * bits > _FIFO_MAX_BITS:
        raise NotImplementedError(f'{var.name}: a {n}x{bits}-bit row exceeds the {_FIFO_MAX_BITS}-bit stream element.')
    row_beats = -(-n * bits // (8 * _BEAT_BYTES))
    total = -(-batch * row_beats * _BEAT_BYTES // _DDR_WORD_BYTES) * _DDR_WORD_BYTES
    return n, bits, row_beats, total // _BEAT_BYTES - batch * row_beats, total


def pl_system_context(ctx, hls_model) -> Dict[str, Any]:
    """Template context (the system_io bag) for a PL-only project."""
    from .system_plan import _DEPLOYMENT_TEMPLATE_DIR, _ifm_mover_name, _kernel_entry, _ofm_mover_name

    cfg = ctx.aie_config
    in_var, out_var = hls_model.get_input_variables()[0], hls_model.get_output_variables()[0]
    batch = int(ctx.source_model.config.get_config_value('BatchSize'))  # rows per iteration, as in the AIE flow
    n_in, in_bits, in_row_beats, in_pad_beats, in_bytes = _tensor_io(in_var, batch)
    n_out, out_bits, out_row_beats, out_pad_beats, out_bytes = _tensor_io(out_var, batch)
    timing = bool(cfg.get('EnablePLTiming', True))
    mm2s, s2mm, name = _ifm_mover_name(0), _ofm_mover_name(0), PL_KERNEL_NAME

    kernels = [
        _kernel_entry(mm2s, _DEPLOYMENT_TEMPLATE_DIR,
                      {'n_streams': 1, 'kernel_name': mm2s, 'ifm_per_stream': in_bytes // _DDR_WORD_BYTES},
                      template_base='mm2s'),
        _kernel_entry(s2mm, _DEPLOYMENT_TEMPLATE_DIR,
                      {'n_streams': 1, 'kernel_name': s2mm, 'ofm_per_stream': out_bytes // _DDR_WORD_BYTES},
                      template_base='s2mm'),
        {
            'name': name, 'pl_compute_clock': True,
            # HLS schedules for the clock the kernel will run at (PLComputeClockFreqMHz).
            'syn_freqhz': int(float(cfg.get('PLComputeClockFreqMHz', 200.0)) * 1e6),
            'cpp_template': 'pl/compute/hls4ml_whole_model.cpp.jinja',
            'cfg_template': 'pl/compute/hls4ml_kernel.cfg.jinja',
            'context': {
                'kernel_name': name, 'hls_proj': f'{name}_hls', 'hls_top': f'{name}_hls',
                'hls_top_src': f'{name}_hls/firmware/{name}_hls.cpp',
                'batch': batch,
                'n_in': n_in, 'in_bits': in_bits, 'in_beats': in_row_beats, 'in_pad_beats': in_pad_beats,
                'n_out': n_out, 'out_bits': out_bits, 'out_beats': out_row_beats, 'out_pad_beats': out_pad_beats,
            },
        },
    ]
    nk = [f'{k["name"]}:1:{k["name"]}' for k in kernels]
    sc = [f'{mm2s}.s_out_0:{name}.s_in_0', f'{name}.s_out_0:{s2mm}.s_in_0']
    host = {'timing_kernel': None, 'cycles': [],
            'ifm_movers': [{'name': mm2s, 'n_streams': 1, 'timing': timing}],
            'ofm_movers': [{'name': s2mm, 'n_streams': 1}],
            'pl_feed_movers': [],
            'compute_kernels': [{'name': name, 'n_in': 1, 'n_out': 1, 'source_layer': 'the whole model'}]}
    if timing:
        kernels.append(_kernel_entry('tick_gen', _DEPLOYMENT_TEMPLATE_DIR))
        nk.append('tick_gen:1:tick_gen')
        sc += [f'{mm2s}.ev_first_send:tick_gen.ev_first_send', f'{mm2s}.ev_last_send:tick_gen.ev_last_send',
               f'{s2mm}.ev_first_recv:tick_gen.ev_first_recv', f'{s2mm}.ev_last_recv:tick_gen.ev_last_recv',
               f'{s2mm}.ev_done:tick_gen.ev_done']
        host.update(timing_kernel='tick_gen', cycles=['first_send', 'last_send', 'first_recv', 'last_recv', 'total'])
    pl_plan = {'mode': 'memory_stream', 'enable_pl_timing': timing, 'kernels': kernels, 'nk': nk, 'sc': sc,
               'host': host}

    pl_memory = str(cfg.get('PLMemory', 'uram')).lower()
    return {
        'pl_only': True,
        'project_name': ctx.project_config.project_name,
        'platform': ctx.device.platform,
        'graph_name': 'dut',
        'pl_freq_hz': float(cfg['PLClockFreqMHz']) * 1e6,
        'pl_compute_freq_hz': float(cfg.get('PLComputeClockFreqMHz', 200.0)) * 1e6,
        'plio_width_bits': int(ctx.device.plio_width_bits),
        'pl_mem_impl': 'BRAM' if pl_memory == 'bram' else 'URAM',
        'enable_pl_timing': timing,
        'n_ifm': 1, 'n_ofm': 1,
        'batch': batch,
        'iterations': int(cfg['Iterations']),
        'max_n_iter': int(cfg['Iterations']),
        # Per-row bytes (the host comments read these as int8 "features"; x batch = one iteration).
        'in_feat': in_bytes // batch, 'out_feat': out_bytes // batch,
        'in_feat_slice': in_bytes // batch, 'out_feat_slice': out_bytes // batch,
        'cas_num': 1, 'cas_length': 1,
        'ifm_per_stream': in_bytes // _DDR_WORD_BYTES, 'ofm_per_stream': out_bytes // _DDR_WORD_BYTES,
        'layers': [],
        'pl_data_mover_mode': 'memory_stream',
        'pl_plan': pl_plan,
    }


def pl_host_data_context(hls_model, batch: int, seed: int = 0) -> Dict[str, Any]:
    """data.h context: one iteration = ``batch`` deterministic pseudo-random rows, quantized to the
    model's input type, each row on its own whole beats, packed into whole DDR words; plus the output size."""
    import numpy as np

    in_var, out_var = hls_model.get_input_variables()[0], hls_model.get_output_variables()[0]
    n_in, in_bits, row_beats, _, in_bytes = _tensor_io(in_var, batch)
    *_, out_bytes = _tensor_io(out_var, batch)
    prec = in_var.type.precision
    frac = int(prec.width) - int(prec.integer)
    lo, hi = (-(1 << (prec.width - 1)), (1 << (prec.width - 1)) - 1) if prec.signed else (0, (1 << prec.width) - 1)
    x = np.random.default_rng(seed).uniform(-1.0, 1.0, (batch, n_in))
    q = np.clip(np.round(x * (1 << frac)), lo, hi).astype(np.int64) & ((1 << in_bits) - 1)
    rows = np.frombuffer(q.astype(f'<u{in_bits // 8}').tobytes(), dtype=np.uint8).reshape(batch, -1)
    raw = np.zeros(in_bytes, dtype=np.uint8)
    row_bytes = row_beats * _BEAT_BYTES
    for r in range(batch):
        raw[r * row_bytes: r * row_bytes + rows.shape[1]] = rows[r]
    words = [int(v) for v in np.frombuffer(raw.tobytes(), dtype='<u4')]
    return {
        'ifm_packed': words, 'ifm_size_words': len(words),
        'ifm_ports': [{'index': 0, 'data': words, 'size_words': len(words)}],
        'ofm_ports': [{'index': 0, 'size_words': out_bytes // 4}],
        'ofm_size_words': out_bytes // 4,
        'pl_feed_ports': [],
    }
