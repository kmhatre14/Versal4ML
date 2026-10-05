# Copyright 2026 Advent Lab, aie4ml

"""PL layer offload: partition the PLIO ports, and spec the PL compute kernels.

When a layer carries ``run_on='pl'`` the ExcisePLNodes pass cuts it out of the AIE graph, 
turning its two boundary tensors into extra PLIO ports. The array then has
more PLIO than the model's own inputs and outputs -- and the two roles are INTERLEAVED, not
appended:

    PLIO_ifm:  [0][1][2][3] [4][5]          PLIO_ofm:  [0][1] [2]
               \\___model__/ \\_cut_/                    \\_cut_/ \\model/
                  -> mm2s     <- PL kernel               -> PL     -> s2mm

  * this module  -- port ROLES + each PL compute kernel's spec
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import List

from .ir import get_backend_context
from .passes.utils import sanitize_identifier

# PL compute kernels live under pl/compute/
_COMPUTE_TEMPLATE_DIR = 'pl/compute'
# The generic AXIS wrapper around an hls4ml-generated op body (pl_hls4ml.py fills the firmware +
# template vars at write time).
_HLS4ML_KERNEL = 'hls4ml_kernel'

# CU names for data movers and tick gen
_RESERVED_CU_NAMES = frozenset({'mm2s', 's2mm', 'tick_gen', 'traffic_gen', 'ddr_pl_aie_datamover'})
# v++ caps 'kernel:cu' at 64 characters, and system.cfg names each CU after its kernel, so a kernel
# name may be at most 31 characters -- 26 for a kernel with a '<name>_mm2s' feed mover.
_MAX_CU_NAME = 31
_FEED_MOVER_SUFFIX = len('_mm2s')


def _fit_cu_name(name: str, limit: int) -> str:
    """Shorten ``name`` to ``limit`` characters with a stable hash suffix (keeps names unique)."""
    if len(name) <= limit:
        return name
    digest = hashlib.md5(name.encode()).hexdigest()[:8]
    return f'{name[: limit - len(digest) - 1]}_{digest}'


@dataclass(frozen=True)
class PLKernelSpec:
    """One PL compute kernel standing in for an excised AIE layer."""

    name: str  # CU name == the layer name, e.g. 'softmax_0'
    source_layer: str
    # One PLIO_ofm port group per OP INPUT (AIE -> PL). A single-input op (softmax) has one group; a
    # multi-input op (add) has one per operand. Each group is paired shard-for-shard with the output
    # group, so group[k] and cut_in_ports[k] describe the same shard of one row.
    cut_out_port_groups: List[List[int]]
    cut_in_ports: List[int]  # kernel.s_out_*   -> PLIO_ifm        (PL -> AIE)
    beats_per_iter: int  # AXIS beats ONE stream carries per iteration
    cpp_template: str
    cfg_template: str
    # INPUT-ADJACENT cut: the excised layer's input IS the model input, so there is no AIE stage to
    # tap for a PLIO_ofm. The single operand is instead fed by a DEDICATED mm2s mover that reads the
    # model-input DDR buffer (same data the AIE's own mover streams for the residual). Names that
    # model-input tensor; when set, cut_out_port_groups is empty and s_in is wired mover.s_out -> s_in.
    input_mover_tensor: str | None = None
    # OUTPUT-ADJACENT cut: the excised layer's output IS the model output. The kernel's s_out streams go
    # straight to the model's s2mm (DDR) instead of PLIO_ifm, so cut_in_ports is empty and the kernel has
    # as many output streams as input streams (the wrapper pairs them shard for shard).
    output_to_model: bool = False

    @property
    def is_input_adjacent(self) -> bool:
        return self.input_mover_tensor is not None

    @property
    def n_op_inputs(self) -> int:
        """Number of distinct operand tensors (1 for softmax, 2 for add)."""
        return len(self.cut_out_port_groups) or (1 if self.is_input_adjacent else 0)

    @property
    def cut_out_ports(self) -> List[int]:
        """Flat PLIO_ofm list in s_in_* order: input-0 shards, then input-1 shards, ... Consumed by
        the system.cfg wiring (sc= lines map flat index -> s_in_i)."""
        return [p for group in self.cut_out_port_groups for p in group]

    @property
    def n_in(self) -> int:
        # s_in ports: the ofm-fed operand shards, plus (for an input-adjacent cut) the single
        # mover-fed operand whose streams == the output shard count (symmetric elementwise kernel).
        return len(self.cut_out_ports) + (self.shards_per_input if self.is_input_adjacent else 0)

    @property
    def n_out(self) -> int:
        return len(self.cut_out_port_groups[0]) if self.output_to_model else len(self.cut_in_ports)

    @property
    def shards_per_input(self) -> int:
        """PLIO streams carrying one operand (== the output shard count; the wrapper pairs them)."""
        return self.n_out


@dataclass(frozen=True)
class BoundaryPlan:
    """PLIO ports partitioned into the model boundary (DDR movers) and the PL-kernel cuts."""

    model_ifm_ports: List[int]  # -> mm2s
    model_ofm_ports: List[int]  # -> s2mm
    model_input_tensor: str
    model_output_tensor: str
    kernels: List[PLKernelSpec]
    # Name of the OUTPUT-ADJACENT PL kernel whose s_out streams the model's s2mm drains, or None (the AIE
    # produces the model output). When set, model_output_tensor / model_ofm_ports describe that kernel's
    # INPUT (the AIE's last output): same shape and element width, so they size the s2mm exactly.
    output_kernel: str | None = None

    @property
    def has_cuts(self) -> bool:
        return bool(self.kernels)


def resolve_pl_offload(model_or_ctx, layout) -> BoundaryPlan:
    """Partition the PLIO ports and describe each PL compute kernel.

    ``layout`` is a :class:`simulation.IOLayout` built from the physical plan; its per-tensor port
    lists are already sorted by PLIO index.

    With no cuts this degenerates to the classic single-input/single-output check, so an AIE-only
    hardware build behaves exactly as before.
    """
    ctx = get_backend_context(model_or_ctx)
    cuts = list(ctx.ir.logical.pl_cuts)

    cut_in_names = ctx.ir.logical.cut_in_tensor_names()  # PL -> AIE (extra graph INPUTS)
    cut_out_names = ctx.ir.logical.cut_out_tensor_names()  # AIE -> PL (extra graph OUTPUTS)

    model_inputs = [t for t in layout.inputs if t not in cut_in_names]
    model_outputs = [t for t in layout.outputs if t not in cut_out_names]
    out_cuts = [c for c in cuts if c.output_adjacent]
    if len(out_cuts) > 1:
        raise NotImplementedError(f'{len(out_cuts)} output-adjacent PL cuts; only one model output is supported.')
    if out_cuts:  # the model output comes from a PL kernel; size its s2mm from the AIE -> PL stream feeding it
        if model_outputs or len(out_cuts[0].cut_out_tensors) != 1:
            raise NotImplementedError(
                f'{out_cuts[0].source_layer}: an output-adjacent PL layer needs a single input and must produce '
                f'the only model output (AIE outputs left: {model_outputs}).'
            )
        model_outputs = [out_cuts[0].cut_out_tensors[0]]
    if len(model_inputs) != 1 or len(model_outputs) != 1:
        raise RuntimeError(
            'system I/O plan supports exactly one graph input and one graph output tensor. After '
            f'setting aside {len(cuts)} PL cut(s), it found input(s)={model_inputs} and '
            f'output(s)={model_outputs}. Multiple model I/O tensors are not yet supported.'
        )

    return BoundaryPlan(
        model_ifm_ports=[p.port for p in layout.inputs[model_inputs[0]]],
        model_ofm_ports=[p.port for p in layout.outputs[model_outputs[0]]],
        model_input_tensor=model_inputs[0],
        model_output_tensor=model_outputs[0],
        kernels=(kernels := [_kernel_spec(ctx, layout, cut) for cut in cuts]),
        output_kernel=next((k.name for k in kernels if k.output_to_model), None),
    )


def _kernel_spec(ctx, layout, cut) -> PLKernelSpec:
    """Describe the PL kernel that replaces one excised layer (single- or multi-input)."""
    # OUTPUT-ADJACENT: no PL -> AIE ports; the result streams pair shard for shard with the input streams.
    in_ports = [] if cut.output_adjacent else layout.inputs.get(cut.cut_in_tensor)  # PL -> AIE
    if not in_ports and not cut.output_adjacent:
        raise RuntimeError(
            f'{cut.source_layer}: cut-in {cut.cut_in_tensor!r} did not materialize as PLIO ports. '
            'The physical plan and the recorded cut disagree.'
        )

    # One PLIO_ofm port group per OP INPUT (AIE -> PL). INPUT-ADJACENT special case: a cut-out that
    # is the MODEL INPUT has no ofm (it is realized as an ifm feeding the on-chip residual); it lands
    # in layout.inputs instead. It is then fed to the PL kernel by a dedicated mover, so its "group"
    # is empty and it is recorded on input_mover_tensor.
    out_groups = []
    input_mover_tensor = None
    for t in cut.cut_out_tensors:
        group = layout.outputs.get(t)
        if group:
            out_groups.append(group)
            continue
        if layout.inputs.get(t):  # input-adjacent: the cut-out IS the model input
            if input_mover_tensor is not None or len(cut.cut_out_tensors) > 1:
                raise NotImplementedError(
                    f'{cut.source_layer}: multiple / mixed input-adjacent operands are not supported '
                    '(only a single-input layer whose input is the model input).'
                )
            input_mover_tensor = t
            continue
        raise RuntimeError(
            f'{cut.source_layer}: cut-out {t!r} did not materialize as a PLIO ofm or model-input ifm. '
            'The physical plan and the recorded cut disagree.'
        )

    # every ofm operand group must have the same port count as the output. Port counts follow the
    # producers' output sharding (each operand's CAS_NUM) and the consumer's input sharding
    # (CAS_LENGTH); reject a mismatch. (An input-adjacent operand is mover-fed on exactly n_out
    # streams by construction, so it needs no such check.)
    n_out = len(out_groups[0]) if cut.output_adjacent else len(in_ports)
    for tname, group in zip((t for t in cut.cut_out_tensors if t != input_mover_tensor), out_groups):
        if len(group) != n_out:
            raise NotImplementedError(
                f'{cut.source_layer}: operand {tname!r} arrives on {len(group)} PLIO port(s) but the '
                f'result re-enters on {n_out}.'
            )

    # All operands + the result share a shape here (elementwise/reduction), so beats/stream agree.
    beats = _beats_per_iter(cut.source_layer, 'PL->AIE', ctx, in_ports or out_groups[0])
    for tname, group in zip((t for t in cut.cut_out_tensors if t != input_mover_tensor), out_groups):
        b = _beats_per_iter(cut.source_layer, f'AIE->PL[{tname}]', ctx, group)
        if b != beats:
            # Caught here rather than in hw_emu, where a volume mismatch presents as an unexplained hang.
            raise NotImplementedError(
                f'{cut.source_layer}: operand {tname!r} carries {b} beat(s)/stream but the result '
                f'{beats}. The PL kernel would have to change the data volume.'
            )

    # CU name from the IR NODE, not the source layer: one source layer can yield several cuts
    # (a batched softmax is decomposed into per-head softmaxes before excise), and CU names must
    # be unique in system.cfg. Frontend nodes are named '<layer>_aie', so stripping the suffix
    # keeps the classic single-layer CU name identical to the layer name.
    node_base = cut.node_name[: -len('_aie')] if cut.node_name.endswith('_aie') else cut.node_name
    limit = _MAX_CU_NAME - (_FEED_MOVER_SUFFIX if input_mover_tensor else 0)
    name = _fit_cu_name(sanitize_identifier(node_base), limit)
    if name in _RESERVED_CU_NAMES:
        raise ValueError(
            f'{cut.source_layer}: a PL layer cannot be named {name!r} -- that CU name is reserved '
            'for a data mover, and system.cfg would declare two kernels under one nk= name.'
        )

    return PLKernelSpec(
        name=name,
        source_layer=cut.source_layer,
        cut_out_port_groups=[[p.port for p in group] for group in out_groups],
        cut_in_ports=[p.port for p in in_ports],
        beats_per_iter=beats,
        cpp_template=f'{_COMPUTE_TEMPLATE_DIR}/{_HLS4ML_KERNEL}.cpp.jinja',
        cfg_template=f'{_COMPUTE_TEMPLATE_DIR}/{_HLS4ML_KERNEL}.cfg.jinja',
        input_mover_tensor=input_mover_tensor,
        output_to_model=bool(cut.output_adjacent),
    )


def _beats_per_iter(layer: str, direction: str, ctx, ports) -> int:
    """AXIS beats ONE stream carries per iteration.

    The whole tensor is striped round-robin across its PLIO ports, so each stream moves
    total_bytes / n_streams, and each beat moves PLIOWidthBits/8 bytes.

    tutorial_4 cut: 256 batch x 128 feat, int8 = 32768 B over 2 ports at 16 B/beat -> 1024.
    """
    port0 = ports[0]
    elems = int(math.prod(port0.numpy_boundary_shape))  # the FULL tensor, not one port's slice
    elem_bytes = int(port0.dtype.width) // 8
    total_bytes = elems * elem_bytes

    beat_bytes = int(ctx.device.plio_width_bits) // 8
    n_streams = len(ports)
    divisor = n_streams * beat_bytes
    if total_bytes % divisor != 0:
        raise NotImplementedError(
            f'{layer} ({direction}): the cut tensor is {total_bytes} B, which does not divide evenly '
            f'into {n_streams} stream(s) x {beat_bytes} B/beat. The PL kernel would need a partial '
            'beat, which v1 does not emit.'
        )
    return total_bytes // divisor
