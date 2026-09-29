from __future__ import annotations

import copy
import math
from typing import Any, Dict, List

from ...op_impls.common_types import PORT_KIND_STREAM
from ...op_impls.utils import STORAGE_LAYOUT_LINEAR
from .descriptors import rebase_descriptor_offset


def _row_complete_cut_in(ctx, tensor: str) -> bool:
    """True for the output of a PL op that reduces over features (softmax / LayerNorm): the PL
    kernel emits COMPLETE rows per stream, so the memtile reassembles it from row bands."""
    return any(cut.cut_in_tensor == tensor and cut.reduces_features for cut in ctx.ir.logical.pl_cuts)


def row_complete_writer_count(ctx, tensor: str, count: int) -> int:
    """PLIO writer count for a graph input, made to split the rows evenly when it is a row-complete
    cut-in.

    By default a graph input gets one writer per consumer input port. For a row-complete cut-in the
    writers are row bands (each stream carries whole rows), so that count must divide the rows: a
    LayerNorm feeding q/k/v whose consumers take 3 ports would put 256 / 3 = 85.33 rows on a stream,
    splitting a row across two streams. Round up to the next divisor of the rows instead (256 -> 4).
    The consumers still read with their own port count; the writers and readers of the memtile
    buffer are independent (see row_band_writer_descs).
    """
    count = int(count)
    if not _row_complete_cut_in(ctx, tensor):
        return count
    rows = int(math.prod(ctx.ir.logical.tensors[tensor].shape[:-1]))
    limit = int(ctx.device.max_mem_in_ports)
    for k in range(count, limit + 1):
        if rows % k == 0:
            return k
    raise NotImplementedError(
        f'{tensor}: {rows} rows cannot be split evenly across {count}..{limit} PLIO streams '
        '(the memtile input-port limit); a row-complete PL cut needs whole rows per stream.'
    )


def row_band_descriptor(base, buf_dims, slot: int, n_ports: int, access: str) -> Dict[str, Any]:
    """Batch-split (row-complete) access for a PL-cut boundary buffer: port ``slot`` of ``n_ports``
    carries COMPLETE feature rows (a band of the outer/batch axis), not a feature slice. This is the
    mem-tile transpose (feature-split kernel access <-> batch-split PLIO) a reduction op (e.g.
    softmax, LayerNorm) needs; without it each PL stream would see part of every row.
    """
    inner = base.get('inner_dimension')
    outer = base.get('outer_dimension')
    if inner is None or outer is None:
        # Fallback for descriptors that omit the axis roles: on a 2-D boundary the batch axis
        # (outer) is the larger dim; the feature axis (inner) the other.
        outer = max(range(len(buf_dims)), key=lambda d: int(buf_dims[d]))
        inner = next((d for d in range(len(buf_dims)) if d != outer), outer)
    inner, outer = int(inner), int(outer)
    # The flip keeps the inner (feature) axis FULL and shards the outer (batch) axis. That only
    # works if the buffer actually holds the whole feature dimension; a feature-sharded cut buffer
    # would silently deliver partial rows.
    full = base.get('io_boundary_dimension')
    if full is not None and int(buf_dims[inner]) != int(full[inner]):
        raise NotImplementedError(
            f'cut row-join needs the full feature axis in the buffer, but buffer inner dim '
            f'{buf_dims[inner]} != full {full[inner]} (feature-sharded cut buffers unsupported).'
        )
    if int(buf_dims[outer]) % int(n_ports) != 0:
        raise NotImplementedError(
            f'cut row-join: {buf_dims[outer]} rows do not split evenly across {n_ports} PLIO ports.'
        )
    slice_outer = int(buf_dims[outer]) // int(n_ports)
    tiling = list(buf_dims)
    tiling[outer] = slice_outer  # full inner (all features), sliced outer (batch/n_ports)
    offset = [0 for _ in buf_dims]
    offset[outer] = int(slot) * slice_outer
    traversal = [
        {'dimension': outer, 'stride': tiling[outer], 'wrap': 1},
        {'dimension': inner, 'stride': tiling[inner], 'wrap': 1},
    ]
    desc = {
        'access': access,
        'buffer_dimension': list(buf_dims),
        'tiling_dimension': list(tiling),
        'io_tiling_dimension': list(tiling),
        'io_boundary_dimension': list(buf_dims),
        'offset': offset,
        'tile_traversal': traversal,
        'slice_dimension': outer,
        'inner_dimension': inner,
        'outer_dimension': outer,
    }
    if access == 'read':
        desc['boundary_dimension'] = list(buf_dims)
    return desc


def row_band_writer_descs(read_descs: Dict[int, Dict[str, Any]], port_base: int, count: int):
    """``count`` row-band writer descriptors (graph ports port_base..+count) over the buffer the
    consumer reads. Used when a row-complete cut-in's writer count differs from its consumer's
    port count (row_complete_writer_count), so the writers cannot mirror the reader descriptors."""
    base = read_descs[min(read_descs)]
    buf_dims = list(base['buffer_dimension'])
    return {
        int(port_base) + slot: row_band_descriptor(base, buf_dims, slot, count, 'write')
        for slot in range(int(count))
    }


def graph_input_port_descs(entry, ctx, port_base: int) -> Dict[int, Dict[str, Any]]:
    """Reader descriptors of a graph input's memtile buffer, keyed by graph port (port_base + the
    consumer's local port). The writer count may exceed the reader count only for a row-complete
    cut-in, whose writers are row bands built separately (row_band_writer_descs)."""
    consumer = entry.single_consumer()
    inst = ctx.ir.execution.get(consumer.node.name)
    binding = inst.ports.inputs[consumer.tensor]
    consumer_ports = consumer.selected_ports(binding.count)
    count = len(consumer_ports)
    rebalanced = _row_complete_cut_in(ctx, entry.logical_tensor) and int(entry.producer_port_count) != count
    if count != int(entry.producer_port_count) and not rebalanced:
        raise ValueError(
            f'{entry.logical_tensor}: graph-input producer_ports must match consumer port count '
            f'({entry.producer_port_count} != {count}).'
        )
    descs: Dict[int, Dict[str, Any]] = {}
    for local_port, port in enumerate(consumer_ports):
        graph_port = int(port_base) + int(local_port)
        descs[graph_port] = inst.variant.describe_input_staging(
            consumer.node, inst.config, consumer.tensor, int(port), None, None
        )
        rebase_descriptor_offset(descs[graph_port], consumer.offset_base)
        if binding.kind == PORT_KIND_STREAM:
            require_linear_stream_staging(entry.logical_tensor, descs[graph_port])
    return descs


def require_linear_stream_staging(tensor: str, desc: Dict[str, Any]) -> None:
    """A PLIO carries the tensor in linear order, so a stream endpoint on the boundary must too."""
    if desc.get('storage_layout') != STORAGE_LAYOUT_LINEAR:
        raise RuntimeError(
            f'{tensor}: a stream port on the graph boundary must stage in linear order, '
            f'got {desc.get("storage_layout")!r}.'
        )


def graph_input_full_descriptor(entry, ctx) -> Dict[str, Any]:
    consumer = entry.single_consumer()
    inst = ctx.ir.execution.get(consumer.node.name)
    port = int(consumer.selected_ports(inst.ports.inputs[consumer.tensor].count)[0])
    base = inst.variant.describe_input_staging(consumer.node, inst.config, consumer.tensor, port, None, None)
    rebase_descriptor_offset(base, consumer.offset_base)
    return host_visible_input_staging(base, offset=[0 for _ in base['io_tiling_dimension']])


def host_visible_input_staging(base: Dict[str, Any], *, stream: bool = False, offset=None) -> Dict[str, Any]:
    """Host-visible descriptor of one graph-input port.

    A DMA-fed buffer receives only the logical elements (`io_tiling_dimension`) and the DMA
    scatters them; a stream port receives the whole padded port tile, so its transfer shape
    is the staging `tiling_dimension`. `logical_origin` says where that window starts in the
    tensor, and travels unchanged: transport never recomputes where a port's data lives. A port
    that frames each inference in whole transfer units declares `transfer_bytes`, which travels too.
    """
    io_tile = list(base['io_tiling_dimension'])
    desc = {
        'access': 'write',
        'storage_layout': STORAGE_LAYOUT_LINEAR,
        'buffer_dimension': list(base['buffer_dimension']),
        'tiling_dimension': list(base['tiling_dimension']) if stream else list(io_tile),
        'io_tiling_dimension': list(io_tile),
        'io_boundary_dimension': list(base['io_boundary_dimension']),
        'offset': host_offsets(base) if offset is None else list(offset),
        'logical_origin': list(base['logical_origin']),
        'slice_dimension': int(base['slice_dimension']),
        'inner_dimension': int(base['inner_dimension']),
        'outer_dimension': int(base['outer_dimension']),
    }
    if 'transfer_bytes' in base:
        desc['transfer_bytes'] = int(base['transfer_bytes'])
    return desc


def host_offsets(desc: Dict[str, Any]) -> List[int]:
    """Where a port sits among its peers, in logical units: the coordinate memtile sharding groups
    ports by. Where its data lands in the tensor is `logical_origin`, which its op publishes.
    """
    offsets = [int(x) for x in desc['offset']]
    io_tile = [int(x) for x in desc['io_tiling_dimension']]
    traversal = list(desc.get('tile_traversal', ()))

    out: List[int] = []
    for dim, offset in enumerate(offsets):
        if offset == 0:
            out.append(0)
            continue
        slice_extent = None
        for item in traversal:
            if int(item.get('dimension', -1)) != dim:
                continue
            stride = int(item.get('stride', 0))
            wrap = int(item.get('wrap', 0))
            if stride > 0 and wrap > 0:
                slice_extent = stride * wrap
                break
        if slice_extent and offset % slice_extent == 0:
            out.append((offset // slice_extent) * int(io_tile[dim]))
        else:
            out.append(offset)
    return out


def graph_input_writer_port_descs(
    read_descs: Dict[int, Dict[str, Any]], *, stream: bool = False
) -> Dict[int, Dict[str, Any]]:
    return {int(port): host_visible_input_staging(base, stream=stream) for port, base in read_descs.items()}


def graph_input_unit_box(descs: Dict[int, Dict[str, Any]], ports: List[int]):
    if not ports:
        raise ValueError('graph-input shard unit cannot be empty.')
    first = descs[int(ports[0])]
    rank = len(first['offset'])
    base = [None for _ in range(rank)]
    limit = [None for _ in range(rank)]
    for port in ports:
        desc = descs[int(port)]
        if len(desc['offset']) != rank:
            raise ValueError('graph-input port descriptors have inconsistent rank.')
        tile = list(desc['io_tiling_dimension'])
        offset = list(desc['offset'])
        for dim in range(rank):
            start = int(offset[dim])
            end = start + int(tile[dim])
            base[dim] = start if base[dim] is None else min(int(base[dim]), start)
            limit[dim] = end if limit[dim] is None else max(int(limit[dim]), end)
    return [int(v) for v in base], [int(limit[d] - base[d]) for d in range(rank)]


def graph_input_port_descriptor(entry, port: int) -> Dict[str, Any]:
    try:
        return copy.deepcopy(entry.graph_input.port_descriptors[int(port)])
    except KeyError as exc:
        raise RuntimeError(f'{entry.logical_tensor}: missing graph-input descriptor for port {port}.') from exc


def graph_input_writer_port_descriptor(entry, port: int) -> Dict[str, Any]:
    try:
        return copy.deepcopy(entry.graph_input.writer_descriptors[int(port)])
    except KeyError as exc:
        raise RuntimeError(f'{entry.logical_tensor}: missing graph-input writer descriptor for port {port}.') from exc
