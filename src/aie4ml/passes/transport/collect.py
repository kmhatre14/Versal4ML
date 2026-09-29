from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

from ...errors import ConfigRefused
from ...ir import ExecutionView, OpNode
from ...op_impls.utils.tensor_view import map_view_axis
from .boundary import row_complete_writer_count
from .model import Connection, EdgeEntry, Endpoint


class TransportCollector:
    """Expand the execution graph's connectivity, views included, into semantic transport entries.

    It reads the execution IR only: entries, the values they read and write, and the graph boundary.
    """

    def __init__(self, execution, ctx=None):
        self.execution = execution
        # The backend context is optional: only the PL re-multicast relay needs it (it reads the
        # logical IR's pl_cuts and tensor shapes, which the execution IR does not carry). Callers
        # that only probe connectivity (e.g. the parallelism search) may omit it.
        self.ctx = ctx
        self.producers: Dict[str, Tuple[OpNode, str]] = {
            tname: (inst.node, inst.ports.outputs[tname].group) for inst in execution for tname in inst.outputs
        }
        # Re-multicast relay: cut-in tensors sliced into row-groups get their graph-input PLIO
        # writer count PINNED to K/G here (K = PL kernel shard count, G = #row-groups) so the memtile
        # fans K writers out to the consumer's cascade columns instead of demanding one PLIO port per
        # column. Keyed by cut-in tensor name; filled by _pin_relay_writer_count, consumed in _group_edges.
        self._graph_input_writer_counts: Dict[str, int] = {}

    def collect(self) -> List[EdgeEntry]:
        return self._group_edges(self._collect_connections())

    def input_connections(self, inst) -> List[Connection]:
        """The legs into one instance: from a kernel, through a folded view, or from the graph boundary."""
        connections: List[Connection] = []
        for item in inst.inputs:
            tname = item.tensor
            cg = inst.ports.inputs[tname].group
            view = self.execution.values[tname].view
            if view is not None:
                if view.kind == 'concat':
                    connections.extend(self._concat_connections(inst.node, tname, cg, view))
                else:
                    connections.append(self._slice_connection(inst.node, tname, cg, view))
            elif tname in self.producers:
                p, pg = self.producers[tname]
                connections.append(Connection(tname, Endpoint(p, tname, pg), Endpoint(inst.node, tname, cg)))
            else:
                connections.append(
                    Connection(tname, Endpoint(None, tname, 'graph_input'), Endpoint(inst.node, tname, cg))
                )
        return connections

    def output_connections(self, inst, read) -> List[Connection]:
        """The graph-boundary legs out of one instance: its graph outputs, and any output nothing in `read` reads."""
        return [
            Connection(tname, Endpoint(inst.node, tname, inst.ports.outputs[tname].group), None)
            for tname in inst.outputs
            if tname in self.execution.graph_outputs or tname not in read
        ]

    def _collect_connections(self) -> List[Connection]:
        for name in self.execution.graph_outputs:
            view = self.execution.values[name].view
            if view is not None:
                raise NotImplementedError(f'{name}: {view.kind}-backed graph outputs are not implemented.')

        connections: List[Connection] = []
        read: set[str] = set()
        for inst in self.execution:
            connections.extend(self.input_connections(inst))
            for item in inst.inputs:
                view = self.execution.values[item.tensor].view
                read.update(view.sources if view is not None else (item.tensor,))
        for inst in self.execution:
            connections.extend(self.output_connections(inst, read))
        return connections

    def _slice_connection(
        self,
        consumer: OpNode,
        slice_tensor: str,
        consumer_group: str,
        view: ExecutionView,
    ) -> Connection:
        part = view.parts[0]
        source_name = part.source
        producer, producer_group = self._kernel_source(
            slice_tensor,
            source_name,
            view_kind='slice',
        )
        if producer is None:
            # Slice of a GRAPH INPUT (a PL-cut tensor, e.g. a LayerNorm output that
            # DecomposeMlpRows slices into MLP row-groups). There is no AIE producer to read
            # ports from; instead the graph-input buffer is the full source tensor and this
            # consumer reads a window of it. Compute the window (offset + full-buffer extent) in
            # the CONSUMER's buffer coordinates so graph_input_port_descs can deliver the slice.
            return self._graph_input_slice_connection(
                consumer, slice_tensor, consumer_group, source_name,
                int(slice_view['axis']), int(slice_view['start']), int(slice_view['extent']),
            )
        ports, offset_base, buffer_dimension = self._slice_producer_ports(
            producer,
            source_name,
            view.axis,
            part.start,
            part.extent,
        )
        return Connection(
            slice_tensor,
            Endpoint(
                producer,
                source_name,
                producer_group,
                ports=ports,
                offset_base=offset_base,
                buffer_dimension=buffer_dimension,
            ),
            Endpoint(consumer, slice_tensor, consumer_group),
        )

    def _graph_input_slice_connection(
        self, consumer: OpNode, slice_tensor, consumer_group: str, source_name: str,
        axis: int, start: int, extent: int,
    ) -> Connection:
        """A slice whose source is a graph input (a PL-cut tensor sliced into row-groups by
        DecomposeMlpRows). Each row-group buffer holds THIS slice's tokens (not a window of the full
        tensor). The PL kernel emits K row-partitioned output streams; a group covering extent tokens
        is written by K/G of them (row-contiguous), then the memtile fans those K/G writers out to
        the consumer's cascade columns. So logical_tensor is the cut-in (for PLIO/boundary
        accounting) and producer_port_count is pinned to K/G (see _pin_relay_writer_count).
        """
        self._pin_relay_writer_count(source_name, extent)
        return Connection(
            source_name,
            Endpoint(None, source_name, 'graph_input'),
            Endpoint(consumer, slice_tensor.name, consumer_group),
        )

    def _pin_relay_writer_count(self, cut_in_name: str, extent: int) -> None:
        """Pin the per-row-group PLIO writer count K/G for a sliced cut-in. K = PL kernel shard
        count = the cut-out producer's output port count; G = full_tokens / extent (the row-group
        count). Stored per cut-in tensor for _group_edges to apply. A no-op without a context."""
        if self.ctx is None:
            return
        cut = next((c for c in self.ctx.ir.logical.pl_cuts if c.cut_in_tensor == cut_in_name), None)
        if cut is None:
            return
        cut_out = cut.cut_out_tensors[0]
        producer = self.ctx.ir.logical.tensors[cut_out].producer
        if producer is None:
            return
        producer_inst = self._kernel_inst(producer)
        if producer_inst is None:  # a partial execution graph (parallelism probe) may omit it
            return
        k = int(producer_inst.ports.outputs[cut_out].count)
        full = int(self.ctx.ir.logical.tensors[cut_in_name].shape[-2])  # token axis of (b, tok, feat)
        groups = max(1, full // int(extent))
        if k % groups != 0:
            raise ConfigRefused(
                f'{cut_in_name}: PL kernel shard count {k} is not divisible by {groups} row-groups; '
                'the re-multicast relay needs K/G whole streams per group.'
            )
        self._graph_input_writer_counts[cut_in_name] = k // groups

    def _slice_producer_ports(
        self, producer: OpNode, source_tensor: str, axis: int, start: int, extent: int
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
        inst = self._kernel_inst(producer)
        view = inst.port_views[source_tensor]
        axis_dim = self._view_axis_to_buffer_dim(view, axis)
        total_ports = int(inst.ports.outputs[source_tensor].count)
        end = int(start) + int(extent)

        overlapping = []
        for port in range(total_ports):
            desc = inst.variant.describe_output_staging(producer, inst.config, source_tensor, port, None)
            port_start, port_end = self._descriptor_axis_range(desc, axis_dim)
            if port_start < end and port_end > start:
                overlapping.append((int(port), port_start, port_end, desc))

        if not overlapping:
            raise ConfigRefused(
                f'{source_tensor}: slice range [{start}, {end}) overlaps no producer port on axis {axis}.'
            )

        # Whole-port slice: every overlapping port lies inside the slice, and together
        # they tile it exactly. This is the case when the producer partitions the SAME
        # axis being sliced (e.g. a row-partitioned LayerNorm sliced on the token axis).
        if all(port_start >= start and port_end <= end for _, port_start, port_end, _ in overlapping):
            ranges = sorted((port_start, port_end) for _, port_start, port_end, _ in overlapping)
            contiguous = all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))
            if ranges[0][0] != start or ranges[-1][1] != end or not contiguous:
                raise ConfigRefused(
                    f'{source_tensor}: slice range [{start}, {end}) does not align exactly with producer ports.'
                )
            dims = list(overlapping[0][3]['buffer_dimension'])
            dims[axis_dim] = int(extent)
            base = tuple(int(start) if dim == axis_dim else 0 for dim in range(len(dims)))
            return tuple(port for port, _, _, _ in overlapping), base, tuple(dims)

        # Sub-port ("packed") slice: exactly ONE port overlaps and it strictly contains
        # the slice, so the sub-range can be read via offset_base + a narrowed
        # buffer_dimension. This covers the class-token slice (token 0 of a
        # row-partitioned producer, which lands wholly inside that producer's port 0).
        #
        # The single-port requirement is load-bearing. If the producer partitions a
        # DIFFERENT axis than the one being sliced (e.g. a feature-partitioned residual
        # Add sliced on the token axis), then EVERY port spans the full slice range on
        # the slice axis and each holds a different piece of the other axis. Returning
        # the first such port would silently drop the data in all the others -- a
        # miscompile, not an error. Refuse instead: the producer must be re-staged to
        # partition the slice axis (see the elementwise 'staging_contract' override).
        if len(overlapping) == 1:
            port, port_start, port_end, desc = overlapping[0]
            if port_start <= start and port_end >= end:
                dims = list(desc['buffer_dimension'])
                dims[axis_dim] = int(extent)
                base = tuple(int(start) if dim == axis_dim else 0 for dim in range(len(dims)))
                return (port,), base, tuple(dims)
            raise ConfigRefused(
                f'{source_tensor}: slice range [{start}, {end}) crosses producer port {port} '
                f'range [{port_start}, {port_end}); packed slice/relay is not implemented.'
            )

        spanning = [p for p, port_start, port_end, _ in overlapping if port_start <= start and port_end >= end]
        if len(spanning) > 1:
            raise ConfigRefused(
                f'{source_tensor}: slice range [{start}, {end}) on axis {axis} is spanned by '
                f'{len(spanning)} producer ports {spanning} of {producer.name!r}, i.e. the producer '
                f'partitions a different axis than the one being sliced. Each port holds only part of '
                f'the sliced data, so no single-port read is correct. Re-stage the producer to partition '
                f'axis {axis} (for an elementwise op, pin staging_contract).'
            )
        raise ConfigRefused(
            f'{source_tensor}: slice range [{start}, {end}) does not align exactly with producer ports.'
        )

    def _concat_connections(
        self,
        consumer: OpNode,
        concat_tensor: str,
        consumer_group: str,
        concat_view: ExecutionView,
    ) -> List[Connection]:
        ports_by_source = self._concat_consumer_ports(consumer, concat_tensor, concat_view)
        conns: List[Connection] = []
        for part in concat_view.parts:
            source_name = part.source
            ports = tuple(ports_by_source[source_name])
            if not ports:
                continue
            offset_base = self._concat_consumer_offset_base(consumer, concat_tensor, concat_view, part.start)
            producer, producer_group = self._kernel_source(
                concat_tensor,
                source_name,
                view_kind='concat',
            )
            conns.append(
                Connection(
                    concat_tensor,
                    Endpoint(producer, source_name, producer_group),
                    Endpoint(
                        consumer,
                        concat_tensor,
                        consumer_group,
                        ports=ports,
                        offset_base=offset_base,
                    ),
                )
            )
        return conns

    def _concat_consumer_offset_base(
        self, consumer: OpNode, concat_tensor: str, concat_view: ExecutionView, start: int
    ) -> Tuple[int, ...]:
        inst = self._kernel_inst(consumer)
        view = inst.port_views[concat_tensor]
        axis_dim = self._view_axis_to_buffer_dim(view, concat_view.axis)
        return tuple(int(start) if dim == axis_dim else 0 for dim in range(view.rank))

    def _concat_consumer_ports(
        self, consumer: OpNode, concat_tensor: str, concat_view: ExecutionView
    ) -> Dict[str, List[int]]:
        inst = self._kernel_inst(consumer)
        if inst is None:
            raise RuntimeError(f'{concat_tensor}: concat consumer {consumer.name!r} is not resolved.')
        total_ports = int(inst.ports.inputs[concat_tensor].count)
        slices = [(part.source, part.start, part.start + part.extent) for part in concat_view.parts]
        out: Dict[str, List[int]] = {name: [] for name, _, _ in slices}
        axis = concat_view.axis
        view = inst.port_views[concat_tensor]
        axis_dim = self._view_axis_to_buffer_dim(view, axis)
        for port in range(total_ports):
            desc = inst.variant.describe_input_staging(consumer, inst.config, concat_tensor, port, None, None)
            start, end = self._descriptor_axis_range(desc, axis_dim)

            owners = [name for name, lo, hi in slices if start >= lo and end <= hi]
            if len(owners) != 1:
                raise ConfigRefused(
                    f'{concat_tensor}: concat consumer port {port} axis {axis} range [{start}, {end}) does not '
                    'fit exactly inside one concat input slice; packed concat/relay is not implemented.'
                )
            out[owners[0]].append(int(port))
        return out

    @staticmethod
    def _descriptor_axis_range(desc: Dict[str, Any], dim: int) -> Tuple[int, int]:
        start = int(desc['offset'][dim])
        extent = int(desc['io_tiling_dimension'][dim])
        if extent <= 0:
            raise RuntimeError(f'invalid descriptor extent {extent} on dim{dim}.')
        return start, start + extent

    @staticmethod
    def _view_axis_to_buffer_dim(view, axis: int) -> int:
        rank = int(view.rank)
        normalized = int(axis)
        if normalized < 0:
            normalized += rank
        if normalized < 0 or normalized >= rank:
            raise ValueError(f'view axis {axis} is out of range for rank {rank}.')
        real_axis = map_view_axis(view, normalized)
        return int(view.buffer_order.index(int(real_axis)))

    # -------------------------------------------------------------------------
    # Group edges
    # -------------------------------------------------------------------------

    def _group_edges(self, connections: Iterable[Connection]) -> List[EdgeEntry]:
        grouped: Dict[Tuple[str, str, str, str], EdgeEntry] = {}

        for c in connections:
            consumer = c.consumer
            consumer_tensor = consumer.tensor if consumer is not None else c.logical_tensor
            consumer_group = consumer.group if consumer is not None else 'graph_output'
            key = (c.producer.tensor, c.producer.group, consumer_tensor, consumer_group)
            if key not in grouped:
                grouped[key] = EdgeEntry(
                    logical_tensor=c.logical_tensor,
                    producer=c.producer,
                    producer_port_count=self._producer_port_count(c.producer),
                )

            e = grouped[key]
            if e.producer != c.producer:
                raise RuntimeError(f'{c.logical_tensor}: inconsistent producer endpoint for grouped edge.')

            if c.consumer is None:
                e.graph_output = True
            else:
                e.consumers.append(c)
                if c.producer.node is None:
                    pinned = self._graph_input_writer_counts.get(c.logical_tensor)
                    if pinned is not None:
                        # Re-multicast relay: K/G PLIO writers feed the memtile, which fans out to
                        # the consumer's cascade columns -- do NOT bump to the consumer port count.
                        e.producer_port_count = int(pinned)
                    else:
                        e.producer_port_count = row_complete_writer_count(
                            self.ctx,
                            c.logical_tensor,
                            max(e.producer_port_count, self._consumer_port_count(c.consumer)),
                        )

        return list(grouped.values())

    def _kernel_source(
        self,
        logical_tensor: str,
        source_name: str,
        *,
        view_kind: str,
    ) -> Tuple[OpNode, str]:
        if source_name in self.producers:
            return self.producers[source_name]

        value = self.execution.values.get(source_name)
        if value is None:
            raise ValueError(f'{logical_tensor}: {view_kind} source tensor {source_name!r} does not exist.')
        if value.view is not None:
            raise NotImplementedError(
                f'{logical_tensor}: chained view transport through {value.view.kind} '
                f'{value.view.node!r} is not implemented.'
            )
        if value.producer is not None:
            raise RuntimeError(
                f'{logical_tensor}: {view_kind} source producer {value.producer!r} has no resolved ' 'execution output.'
            )
        if source_name not in self.execution.graph_inputs:
            raise RuntimeError(
                f'{logical_tensor}: {view_kind} source tensor {source_name!r} has no producer and is not a '
                'declared graph input.'
            )
        # A view (slice) whose source is a graph input -- e.g. a PL-cut LayerNorm output (cut_in
        # tensor) that DecomposeMlpRows then slices into MLP row-groups. There is no AIE producer;
        # the graph input itself is the source. Signal that with a (None, 'graph_input') endpoint so
        # the caller routes the slice as a windowed read of the graph-input buffer.
        return (None, 'graph_input')

    def _kernel_inst(self, node):
        return self.execution.get(node.name) if node else None

    def _producer_port_count(self, endpoint: Endpoint):
        if endpoint.node is None:
            return 1
        total = self._kernel_inst(endpoint.node).ports.outputs[endpoint.tensor].count
        return len(endpoint.selected_ports(total))

    def _consumer_port_count(self, endpoint: Endpoint):
        total = self._kernel_inst(endpoint.node).ports.inputs[endpoint.tensor].count
        return len(endpoint.selected_ports(total))
