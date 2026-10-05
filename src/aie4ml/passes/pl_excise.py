# Copyright 2026 Advent Lab, aie4ml

"""Excise layers marked ``run_on='pl'`` from the AIE graph so they can run on the PL."""

from __future__ import annotations

from typing import List

from ..ir import PLCut, get_backend_context
from .base import AIEPass

# Ops that reduce over the feature axis and therefore need COMPLETE feature rows on the PL kernel
# (each PLIO stream must carry whole rows, not feature-halves). Drives the mem-tile row-join in the
# transport materialize pass. Elementwise ops (activations, add) are fine with the default split.
# A dense layer contracts over the input features, so every output needs the whole input row.
_FEATURE_REDUCTION_OPS = frozenset({'softmax', 'layer_norm', 'dense'})
# Ops a SUBGRAPH cut can fuse into one kernel (one io_parallel hls4ml sub-model, row by row).
_GROUPABLE_OPS = frozenset({'softmax', 'dense'})


class ExcisePLNodes(AIEPass):
    """Cut layers marked ``run_on='pl'`` out of the AIE graph.

    Runs BEFORE ``resolve``, which is what mints execution instances -- so an excised node never
    gets one, and every later stage therefore skips it for free (``if not inst: continue`` in pack,
    placement, transport and the writer's layer collection). The AIE graph is left split in two,
    rejoined through the fabric:

        AIE(... -> dense_1) -> PLIO_ofm -> [PL kernel] -> PLIO_ifm -> AIE(dense_2 -> ...)

    The cut itself is pure boundary bookkeeping: the excised node's INPUT tensor becomes a graph
    OUTPUT and its OUTPUT tensor becomes a graph INPUT. 
    """

    def __init__(self):
        self.name = 'excise_pl_nodes'

    def transform(self, model_or_ctx) -> bool:
        ctx = get_backend_context(model_or_ctx)
        graph = ctx.ir.logical

        pl_nodes = [n for n in graph.nodes if str(n.directives.get('run_on', 'aie')).lower() == 'pl']
        if not pl_nodes:
            return False

        self._check_config(ctx, pl_nodes)
        # Names of every layer going to the PL: used to reject a cut tensor that fans out to a
        # SECOND PL cut (two PLIO taps off one tensor -- unsupported), while allowing fanout to
        # ordinary on-chip AIE consumers (e.g. a residual add).
        self._pl_names = {n.name for n in pl_nodes}
        # Back-to-back PL layers become ONE subgraph cut (one fused kernel), not separate cuts.
        for group in self._groups(pl_nodes):
            if len(group) == 1:
                self._excise(graph, group[0])
            else:
                self._excise_group(graph, group)
        return True

    # -- guards ---------------------------------------------------------------------------

    def _check_config(self, ctx, pl_nodes: List) -> None:
        """Config-level preconditions for offloading anything to the PL. Checked once."""
        names = ', '.join(self._layer(n) for n in pl_nodes)

        target = str(ctx.aie_config.get('Target', 'aie')).lower()
        if target != 'hardware':
            raise ValueError(
                f"run_on='pl' ({names}) requires AIEConfig.Target='hardware', got {target!r}. "
                "With target='aie' no PL is emitted at all, so cutting the graph would leave the "
                'AIE array with PLIO ports that nothing drives.'
            )

        mode = str(ctx.aie_config.get('PLDataMoverMode', 'benchmark')).lower()
        if mode != 'memory_stream':
            raise NotImplementedError(
                f"run_on='pl' ({names}) currently requires PLDataMoverMode='memory_stream', got "
                f"{mode!r}. 'benchmark' uses one combined CU that owns every PLIO port and preloads "
                "all iterations on-chip; 'external_stream' is structurally compatible but not yet "
                'wired up.'
            )

    @staticmethod
    def _groups(pl_nodes: List) -> List[List]:
        """Connected runs of PL layers (a PL layer feeding another PL layer joins its group), each
        in graph (topological) order."""
        group_of = {n.name: [n] for n in pl_nodes}
        for node in pl_nodes:
            for tensor in node.inputs:
                producer = tensor.producer
                if producer is not None and producer.name in group_of:
                    a, b = group_of[producer.name], group_of[node.name]
                    if a is not b:
                        a.extend(b)
                        for member in b:
                            group_of[member.name] = a
        order = {n.name: i for i, n in enumerate(pl_nodes)}
        unique = {id(g): g for g in group_of.values()}.values()
        return [sorted(g, key=lambda n: order[n.name]) for g in unique]

    # -- the cut --------------------------------------------------------------------------

    def _excise(self, graph, node) -> None:
        layer = self._layer(node)

        # Weighted layers (layer_norm gamma/beta, ...) CAN run on the PL: the PL kernel gets its
        # weights baked into the hls4ml firmware (the generated top), and _cut_node drops the param
        # tensors from the AIE graph. Only the ACTIVATION inputs become cut-outs.
        activations = [t for t in node.inputs if not t.is_parameter]
        if not activations or len(node.outputs) != 1:
            raise ValueError(
                f"{layer}: run_on='pl' requires >=1 activation input(s) and a single output; got "
                f'{len(activations)} input(s) and {len(node.outputs)} output(s).'
            )

        out_tv = node.outputs[0]

        # Each input becomes a cut-out (AIE -> PL): validate it is an INTERMEDIATE tensor (an AIE
        # stage in front) with no fanout (not broadcast to AIE and PL at once).
        for in_tv in activations:
            producer = in_tv.producer
            # A placeholder producer (a folded concat/slice view, e.g. the MLP row-concat feeding
            # head_ln) still MATERIALIZES a real buffer in transport, so it is a valid intermediate
            # to cut against. Only a genuinely producer-less tensor (a true graph input) has no AIE
            # stage in front -- reject that (input-adjacent offload is not wired here).
            # A declared MODEL INPUT is fine (input-adjacent cut): the merged lowering no longer emits an
            # explicit 'input' node, so the model input is producer-less. It is not re-tapped from the AIE;
            # it stays a graph input and pl_offload feeds the PL kernel from its own DDR mover.
            if producer is None and in_tv.name not in graph.input_tensor_names:
                raise ValueError(
                    f"{layer}: run_on='pl' requires an INTERMEDIATE layer, but its input {in_tv.name!r} "
                    'is a graph input -- there is no AIE stage in front of it to cut against. To source '
                    "the array from the fabric instead, use PLDataMoverMode='external_stream'."
                )
            # Fanout at the cut IS allowed: the tensor keeps its on-chip consumers (_cut_node only
            # drops THIS node) and is also marked a graph output, so collect.py emits both the
            # producer->on-chip-consumer edge and the producer->graph_output (PLIO) edge. The only
            # unsupported case is a feed shared with ANOTHER PL cut -- two PLIO taps off one tensor.
            pl_others = [c.name for c in in_tv.consumers if c is not node and c.name in self._pl_names]
            if pl_others:
                raise NotImplementedError(
                    f'{layer}: its input {in_tv.name!r} also feeds PL layer(s) {pl_others}; a tensor '
                    'feeding two PL cuts (two PLIO taps) is not supported.'
                )

        # OUTPUT-ADJACENT cut (the mirror of the input-adjacent one): the layer's output is the model
        # output, so its PL result goes straight to DDR through the model's s2mm instead of back into
        # the AIE. Only a single-output layer with no other (AIE) consumer of that output.
        output_adjacent = out_tv.name in graph.output_tensor_names
        if output_adjacent and out_tv.consumers:
            raise NotImplementedError(
                f"{layer}: run_on='pl' on a layer whose output is the model output AND also feeds AIE "
                f'layers {[c.name for c in out_tv.consumers]} is not supported.'
            )
        if not output_adjacent and not out_tv.consumers:
            raise ValueError(f'{layer}: output {out_tv.name!r} has no consumers; nothing to cut back into.')

        width = self._cut_width(layer, activations + [out_tv])

        # remove_node(mode='cut') leaves the IR intentionally invalid until the marks land: out_tv is
        # now producer-less, which verify() rejects unless it is a declared graph input.
        graph.remove_node(node, mode='cut')
        for in_tv in activations:
            if in_tv.name not in graph.input_tensor_names:  # input-adjacent: fed by its own mover instead
                graph.mark_graph_output(in_tv.name)  # AIE -> PL (one per input)
        if output_adjacent:  # PL -> DDR: no longer an AIE graph output; kept as a tensor for its precision
            graph.output_tensor_names.remove(out_tv.name)
        else:
            graph.mark_graph_input(out_tv.name)      # PL  -> AIE
        graph.pl_cuts.append(
            PLCut(
                node_name=node.name,
                source_layer=layer,
                cut_out_tensors=tuple(t.name for t in activations),
                cut_in_tensor=out_tv.name,
                width=width,
                reduces_features=node.op_type in _FEATURE_REDUCTION_OPS,
                output_adjacent=output_adjacent,
            )
        )

        ins = ', '.join(t.name for t in activations)
        print(
            f"[aie4ml] run_on='pl': excised {layer!r} from the AIE graph "
            f"(AIE -> [{ins}] -> PL -> {out_tv.name} -> {'DDR (model output)' if output_adjacent else 'AIE'})."
        )

    def _excise_group(self, graph, members) -> None:
        """Cut a SUBGRAPH of back-to-back PL layers as ONE PL kernel.

        v1 scope: a chain of dense/softmax layers with a single activation input from the AIE and a
        single output back to the AIE. The tensors between members stay inside the PL kernel, so they
        leave the IR; their precisions are recorded on the cut for the kernel generator.
        """
        layers = [self._layer(m) for m in members]
        label = f'{layers[0]}_to_{layers[-1]}'
        names = {m.name for m in members}

        bad = [self._layer(m) for m in members if m.op_type not in _GROUPABLE_OPS]
        if bad:
            raise NotImplementedError(
                f'PL subgraph {layers}: {bad} cannot be fused yet (supported: {sorted(_GROUPABLE_OPS)}).'
            )
        for m in members:
            if len([t for t in m.inputs if not t.is_parameter]) != 1 or len(m.outputs) != 1:
                raise NotImplementedError(f'PL subgraph {layers}: {self._layer(m)} is not single-input/single-output.')

        inputs = {t.name: t for m in members for t in m.inputs
                  if not t.is_parameter and (t.producer is None or t.producer.name not in names)}
        outputs = [m.outputs[0] for m in members
                   if m.outputs[0].name in graph.output_tensor_names
                   or any(c.name not in names for c in m.outputs[0].consumers)]
        interior = [m.outputs[0] for m in members if m.outputs[0] not in outputs]
        if len(inputs) != 1 or len(outputs) != 1:
            raise NotImplementedError(
                f'PL subgraph {layers}: needs exactly one input from and one output to the AIE, got '
                f'inputs={sorted(inputs)} outputs={[t.name for t in outputs]}.'
            )
        in_tv, out_tv = next(iter(inputs.values())), outputs[0]
        if in_tv.producer is None and in_tv.name not in graph.input_tensor_names:
            raise ValueError(f'PL subgraph {layers}: its input {in_tv.name!r} has no producer; no AIE stage to cut against.')
        if out_tv.name in graph.output_tensor_names:
            raise ValueError(f'PL subgraph {layers}: its output {out_tv.name!r} is the model output.')
        pl_others = [c.name for c in in_tv.consumers if c.name not in names and c.name in self._pl_names]
        if pl_others:
            raise NotImplementedError(f'PL subgraph {layers}: its input {in_tv.name!r} also feeds PL layer(s) {pl_others}.')

        width = self._cut_width(label, [in_tv, out_tv])
        recorded = tuple((self._layer(m), m.outputs[0].precision) for m in members)
        for m in members:
            graph.remove_node(m, mode='cut')
        for t in interior:  # now producer- and consumer-less; it only exists inside the PL kernel
            graph.tensors.pop(t.name, None)
        if in_tv.name not in graph.input_tensor_names:  # input-adjacent: fed by its own mover instead
            graph.mark_graph_output(in_tv.name)
        graph.mark_graph_input(out_tv.name)
        graph.pl_cuts.append(
            PLCut(
                node_name=f'{label}_aie',
                source_layer=label,
                cut_out_tensors=(in_tv.name,),
                cut_in_tensor=out_tv.name,
                width=width,
                reduces_features=any(m.op_type in _FEATURE_REDUCTION_OPS for m in members),
                members=recorded,
            )
        )
        print(
            f"[aie4ml] run_on='pl': excised subgraph {layers} from the AIE graph as one PL kernel "
            f'(AIE -> [{in_tv.name}] -> PL -> {out_tv.name} -> AIE).'
        )

    @staticmethod
    def _cut_width(layer: str, tensors) -> int:
        """Element width in bits shared by every cut tensor.
        But all widths must agree."""
        widths = []
        for tensor in tensors:
            precision = getattr(tensor, 'precision', None)
            width = getattr(precision, 'width', None)
            if width is None:
                raise ValueError(f'{layer}: tensor {tensor.name!r} has no resolved precision width.')
            widths.append(int(width))
        if len(set(widths)) != 1:
            raise NotImplementedError(
                f'{layer}: a PL cut carries raw AXI-stream bytes, so all cut tensors must share an '
                f'element width; got {widths} for {[t.name for t in tensors]}.'
            )
        return widths[0]

    @staticmethod
    def _layer(node) -> str:
        """User-facing layer name ('softmax_0'), falling back to the IR node name."""
        return str(node.metadata.get('source_layer') or node.name)
