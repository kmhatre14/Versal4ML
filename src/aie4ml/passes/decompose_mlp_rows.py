"""Split a token-independent op chain on the token (M/row) axis when its widest
op cannot fit one data bank at any legal N split.

A Dense whose output row-tile ``M * ceil(N / rows)`` exceeds one 16 KB bank cannot
be tiled by the resolver, because the resolver only splits N (``cas_num``) and K
(``cas_length``) -- never the token/M axis. The MLP ``fc1`` (embed->4*embed) is the
canonical case: at seq_len > ~170 its ``(M, 4*embed)`` output overflows even at the
maximum ``cas_num``.

Rather than teach every kernel an M split (which forces a >8-port memtile gather at
the wide intermediate), this pass keeps each op ordinary and instead **replicates
the whole token-independent sub-chain over G row-groups**, slicing the chain input
on the M axis and concatenating the outputs. The wide intermediate (``4*embed``)
stays *inside* a row-group; the concat happens only at the chain's narrow output
(back to ``embed`` wide), so the gather is a few ports -- well under the memtile
limit. This is the same slice/compute/concat shape the attention head decomposition
already uses, applied to the token axis.

Chain matched: a Dense with an overflowing output, followed by the run of
single-consumer token-independent ops (``dense``/``activation``) up to (but not
including) the first op that mixes tokens or operands (e.g. the residual ``add``).
For the ViT MLP this is ``fc1 -> relu -> fc2 -> out_act``.
"""

from __future__ import annotations

from typing import List, Optional

from typing import Dict

from ..ir import OpNode, TensorVar, get_backend_context, set_input_roles
from ..ir.graph import input_tensor_for_role
from ..op_impls.utils.precision import storage_bytes_for_spec
from .base import AIEPass

# Ops that are pure token-wise maps: each output row depends only on the same
# input row, so slicing the M axis and processing groups independently is exact.
# LayerNorm is deliberately EXCLUDED: it is left as a region boundary because it
# already row-splits internally (its finer row-ports fit inside a coarser concat
# slice), so a concat that feeds a LayerNorm is consumed within-slice and legal.
_TOKENWISE_OPS = ('dense', 'activation', 'add', 'merge')


class DecomposeMlpRows(AIEPass):
    """Replicate an overflowing token-independent Dense chain over M row-groups."""

    def __init__(self):
        self.name = 'decompose_mlp_rows'

    def transform(self, model_or_ctx) -> bool:
        ctx = get_backend_context(model_or_ctx)
        graph = ctx.ir.logical
        rows = max(1, int(getattr(ctx.device, 'rows', 1)))
        bank = int(getattr(ctx.device, 'bank_mem_bytes', 0) or 0)
        if bank <= 0:
            return False

        changed = False
        # Snapshot: decomposition mutates the node list.
        for node in list(graph.nodes):
            if node.op_type != 'dense':
                continue
            if id(node) not in {id(n) for n in graph.nodes}:
                continue
            g = self._row_groups_needed(node, rows, bank)
            if g <= 1:
                continue
            g = self._align_groups_to_producer(node, g)
            dead: Dict[int, OpNode] = {}
            self._decompose_chain(graph, node, g, dead)
            self._purge(graph, dead)
            changed = True

        if changed:
            self._reorder_topologically(graph)
        return changed

    # -- overflow detection ------------------------------------------------- #
    def _row_groups_needed(self, dense: OpNode, rows: int, bank: int) -> int:
        """Smallest G dividing M so the output row-tile fits one bank; 1 if it already does."""
        out = dense.outputs[0]
        shape = tuple(int(x) for x in out.shape)
        if len(shape) < 2:
            return 1
        m = int(shape[-2])
        n = int(shape[-1])
        # The dense kernel writes its FUSED output precision. FuseActivationCasts
        # (which runs after this pass) folds a following requantizing activation
        # into the dense, so the buffer the kernel materializes is that activation's
        # output precision (e.g. int8), not the dense's wide pre-activation value
        # (int16/int32). Measure the tile with the fused precision.
        out_prec = out.precision
        if len(out.consumers) == 1 and out.consumers[0].op_type == 'activation':
            out_prec = out.consumers[0].outputs[0].precision
        out_bytes = storage_bytes_for_spec(out_prec)
        # Best case the resolver can do without an M split: split N across `rows`
        # cores (cas_num), K via cascade (does not shrink the output tile).
        n_slice = -(-n // rows)  # ceil(n / rows)
        min_tile = m * n_slice * out_bytes
        if min_tile <= bank:
            return 1
        for g in range(2, m + 1):
            if m % g != 0:
                continue
            if (m // g) * n_slice * out_bytes <= bank:
                return g
        raise ValueError(
            f'{dense.name}: output {m}x{n} does not fit one {bank}B bank even split '
            f'into {m} single-row groups; token axis too large for this device.'
        )

    def _align_groups_to_producer(self, dense: OpNode, g_min: int) -> int:
        """Raise G to the smallest value >= g_min that divides the row-split of the
        input's producer.

        The MLP input (fc1's lhs) is produced by a LayerNorm that splits the token
        axis across `cas_num` cores, so its output buffer is partitioned into
        `cas_num` row-ports. The packed-slice transport requires each row-group
        slice to cover whole producer ports (a slice that straddles a port boundary
        is unsupported). m_slice = m/G aligns to the producer's m/cas_num ports iff
        G divides cas_num. We therefore snap G up to the smallest divisor of cas_num
        that still fits the fc1 tile (any G >= g_min does, since a larger G only
        shrinks the tile).
        """
        lhs = input_tensor_for_role(dense, 'lhs')
        producer = lhs.producer
        if producer is None:
            return g_min
        prod_cas = int((producer.directives.get('parallelism', {}) or {}).get('cas_num', 1) or 1)
        m = int(lhs.shape[-2])
        if prod_cas <= 1:
            return g_min
        for g in range(g_min, prod_cas + 1):
            if prod_cas % g == 0 and m % g == 0:
                return g
        # No divisor of cas_num is >= g_min and <= cas_num: the producer row-splits
        # more coarsely than fc1 needs. Fall back to cas_num itself (finest aligned
        # split), which fits since m/cas_num <= m/g_min.
        if m % prod_cas == 0:
            return prod_cas
        return g_min

    # -- chain discovery + rewrite ------------------------------------------ #
    def _decompose_chain(self, graph, head: OpNode, g: int, dead: Dict[int, OpNode]) -> None:
        chain = self._collect_tokenwise_chain(head, graph)
        chain_ids = {id(op) for op in chain}
        chain_out = chain[-1].outputs[0]

        m = int(chain_out.shape[-2])
        if m % g != 0:
            raise ValueError(f'{head.name}: token extent {m} not divisible by row-group count {g}.')
        m_slice = m // g
        axis_out = len(chain_out.shape) - 2

        # Per (group, original-tensor) map of the corresponding sliced/cloned tensor.
        # `cache` covers external tensors sliced on demand; `produced` covers tensors
        # produced by a cloned op in the same group.
        cache: dict = {}

        def group_input(tensor: TensorVar, gi: int) -> TensorVar:
            if tensor.is_parameter:
                return tensor  # weights/bias shared across groups
            key = (id(tensor), gi)
            if key in cache:
                return cache[key]
            # External tensor (produced outside the region): slice it on the M axis.
            axis = len(tensor.shape) - 2
            sl = self._make_row_slice(graph, f'{head.name}_g{gi}_{tensor.name}', tensor, gi * m_slice, m_slice, axis)
            cache[key] = sl
            return sl

        group_outs: List[TensorVar] = []
        for gi in range(g):
            for op in chain:
                resolved = [group_input(inp, gi) for inp in op.inputs]
                out_g = self._clone_tokenwise(graph, op, resolved, f'_g{gi}', m_slice)
                cache[(id(op.outputs[0]), gi)] = out_g
            group_outs.append(cache[(id(chain_out), gi)])

        concat = self._make_row_concat(graph, f'{head.name}_rows', group_outs, chain_out.shape, chain_out.precision, axis_out)

        # Rewire chain_out's consumers to read the concatenated result.
        for cons in list(chain_out.consumers):
            for i, inp in enumerate(cons.inputs):
                if inp is chain_out:
                    cons.inputs[i] = concat
            if chain_out.name in cons.roles:
                cons.roles[concat.name] = cons.roles.pop(chain_out.name)
            concat.consumers.append(cons)

        # If the region output is ITSELF a graph output (no on-chip consumer -- e.g. an
        # encoder-only ViT whose output is the last residual add, with no head LayerNorm to
        # consume it), the concat becomes the graph output. Retarget the name so the output does
        # not dangle at the now-dead chain_out (KeyError in transport collect otherwise).
        outs = graph.output_tensor_names
        if chain_out.name in outs:
            outs[outs.index(chain_out.name)] = concat.name

        # Drop the original chain nodes and their now-orphaned tensors.
        for op in chain:
            dead[id(op)] = op

    def _collect_tokenwise_chain(self, head: OpNode, graph=None) -> List[OpNode]:
        """head + the run of single-consumer token-wise ops after it.

        Stops at the first consumer that is not token-wise (a LayerNorm, a matmul,
        the graph output, ...). Extending through the residual add and stopping at
        the head LayerNorm means the concat that replaces the region output feeds a
        row-splitting op, which consumes it within-slice (legal zero... materialized
        gather). The add's second (skip) input is sliced on demand during cloning.

        Also stops BEFORE any op whose output is a GRAPH OUTPUT: a row-decomposed graph
        output cannot be materialized as a single ofm tensor (its row-group producers
        surface as separate model outputs). Leaving that op out of the region makes it
        read the concat and emit one clean output tensor -- needed for an encoder-only
        (headless) ViT whose output is the residual add, with no head to consume the concat.
        """
        outs = set(graph.output_tensor_names) if graph is not None else set()
        chain = [head]
        cur = head.outputs[0]
        while len(cur.consumers) == 1:
            nxt = cur.consumers[0]
            if nxt.op_type not in _TOKENWISE_OPS:
                break
            if any(o.name in outs for o in nxt.outputs):
                break
            chain.append(nxt)
            cur = nxt.outputs[0]
        return chain

    # -- node constructors -------------------------------------------------- #
    def _new_tensor(self, graph, name, shape, precision, producer) -> TensorVar:
        tv = TensorVar(name=name, shape=tuple(int(x) for x in shape), precision=precision, producer=producer)
        graph.add_tensor(tv)
        return tv

    def _make_row_slice(self, graph, name, source: TensorVar, start: int, extent: int, axis: int) -> TensorVar:
        node = OpNode(name=f'{name}_aie', op_type='slice')
        out_shape = list(source.shape)
        out_shape[axis] = extent
        node.metadata.update({
            'axis': int(axis),
            'slices': [{'start': int(start), 'extent': int(extent)}],
            'layer_class': 'Slice',
            'input_roles': ['lhs'],
        })
        source.consumers.append(node)
        node.inputs.append(source)
        set_input_roles(node, [source], ['lhs'])
        out = self._new_tensor(graph, name, out_shape, source.precision, node)
        node.outputs.append(out)
        graph.add_node(node)
        return out

    def _make_row_concat(self, graph, name, inputs, out_shape, out_precision, axis: int) -> TensorVar:
        # Zero-copy concat (FoldViewOps -> concat_view -> staggered shared-buffer
        # writers), same mechanism as the attention head concat. Legal here because
        # the region ends at the residual add and the concat feeds a LayerNorm, whose
        # finer row-ports each fall inside one coarser row-group slice.
        node = OpNode(name=f'{name}_aie', op_type='concat')
        node.metadata.update({
            'axis': int(axis),
            'concat_axis': int(axis),
            'n_inputs': len(inputs),
            'input_roles': [f'in{i}' for i in range(len(inputs))],
        })
        for t in inputs:
            t.consumers.append(node)
            node.inputs.append(t)
        set_input_roles(node, inputs, [f'in{i}' for i in range(len(inputs))])
        out = self._new_tensor(graph, name, out_shape, out_precision, node)
        node.outputs.append(out)
        graph.add_node(node)
        return out

    def _clone_tokenwise(self, graph, node: OpNode, resolved_inputs: List[TensorVar], suffix: str, m_slice: int) -> TensorVar:
        """Clone a token-wise node with its inputs already mapped to group tensors.

        `resolved_inputs` is 1:1 with `node.inputs` (params are the shared originals,
        activations are the per-group sliced/cloned versions). The output keeps the
        original shape except the token (M) axis becomes m_slice.
        """
        clone = OpNode(name=f'{node.name}{suffix}', op_type=node.op_type)
        clone.metadata.update(dict(node.metadata))
        clone.directives.update({k: dict(v) if isinstance(v, dict) else v for k, v in (node.directives or {}).items()})
        for trait in node.traits.values():
            clone.add_trait(trait)

        role_names = [node.roles.get(inp.name) for inp in node.inputs]

        out_shape = list(node.outputs[0].shape)
        out_shape[len(out_shape) - 2] = int(m_slice)
        out = self._new_tensor(graph, f'{node.outputs[0].name}{suffix}', out_shape, node.outputs[0].precision, clone)

        for inp in resolved_inputs:
            inp.consumers.append(clone)
            clone.inputs.append(inp)
        set_input_roles(clone, resolved_inputs, role_names)
        clone.outputs.append(out)
        graph.add_node(clone)
        return out

    # -- graph surgery ------------------------------------------------------ #
    def _purge(self, graph, dead: Dict[int, OpNode]) -> None:
        dead_ids = set(dead.keys())
        for node in dead.values():
            for t in node.outputs:
                graph.tensors.pop(t.name, None)
            for t in node.inputs:
                t.consumers[:] = [c for c in t.consumers if id(c) != id(node)]
        graph.nodes[:] = [n for n in graph.nodes if id(n) not in dead_ids]

    def _reorder_topologically(self, graph) -> None:
        order: List[OpNode] = []
        visited_ids = set()
        live_ids = {id(n) for n in graph.nodes}

        def ready(node):
            for t in node.inputs:
                prod = t.producer
                if prod is not None and id(prod) not in visited_ids and id(prod) in live_ids:
                    return False
            return True

        pending = list(graph.nodes)
        while pending:
            next_pending = []
            progressed = False
            for node in pending:
                if id(node) not in visited_ids and ready(node):
                    order.append(node)
                    visited_ids.add(id(node))
                    progressed = True
                elif id(node) not in visited_ids:
                    next_pending.append(node)
            if not progressed:
                order.extend(next_pending)
                break
            pending = next_pending
        graph.nodes[:] = order
