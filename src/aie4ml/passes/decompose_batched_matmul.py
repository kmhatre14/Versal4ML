"""Decompose batched (4-D) matmul into parallel rank-2 matmul instances.

The multi-head-attention architecture is kept exactly as written by the user:
a single Q/K/V projection ``Dense``, a ``Reshape`` into heads, a batched
``QMatMul`` (Q·Kᵀ and attn·V) and a batched ``Softmax``. None of that is
rewritten at the model level.

The AIE matmul kernel is a 2-D GEMM, so a genuinely batched RHS matmul is not
directly implementable. This pass realizes the batched matmul the way the
matmul resolver itself recommends -- as *parallel rank-2 matmul ops* -- by
slicing the single projection output into per-head ``(N, Dh)`` matrices,
running one rank-2 matmul per head, and concatenating the results. The
projection stays a single Dense; only the batched matmul/softmax get expanded
into per-head instances (a mathematically exact lowering).

Pattern matched (op_types after lowering)::

    dense_q -> act_q -.
                       (reshape -> transpose) -> qk (batched_matmul, tb=True) -> [act] ->
    dense_k -> act_k -'                                                          softmax -> [act] ->
    dense_v -> act_v --(reshape -> transpose)-------------------------------->  av (batched_matmul) ->
                                                                                [act] -> (transpose -> reshape) -> proj

Rewritten (per head h)::

    q_h = slice(act_q, last-axis, h*Dh, Dh)     # (1, N, Dh)
    k_h = slice(act_k, last-axis, h*Dh, Dh)     # (1, N, Dh)
    score_h = matmul(q_h, transpose(k_h))       # (1, N, N), + 1/sqrt(Dh) output scale
    attn_h  = softmax(score_h)                  # (1, N, N)
    v_h = slice(act_v, last-axis, h*Dh, Dh)     # (1, N, Dh)
    ctx_h   = matmul(attn_h, v_h)               # (1, N, Dh)
    ctx = concat([ctx_0..ctx_{H-1}], last-axis) # (1, N, D) -> proj
"""

from __future__ import annotations

from math import prod
from typing import List, Optional

from ..ir import OpNode, TensorVar, TraitInstance, get_backend_context, set_input_roles
from ..ir.graph import input_tensor_for_role
from .base import AIEPass

_VIEW_OPS = ('transpose', 'reshape')
# Ops walked over when tracing a matmul operand back to its projection Dense.
# The activation is a pure requantization that FuseActivationCasts folds into the
# Dense output, so slicing the Dense output directly is equivalent and lets the
# per-head slices align to the Dense's output ports.
_PROJECTION_PASSTHROUGH_OPS = ('transpose', 'reshape', 'activation')


class DecomposeBatchedMatmul(AIEPass):
    """Expand batched_matmul nodes into per-head rank-2 matmul instances."""

    def __init__(self):
        self.name = 'decompose_batched_matmul'

    def transform(self, model_or_ctx) -> bool:
        ctx = get_backend_context(model_or_ctx)
        graph = ctx.ir.logical
        changed = False

        # Anchor on the score matmul (transpose_b=True) of each attention block.
        anchors = [
            n for n in list(graph.nodes)
            if n.op_type == 'batched_matmul' and bool(n.metadata.get('transpose_b'))
        ]
        live_ids = {id(n) for n in graph.nodes}
        for qk in anchors:
            if id(qk) not in live_ids:
                continue
            self._decompose_attention_block(graph, qk)
            live_ids = {id(n) for n in graph.nodes}
            changed = True

        # Any remaining batched_matmul (not part of a matched block) is unsupported.
        leftover = [n for n in graph.nodes if n.op_type == 'batched_matmul']
        if leftover:
            names = ', '.join(n.name for n in leftover)
            raise NotImplementedError(
                f'batched_matmul node(s) not part of a recognized attention block: {names}. '
                'Only the scaled-dot-product attention pattern is currently supported.'
            )

        if changed:
            self._reorder_topologically(graph)
        return changed

    # -- helpers ----------------------------------------------------------- #
    def _trace_projection(self, tensor: TensorVar, dead: dict) -> TensorVar:
        """Walk back over transpose/reshape/activation producers to the Dense output."""
        cur = tensor
        while (
            cur.producer is not None
            and cur.producer.op_type in _PROJECTION_PASSTHROUGH_OPS
            and len(cur.producer.inputs) == 1
        ):
            dead[id(cur.producer)] = cur.producer
            cur = cur.producer.inputs[0]
        return cur

    def _forward_skip_acts(self, tensor: TensorVar, dead: dict):
        """Follow the single consumer chain, collecting activation nodes as dead.

        Returns (tensor_after_acts, last_activation_precision).
        """
        cur = tensor
        last_prec = cur.precision
        while len(cur.consumers) == 1 and cur.consumers[0].op_type == 'activation':
            act = cur.consumers[0]
            dead[id(act)] = act
            cur = act.outputs[0]
            last_prec = cur.precision
        return cur, last_prec

    def _decompose_attention_block(self, graph, qk: OpNode) -> None:
        dead: dict = {}
        dead[id(qk)] = qk

        lhs = input_tensor_for_role(qk, 'lhs')
        rhs = input_tensor_for_role(qk, 'rhs')
        scale = float(qk.metadata.get('scale', 1.0) or 1.0)

        # Head geometry from the batched operand shape (..., H, N, Dh).
        op_shape = tuple(int(x) for x in lhs.shape)
        if len(op_shape) < 3:
            raise NotImplementedError(f'{qk.name}: expected a batched (>=3-D) matmul operand, got {op_shape}.')
        n_tokens = op_shape[-2]
        head_dim = op_shape[-1]
        n_heads = int(prod(op_shape[:-2]))
        if n_heads < 1:
            raise NotImplementedError(f'{qk.name}: could not infer head count from {op_shape}.')

        act_q = self._trace_projection(lhs, dead)
        act_k = self._trace_projection(rhs, dead)
        embed_dim = int(act_q.shape[-1])
        if embed_dim != n_heads * head_dim:
            raise NotImplementedError(
                f'{qk.name}: projection dim {embed_dim} != heads*head_dim ({n_heads}*{head_dim}).'
            )

        # qk -> [acts] -> softmax -> [acts] -> av
        score_after, score_prec = self._forward_skip_acts(qk.outputs[0], dead)
        sm = score_after.consumers[0] if len(score_after.consumers) == 1 else None
        if sm is None or sm.op_type != 'softmax':
            raise NotImplementedError(f'{qk.name}: expected a softmax after the score matmul.')
        dead[id(sm)] = sm
        softmax_axis = int(sm.metadata.get('softmax_axis', -1))
        softmax_directives = dict(sm.directives or {})   # carry HCCS knobs to each head
        # User-facing layer behind the batched softmax ('enc0_attn_softmax'). Each per-head
        # softmax inherits it so consumers that key on the source model can find the layer a
        # head came from (the PL offload's hls4ml slicer looks the layer up by this name).
        softmax_source = str(sm.metadata.get('source_layer') or sm.name)
        attn_after, attn_prec = self._forward_skip_acts(sm.outputs[0], dead)

        av = attn_after.consumers[0] if len(attn_after.consumers) == 1 else None
        if av is None or av.op_type != 'batched_matmul':
            raise NotImplementedError(f'{qk.name}: expected the attn·V batched matmul after softmax.')
        dead[id(av)] = av
        av_directives = dict(av.directives or {})   # carry cas_length/etc to each head
        qk_directives = dict(qk.directives or {})   # carry the Q.K^T layer's parallelism to each head's score
        v_operand = input_tensor_for_role(av, 'rhs')
        act_v = self._trace_projection(v_operand, dead)

        # av -> [acts] -> (transpose -> reshape) -> proj
        ctx_after, ctx_prec = self._forward_skip_acts(av.outputs[0], dead)
        # Walk forward over the merge transpose/reshape view chain to proj input.
        cur = ctx_after
        while len(cur.consumers) == 1 and cur.consumers[0].op_type in _VIEW_OPS:
            view = cur.consumers[0]
            dead[id(view)] = view
            cur = view.outputs[0]
        merge_out = cur
        proj_consumers = list(merge_out.consumers)
        if not proj_consumers:
            raise NotImplementedError(f'{qk.name}: attn·V output has no downstream projection consumer.')

        # -- build per-head chains ---------------------------------------- #
        base = qk.name
        ctx_heads: List[TensorVar] = []
        for h in range(n_heads):
            start = h * head_dim
            q_h = self._make_slice(graph, f'{base}_h{h}_q', act_q, start, head_dim)
            k_h = self._make_slice(graph, f'{base}_h{h}_k', act_k, start, head_dim)
            kt_h = self._make_transpose_last2(graph, f'{base}_h{h}_kt', k_h)
            score_h = self._make_matmul(
                graph, f'{base}_h{h}_score', q_h, kt_h,
                out_shape=self._replace_last2(q_h.shape, n_tokens, n_tokens),
                out_precision=score_prec,
                scale=scale,
                directives=qk_directives,
            )
            attn_h = self._make_softmax(
                graph, f'{base}_h{h}_softmax', score_h, softmax_axis, attn_prec,
                directives=softmax_directives, source_layer=softmax_source,
            )
            v_h = self._make_slice(graph, f'{base}_h{h}_v', act_v, start, head_dim)
            ctx_h = self._make_matmul(
                graph, f'{base}_h{h}_ctx', attn_h, v_h,
                out_shape=self._replace_last2(attn_h.shape, n_tokens, head_dim),
                out_precision=ctx_prec,
                scale=1.0,
                # Carry the batched attn·V layer's own knobs (e.g. cas_length) to each head,
                # mirroring softmax_directives. Without this the resolver picks the K split
                # itself, and it does not check that the ALIGNED slices tile the key axis:
                # at 224 keys a 4-way split gives 56 -> padded 64, and 4*64 = 256 addresses
                # past the end of the 224-long buffer (aiecompiler 77-23426). Pinning
                # cas_length=7 gives 224/7 = 32, already aligned, so the ports tile exactly.
                directives=av_directives,
            )
            ctx_heads.append(ctx_h)

        concat_shape = self._replace_last2(ctx_heads[0].shape, n_tokens, embed_dim)
        concat_out = self._make_concat(graph, f'{base}_ctx', ctx_heads, concat_shape, ctx_prec)

        # Rewire the downstream projection(s) to read the concatenated context.
        for proj in proj_consumers:
            for i, inp in enumerate(proj.inputs):
                if inp is merge_out:
                    proj.inputs[i] = concat_out
            if merge_out.name in proj.roles:
                proj.roles[concat_out.name] = proj.roles.pop(merge_out.name)
            concat_out.consumers.append(proj)
            # The output projection reads one head-slice per input port, so its
            # K (input) partition must be split into H so each concat head-slice
            # aligns to exactly one consumer port.
            if proj.op_type == 'dense':
                self._force_parallelism(proj, 'cas_length', n_heads)

        # Each Q/K/V projection must emit one head per output port so a per-head
        # slice aligns to exactly one producer port (no packed sub-port slicing).
        for proj_tensor in (act_q, act_k, act_v):
            producer = proj_tensor.producer
            if producer is not None and producer.op_type == 'dense':
                self._force_parallelism(producer, 'cas_num', n_heads)

        self._purge(graph, dead)

    # -- node constructors -------------------------------------------------- #
    def _new_tensor(self, graph, name, shape, precision, producer) -> TensorVar:
        tv = TensorVar(name=name, shape=tuple(int(x) for x in shape), precision=precision, producer=producer)
        graph.add_tensor(tv)
        return tv

    def _make_slice(self, graph, name, source: TensorVar, start: int, extent: int, axis: int | None = None) -> TensorVar:
        node = OpNode(name=f'{name}_aie', op_type='slice')
        if axis is None:
            axis = len(source.shape) - 1  # last (feature) axis
        axis = int(axis) % len(source.shape)
        out_shape = list(source.shape)
        out_shape[axis] = extent
        node.metadata.update({
            'axis': axis,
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

    def _make_transpose_last2(self, graph, name, source: TensorVar) -> TensorVar:
        rank = len(source.shape)
        perm = list(range(rank))
        perm[-2], perm[-1] = perm[-1], perm[-2]
        out_shape = [source.shape[p] for p in perm]
        node = OpNode(name=f'{name}_aie', op_type='transpose')
        node.metadata.update({
            'perm': perm,
            'data_format': 'channels_last',
            'layer_class': 'Transpose',
            'input_roles': ['lhs'],
        })
        source.consumers.append(node)
        node.inputs.append(source)
        set_input_roles(node, [source], ['lhs'])
        out = self._new_tensor(graph, name, out_shape, source.precision, node)
        node.outputs.append(out)
        graph.add_node(node)
        return out

    def _make_matmul(self, graph, name, lhs, rhs, out_shape, out_precision, scale, directives=None) -> TensorVar:
        node = OpNode(name=f'{name}_aie', op_type='matmul')
        node.metadata.update({
            'layer_class': 'MatMul',
            'use_bias': False,
            'input_roles': ['lhs', 'rhs'],
            # Contraction (K) and output-feature (N) extents, as the Dense/Dot frontend path sets them.
            'n_in': int(lhs.shape[-1]),
            'n_out': int(out_shape[-1]),
        })
        if directives:
            node.directives.update({k: dict(v) if isinstance(v, dict) else v for k, v in directives.items()})
        for t in (lhs, rhs):
            t.consumers.append(node)
            node.inputs.append(t)
        set_input_roles(node, [lhs, rhs], ['lhs', 'rhs'])
        out = self._new_tensor(graph, name, out_shape, out_precision, node)
        node.outputs.append(out)
        if scale is not None and float(scale) != 1.0:
            node.add_trait(TraitInstance('output_scale', {'scale': float(scale)}))
        graph.add_node(node)
        return out

    def _make_softmax(self, graph, name, source, axis, out_precision, directives=None,
                      source_layer=None) -> TensorVar:
        node = OpNode(name=f'{name}_aie', op_type='softmax')
        node.metadata.update({
            'softmax_axis': int(axis),
            'layer_class': 'Softmax',
            'input_roles': ['lhs'],
        })
        if source_layer:
            node.metadata['source_layer'] = source_layer
        if directives:
            node.directives.update(directives)
        source.consumers.append(node)
        node.inputs.append(source)
        set_input_roles(node, [source], ['lhs'])
        out = self._new_tensor(graph, name, source.shape, out_precision, node)
        node.outputs.append(out)
        graph.add_node(node)
        return out

    def _make_concat(self, graph, name, inputs, out_shape, out_precision, axis: int | None = None) -> TensorVar:
        # op_type 'concat' is folded by FoldViewOps into a concat_view trait and
        # realized as staggered shared-buffer writers by the transport collector.
        # Intentionally NOT tagged layer_class='Concatenate' so the legacy
        # MaterializeConcatBuffers (concat_resolved) path skips it.
        node = OpNode(name=f'{name}_aie', op_type='concat')
        if axis is None:
            axis = len(out_shape) - 1
        axis = int(axis) % len(out_shape)
        node.metadata.update({
            'axis': axis,
            'concat_axis': axis,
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

    @staticmethod
    def _force_parallelism(node: OpNode, key: str, value: int) -> None:
        """Force a cascade partition on a projection dense for head alignment.

        Only sets the key when the user has not already pinned it, so explicit
        tuning wins; a mismatched user value will surface later as a slice/concat
        port-alignment error rather than being silently overridden.
        """
        parallel = node.directives.setdefault('parallelism', {})
        parallel.setdefault(key, int(value))

    # -- misc --------------------------------------------------------------- #
    @staticmethod
    def _replace_last2(shape, outer, inner):
        s = list(shape)
        s[-2] = outer
        s[-1] = inner
        return tuple(int(x) for x in s)

    def _purge(self, graph, dead: dict) -> None:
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

        pending = list(graph.nodes)  # positional list; never uses OpNode.__eq__
        # Simple Kahn-style loop; the graph is a DAG so this terminates.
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
                order.extend(next_pending)  # fallback: avoid infinite loop
                break
            pending = next_pending
        graph.nodes[:] = order
