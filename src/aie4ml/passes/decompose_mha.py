# Copyright 2025 aie4ml
# SPDX-License-Identifier: Apache-2.0

"""Decompose MultiHeadAttention IR nodes into Dense and MatMul primitives."""

from __future__ import annotations

import numpy as np

from ..aie_types import QuantIntent, RoundingMode, SaturationMode
from ..frontends.common import attach_quant_role_bindings
from ..ir import OpNode, TensorVar, get_backend_context
from .base import AIEPass


class DecomposeMHA(AIEPass):
    """Replace MultiHeadAttention nodes with a subgraph of Dense and MatMul ops.

    After this pass, no 'multiheadattention' nodes remain in the IR.  The
    decomposition produces:

        input -> Dense(Q) -+
        input -> Dense(K) -+-> MatMul(Q, K^T) -> MatMul(scores, V) -> Dense(O) -> output
        input -> Dense(V) -+

    NOTE: softmax and head-splitting are not yet represented; the attention
    score matrix is used directly (linear attention approximation).  This is a
    structural placeholder for the full MHA pipeline.
    """

    def __init__(self):
        self.name = 'decompose_mha'

    def transform(self, model_or_ctx) -> bool:
        ctx = get_backend_context(model_or_ctx)
        graph = ctx.ir.logical
        dialect = ctx.device.dialect
        batch_size = int(ctx.aie_config.get('BatchSize', 1))
        changed = False

        for node in list(graph.nodes):
            if node.op_type != 'multiheadattention':
                continue

            meta = node.metadata
            d_model = meta['d_model']
            seq_len = meta['seq_len']
            source_layer = meta['source_layer']

            # The MHA node has one activation input and one output.
            assert len(node.inputs) == 1, f'{node.name}: expected 1 input, got {len(node.inputs)}'
            assert len(node.outputs) == 1, f'{node.name}: expected 1 output, got {len(node.outputs)}'
            input_tv = node.inputs[0]
            output_tv = node.outputs[0]

            # Infer precision from the input/output tensors.
            act_prec = input_tv.precision
            out_prec = output_tv.precision
            # Fall back to a default 8-bit quant intent when precision is unset.
            if act_prec is None:
                act_prec = QuantIntent(width=8, frac=3, signed=True)
            if out_prec is None:
                out_prec = act_prec

            weight_prec = QuantIntent(width=8, frac=0, signed=True,
                                      rounding=RoundingMode.TRN, saturation=SaturationMode.WRAP)
            bias_prec = QuantIntent(width=8, frac=3, signed=True,
                                    rounding=RoundingMode.TRN, saturation=SaturationMode.WRAP)

            prefix = source_layer  # e.g. 'qmha'

            # --- helper: create a Dense sub-node with weight + bias tensors ---
            def _make_dense(name_tag, w_data, b_data, in_tv, out_shape):
                w_data = np.asarray(w_data)
                n_in, n_out = w_data.shape

                out_name = f'{prefix}_{name_tag}_out'
                otv = TensorVar(name=out_name, shape=tuple(out_shape), precision=act_prec)
                graph.add_tensor(otv)

                wtv = TensorVar(
                    name=f'{prefix}_{name_tag}_weight',
                    shape=w_data.shape,
                    precision=weight_prec,
                    data=w_data,
                )
                graph.add_tensor(wtv)

                btv = None
                if b_data is not None:
                    b_data = np.asarray(b_data)
                    btv = TensorVar(
                        name=f'{prefix}_{name_tag}_bias',
                        shape=b_data.shape,
                        precision=bias_prec,
                        data=b_data,
                    )
                    graph.add_tensor(btv)

                dense_meta = {
                    'layer_class': 'Dense',
                    'source_layer': f'{prefix}_{name_tag}',
                    'n_in': int(n_in),
                    'n_out': int(n_out),
                    'use_bias': btv is not None,
                    'input_roles': ['lhs', 'rhs'] + (['bias'] if btv is not None else []),
                }
                attach_quant_role_bindings(dense_meta)

                dn = OpNode(
                    name=f'{prefix}_{name_tag}_aie',
                    op_type='dense',
                    dialect=dialect,
                )
                dn.metadata.update(dense_meta)

                # wire inputs
                dn.inputs.append(in_tv)
                in_tv.consumers.append(dn)
                dn.inputs.append(wtv)
                if btv is not None:
                    dn.inputs.append(btv)

                # wire output
                otv.producer = dn
                dn.outputs.append(otv)

                graph.add_node(dn)
                return dn, otv

            # --- helper: create a MatMul sub-node ---
            def _make_matmul(name_tag, lhs_tv, rhs_tv, out_shape):
                out_name = f'{prefix}_{name_tag}_out'
                otv = TensorVar(name=out_name, shape=tuple(out_shape), precision=act_prec)
                graph.add_tensor(otv)

                mm_meta = {
                    'layer_class': 'MatMul',
                    'source_layer': f'{prefix}_{name_tag}',
                    'n_in': int(lhs_tv.shape[-1]),
                    'n_out': int(rhs_tv.shape[-1]),
                    'use_bias': False,
                    'input_roles': ['lhs', 'rhs'],
                }
                attach_quant_role_bindings(mm_meta)

                mn = OpNode(
                    name=f'{prefix}_{name_tag}_aie',
                    op_type='matmul',
                    dialect=dialect,
                )
                mn.metadata.update(mm_meta)

                mn.inputs.append(lhs_tv)
                lhs_tv.consumers.append(mn)
                mn.inputs.append(rhs_tv)
                rhs_tv.consumers.append(mn)

                otv.producer = mn
                mn.outputs.append(otv)

                graph.add_node(mn)
                return mn, otv

            # ------ Decompose the MHA node ------

            # Activation tensor shape coming in: (batch, seq_len, d_model)
            proj_shape = [batch_size, seq_len, d_model]

            # 1) Q, K, V projections (Dense)
            _, q_tv = _make_dense('q_proj', meta['q_weight_data'], meta.get('q_bias_data'), input_tv, proj_shape)
            _, k_tv = _make_dense('k_proj', meta['k_weight_data'], meta.get('k_bias_data'), input_tv, proj_shape)
            _, v_tv = _make_dense('v_proj', meta['v_weight_data'], meta.get('v_bias_data'), input_tv, proj_shape)

            # 2) Score computation: Q @ K^T → (batch, seq_len, seq_len)
            #    We treat K as the RHS; the matmul resolver handles transpose via io_view.
            scores_shape = [batch_size, seq_len, seq_len]
            _, scores_tv = _make_matmul('qk', q_tv, k_tv, scores_shape)

            # 3) Context: scores @ V → (batch, seq_len, d_model)
            #    NOTE: softmax is omitted (linear attention placeholder).
            context_shape = [batch_size, seq_len, d_model]
            _, context_tv = _make_matmul('sv', scores_tv, v_tv, context_shape)

            # 4) Output projection (Dense)
            #    The output tensor is the *original* MHA output tensor so downstream
            #    consumers remain correctly wired.
            w_out = np.asarray(meta['out_weight_data'])
            n_in, n_out = w_out.shape
            wtv_out = TensorVar(
                name=f'{prefix}_out_proj_weight', shape=w_out.shape,
                precision=weight_prec, data=w_out,
            )
            graph.add_tensor(wtv_out)

            b_out = meta.get('out_bias_data')
            btv_out = None
            if b_out is not None:
                b_out = np.asarray(b_out)
                btv_out = TensorVar(
                    name=f'{prefix}_out_proj_bias', shape=b_out.shape,
                    precision=bias_prec, data=b_out,
                )
                graph.add_tensor(btv_out)

            out_dense_meta = {
                'layer_class': 'Dense',
                'source_layer': f'{prefix}_out_proj',
                'n_in': int(n_in),
                'n_out': int(n_out),
                'use_bias': btv_out is not None,
                'input_roles': ['lhs', 'rhs'] + (['bias'] if btv_out is not None else []),
            }
            attach_quant_role_bindings(out_dense_meta)

            out_dense = OpNode(
                name=f'{prefix}_out_proj_aie',
                op_type='dense',
                dialect=dialect,
            )
            out_dense.metadata.update(out_dense_meta)

            out_dense.inputs.append(context_tv)
            context_tv.consumers.append(out_dense)
            out_dense.inputs.append(wtv_out)
            if btv_out is not None:
                out_dense.inputs.append(btv_out)

            # Rewire the original output tensor to be produced by the output Dense.
            output_tv.producer = out_dense
            out_dense.outputs.append(output_tv)

            # --- Remove the original MHA node from the graph ---
            # Disconnect old node without using remove_node (which tries to
            # bypass/contract and would fail for multi-input/output topologies).
            if node in input_tv.consumers:
                input_tv.consumers.remove(node)
            node.inputs.clear()
            node.outputs.clear()
            if node in graph.nodes:
                graph.nodes.remove(node)

            changed = True

        return changed
