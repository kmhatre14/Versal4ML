"""Minimal GlobalPooling1D op implementation for AIE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from ....aie_types import AIEDataType
from ....ir.graph import OpImplInstance, OpNode
from ...base import OpImplConfig, OpImplFootprint, OpImplPlacementContext, OpImplSelectionContext, OpImplVariant
from ...common_types import PortBinding, PortMap


@dataclass(frozen=True)
class GlobalPooling1DParameters:
    """Compile-time parameters for global average pooling."""

    pool_operation: str
    io_shapes: Dict[str, Any]
    precision: Dict[str, Any] = None  # type: ignore[assignment]


class GlobalPooling1DOpImplVariant(OpImplVariant):
    """Stub implementation for GlobalAveragePooling1D on AIE.

    Maps the pooling to a single AIE tile that performs
    a reduction along the sequence dimension.
    """

    def supports(self, context: OpImplSelectionContext) -> bool:
        if not self.supports_generation(context.device_generation):
            return False
        return context.node.op_type == 'globalpooling1d'

    def build_config(self, context: OpImplSelectionContext) -> OpImplConfig:
        node = context.node
        data_inputs = [t for t in node.inputs if not t.is_parameter]
        in_tv = data_inputs[0]
        out_tv = node.outputs[0]

        in_shape = list(int(x) for x in in_tv.shape)
        out_shape = list(int(x) for x in out_tv.shape)

        ports = PortMap(
            inputs={in_tv.name: PortBinding(group='in1', count=1)},
            outputs={out_tv.name: PortBinding(group='out1', count=1)},
        )

        # Build precision map from resolved numeric attributes.
        prec_map = {}
        for key, dtype in context.attributes.numeric.items():
            if dtype is not None:
                prec_map[key] = dtype

        params = GlobalPooling1DParameters(
            pool_operation=node.metadata.get('pool_operation', 'average'),
            io_shapes={
                'inputs': {in_tv.name: {'logical': in_shape, 'padded': in_shape}},
                'outputs': {out_tv.name: {'logical': out_shape, 'padded': out_shape}},
            },
            precision=prec_map,
        )
        return OpImplConfig(
            variant_id=self.variant_id,
            param_template='global_pooling_1d',
            graph_header='global_pooling_1d_graph.h',
            graph_name='global_pooling_1d_graph',
            parameters=params,
            ports=ports,
            io_route=dict(context.attributes.io_route),
        )

    def describe_input_staging(
        self, consumer: OpNode, config: OpImplConfig, tensor_name: str,
        port: int, buf_dims=None, producer: Optional[OpNode] = None,
    ):
        shapes = config.parameters.io_shapes
        in_shapes = shapes['inputs'][tensor_name]
        logical = in_shapes['logical']
        padded = in_shapes['padded']

        # For a rank-N tensor, feature_dimension is last, independent is first.
        rank = len(logical)
        feat_dim = rank - 1
        indep_dim = 0

        return {
            'access': 'read',
            'buffer_dimension': list(padded),
            'tiling_dimension': list(padded),
            'offset': [0] * rank,
            'tile_traversal': [],
            'boundary_dimension': list(logical),
            'io_tiling_dimension': list(logical),
            'io_boundary_dimension': list(logical),
            'slice_dimension': feat_dim,
            'feature_dimension': feat_dim,
            'independent_dimension': indep_dim,
        }

    def describe_output_staging(
        self, node: OpNode, config: OpImplConfig, tensor_name: str,
        port: int, buf_dims=None,
    ):
        shapes = config.parameters.io_shapes
        out_shapes = shapes['outputs'][tensor_name]
        logical = out_shapes['logical']
        padded = out_shapes['padded']

        rank = len(logical)
        feat_dim = rank - 1
        indep_dim = 0

        return {
            'access': 'write',
            'buffer_dimension': list(padded),
            'tiling_dimension': list(padded),
            'offset': [0] * rank,
            'tile_traversal': [],
            'boundary_dimension': list(logical),
            'io_tiling_dimension': list(logical),
            'io_boundary_dimension': list(logical),
            'slice_dimension': feat_dim,
            'feature_dimension': feat_dim,
            'independent_dimension': indep_dim,
        }

    def validate_config(self, context: OpImplSelectionContext, config: OpImplConfig) -> None:
        pass

    def tiling_options(self, generation: str, query):
        return []

    def pack(self, inst: OpImplInstance) -> Dict[str, Any]:
        return {}

    def get_artifacts(self, inst: OpImplInstance):
        return []

    def footprint(self, context: OpImplPlacementContext) -> OpImplFootprint:
        return OpImplFootprint(width=1, height=1)
