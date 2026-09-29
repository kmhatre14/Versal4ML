"""Intermediate representation for the aie4ml backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..aie_types import PrecisionIntent

if TYPE_CHECKING:  # pragma: no cover - runtime circular import guard
    from ..op_impls import OpImplVariant


@dataclass
class TensorVar:
    """Logical tensor value with producer/consumer connectivity.

    Parameter tensors (weights, biases) have data set and producer=None.
    Activation tensors have data=None and a producer node.
    """

    name: str
    shape: Tuple[int, ...]
    precision: Optional[PrecisionIntent] = None
    data: Optional[np.ndarray] = None
    producer: Optional['OpNode'] = None
    consumers: List['OpNode'] = field(default_factory=list)

    @property
    def is_parameter(self) -> bool:
        return self.data is not None


def _deep_copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _deep_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_deep_copy(v) for v in value]
    return value


@dataclass
class TraitInstance:
    """Instance data for a trait that augments an IR node."""

    name: str
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OpNode:
    """
    Logical IR node capturing semantic computation only.
    """

    name: str
    op_type: str
    dialect: str

    inputs: List[TensorVar] = field(default_factory=list)
    outputs: List[TensorVar] = field(default_factory=list)

    artifacts: Dict[str, Any] = field(default_factory=dict)
    traits: Dict[str, TraitInstance] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    directives: Dict[str, Any] = field(default_factory=dict)
    roles: Dict[str, str] = field(default_factory=dict)
    is_placeholder: bool = False

    def add_trait(self, trait: TraitInstance) -> None:
        self.traits[trait.name] = trait

    def trait_data(self, name: str) -> Dict[str, Any]:
        return self.traits.get(name, TraitInstance(name)).data


def set_input_roles(node: OpNode, tensors: Sequence[TensorVar], role_names: Sequence[str]) -> None:
    if len(tensors) != len(role_names):
        raise ValueError(f'{node.name}: set_input_roles got {len(tensors)} tensors but {len(role_names)} role names.')
    node.roles = {tensor.name: str(role) for tensor, role in zip(tensors, role_names)}


def input_role_map(node: OpNode) -> Dict[str, str]:
    return dict(node.roles)


def input_role(node: OpNode, tensor_name: str) -> Optional[str]:
    return node.roles.get(tensor_name)


def input_tensor_for_role(node: OpNode, role: str) -> TensorVar:
    for tensor in node.inputs:
        if node.roles.get(tensor.name) == role:
            return tensor
    raise ValueError(f'{node.name}: missing {role} tensor.')


@dataclass(frozen=True)
class PLCut:
    """One layer excised from the AIE graph to run on the PL (see the ExcisePLNodes pass).

    Cutting a node splits the AIE graph in two and turns its boundary tensors into PLIO
    endpoints, so the data path becomes  AIE -> PLIO_ofm -> PL kernel -> PLIO_ifm -> AIE.
    """

    node_name: str  # IR node, e.g. 'softmax_0_aie'
    source_layer: str  # frontend layer, e.g. 'softmax_0' -- names the PL kernel and its CU
    cut_out_tensors: Tuple[str, ...]  # the node's INPUT(s) -> graph output(s) (AIE -> PL)
    cut_in_tensor: str  # the node's OUTPUT -> now a graph input  (PL -> AIE)
    width: int  # element width in bits; both sides must match (v1 is a bit-reinterpretation)
    reduces_features: bool = False  # op reduces over the feature axis (softmax/layer_norm), so the PL
    # kernel needs COMPLETE feature rows per stream. When True, the transport delivers the cut
    # batch-split (row-complete) instead of the default feature-split (see materialize row-join).
    # A SUBGRAPH cut (several back-to-back PL layers fused into one kernel): the member layers in
    # order, each with its output precision (the tensors between members leave the IR). Empty for a
    # single-layer cut.
    members: Tuple[Tuple[str, Any], ...] = ()


@dataclass
class LogicalIR:
    """
    Tensor-centric logical IR graph.

    - tensors: all TensorVars in the graph
    - nodes:   ordered list of logical nodes
    """

    tensors: Dict[str, TensorVar] = field(default_factory=dict)
    nodes: List[OpNode] = field(default_factory=list)
    input_tensor_names: List[str] = field(default_factory=list)
    output_tensor_names: List[str] = field(default_factory=list)
    # Layers excised to run on the PL.
    pl_cuts: List[PLCut] = field(default_factory=list)

    def add_tensor(self, tensor: TensorVar) -> None:
        if tensor.name in self.tensors:
            raise ValueError(f"Tensor '{tensor.name}' already exists.")
        self.tensors[tensor.name] = tensor

    def add_node(self, node: OpNode) -> None:
        self.nodes.append(node)

    def mark_graph_input(self, tensor_name: str) -> None:
        if tensor_name not in self.tensors:
            raise ValueError(f"Graph input tensor '{tensor_name}' does not exist.")
        if tensor_name not in self.input_tensor_names:
            self.input_tensor_names.append(tensor_name)

    def mark_graph_output(self, tensor_name: str) -> None:
        if tensor_name not in self.tensors:
            raise ValueError(f"Graph output tensor '{tensor_name}' does not exist.")
        if tensor_name not in self.output_tensor_names:
            self.output_tensor_names.append(tensor_name)

    def remove_node(self, node: OpNode, mode: str = 'bypass') -> None:
        # 'cut' is dispatched before the argument check: it has its own precondition (exactly one
        # ACTIVATION input, parameters allowed) and validates it itself
        if mode == 'cut':
            self._cut_node(node)
        elif len(node.inputs) == 1 and len(node.outputs) == 1:
            if mode == 'bypass':
                self._bypass_node(node)
            elif mode == 'contract':
                in_tv = node.inputs[0]
                if len(in_tv.consumers) == 1:
                    self._contract_node(node)
                else:
                    raise ValueError(
                        f'Cannot contract node {node.name}: input tensor '
                        f'{in_tv.name} has {len(in_tv.consumers)} consumers.'
                    )
            else:
                raise ValueError(f'Unknown mode: {mode}')
        else:
            self._detach_node(node)

        if node in self.nodes:
            self.nodes.remove(node)
        node.inputs.clear()
        node.outputs.clear()

    def _bypass_node(self, node: OpNode):
        in_tv, out_tv = node.inputs[0], node.outputs[0]

        for consumer in list(out_tv.consumers):
            for i, inp in enumerate(consumer.inputs):
                if inp is out_tv:
                    consumer.inputs[i] = in_tv
            if consumer not in in_tv.consumers:
                in_tv.consumers.append(consumer)
            if out_tv.name in consumer.roles:
                consumer.roles[in_tv.name] = consumer.roles.pop(out_tv.name)

        if node in in_tv.consumers:
            in_tv.consumers.remove(node)

        out_tv.producer = None
        out_tv.consumers.clear()
        self.tensors.pop(out_tv.name, None)

    def _contract_node(self, node: OpNode):
        in_tv, out_tv = node.inputs[0], node.outputs[0]
        producer = in_tv.producer

        if producer:
            for i, outp in enumerate(producer.outputs):
                if outp is in_tv:
                    producer.outputs[i] = out_tv
            out_tv.producer = producer
        else:
            out_tv.producer = None

        if node in in_tv.consumers:
            in_tv.consumers.remove(node)

        in_tv.producer = None
        if not in_tv.consumers:
            self.tensors.pop(in_tv.name, None)

    def _cut_node(self, node: OpNode):
        """Excise a node so its boundary tensors become graph IO endpoints (PL offload).

        Unlike the other removal modes, a cut KEEPS BOTH tensors alive, because each becomes a
        distinct PLIO endpoint:
          - the input tensor  keeps its producer, loses this consumer -> becomes a graph OUTPUT
            (AIE -> PL, over PLIO_ofm)
          - the output tensor keeps its consumers, loses its producer -> becomes a graph INPUT
            (PL -> AIE, over PLIO_ifm)
        """
        # Parameters (weights/bias) ARE inputs in this IR -- see lower.py, which appends them to
        # node.inputs alongside the activation. They do NOT cross the cut: the PL kernel gets its
        # weights another way (baked into the hls4ml firmware. DROP them from the AIE graph 
        # Their values remain reachable for host export via ctx.source_model.
        params = [t for t in node.inputs if t.is_parameter]
        for p in params:
            if node in p.consumers:
                p.consumers.remove(node)
                # parameters have no producer, so dropping the last consumer orphans the tensor
                if not p.consumers:
                    self.tensors.pop(p.name, None)

        activations = [t for t in node.inputs if not t.is_parameter]
        if not activations or len(node.outputs) != 1:
            raise ValueError(
                f'Cannot cut node {node.name}: requires >=1 activation input(s) and exactly one '
                f'output, got {len(activations)} and {len(node.outputs)}.'
            )

        # Each activation input keeps its producer, loses this node as a consumer -> a graph OUTPUT.
        out_tv = node.outputs[0]
        for in_tv in activations:
            if node in in_tv.consumers:
                in_tv.consumers.remove(node)
        out_tv.producer = None  # the single output keeps its consumers -> a graph INPUT

    def _detach_node(self, node: OpNode):
        """Fallback: Just cut the node out without merging tensors."""
        for t in node.inputs:
            if node in t.consumers:
                t.consumers.remove(node)

        for t in node.outputs:
            if t.producer is node and t.consumers:
                raise ValueError(f'Cannot detach node {node.name}: output tensor {t.name} still has consumers.')
            if t.producer is node:
                t.producer = None
            if not t.consumers and t.producer is None:
                self.tensors.pop(t.name, None)

    def graph_inputs(self) -> List[TensorVar]:
        if not self.input_tensor_names:
            raise ValueError('LogicalIR.graph_inputs requires explicit input_tensor_names.')
        return [self.tensors[name] for name in self.input_tensor_names]

    def graph_outputs(self) -> List[TensorVar]:
        if not self.output_tensor_names:
            raise ValueError('LogicalIR.graph_outputs requires explicit output_tensor_names.')
        return [self.tensors[name] for name in self.output_tensor_names]

    def cut_out_tensor_names(self) -> Set[str]:
        """Graph-output tensors that feed a PL kernel (AIE -> PL), not real model outputs."""
        return {t for cut in self.pl_cuts for t in cut.cut_out_tensors}

    def cut_in_tensor_names(self) -> Set[str]:
        """Graph-input tensors driven by a PL kernel (PL -> AIE), not real model inputs."""
        return {cut.cut_in_tensor for cut in self.pl_cuts}

    def verify(self) -> None:
        """Assert structural invariants."""
        self._verify_unique_node_names()
        self._verify_topological_order()
        self._verify_tensor_producers()

    def _verify_unique_node_names(self) -> None:
        seen: set = set()
        for node in self.nodes:
            if node.name in seen:
                raise RuntimeError(f'LogicalIR has duplicate node name {node.name!r}.')
            seen.add(node.name)

    def _verify_topological_order(self) -> None:
        seen: set = set()
        for node in self.nodes:
            for tensor in node.inputs:
                if tensor.producer is not None and tensor.producer.name not in seen:
                    raise RuntimeError(
                        f'LogicalIR is not in topological order: {node.name!r} consumes {tensor.name!r} '
                        f'whose producer {tensor.producer.name!r} has not yet been visited.'
                    )
            seen.add(node.name)

    def _verify_tensor_producers(self) -> None:
        graph_input_names = set(self.input_tensor_names)
        for node in self.nodes:
            for tensor in node.inputs:
                if tensor.is_parameter:
                    continue
                if tensor.producer is None and tensor.name not in graph_input_names:
                    raise RuntimeError(
                        f'{node.name}: activation input {tensor.name!r} has no producer '
                        'and is not a declared graph input.'
                    )

    def __iter__(self):
        return iter(self.nodes)

    def __len__(self) -> int:
        return len(self.nodes)


STAGING_CONTRACTS: frozenset = frozenset({'outer', 'inner'})
"""Compiler-wide vocabulary of valid 2D execution partition-axis contracts."""

ROUTE_MODES: frozenset = frozenset({'direct', 'memtile', 'plio', 'auto'})
"""Compiler-wide vocabulary of valid IO route modes."""


@dataclass(frozen=True)
class TensorContract:
    """Resolved execution contract for a single tensor edge.

    Used by downstream resolvers to inherit compatible partitioning and staging.
    """

    contract: str  # 'outer' | 'inner'
    port_staging: Tuple[Dict[str, Any], ...]


@dataclass
class ExecutionEntry:
    """Materialized execution selection for a logical node."""

    node: OpNode
    variant: 'OpImplVariant'
    ports: Any
    io_route: Dict[str, Any]
    io_views: Dict[str, Any]
    config: Any
    graph_header: str
    graph_name: str
    param_template: str
    artifacts: Dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.node.name

    @property
    def op_type(self) -> str:
        return self.node.op_type


OpImplInstance = ExecutionEntry


@dataclass
class ExecutionIR:
    """Container for selected implementation instances derived from logical nodes."""

    instances: Dict[str, ExecutionEntry] = field(default_factory=dict)
    tensor_contracts: Dict[str, TensorContract] = field(default_factory=dict)

    def register(
        self,
        node: OpNode,
        variant: 'OpImplVariant',
        ports: Any,
        io_route: Dict[str, Any],
        io_views: Dict[str, Any],
        config: Any,
        graph_header: str,
        graph_name: str,
        param_template: str,
    ) -> ExecutionEntry:
        inst = ExecutionEntry(
            node=node,
            variant=variant,
            ports=ports,
            io_route=io_route,
            io_views=io_views,
            config=config,
            graph_header=graph_header,
            graph_name=graph_name,
            param_template=param_template,
        )
        self.instances[node.name] = inst
        return inst

    def get(self, name: str) -> Optional[ExecutionEntry]:
        return self.instances.get(name)

    def clear(self) -> None:
        self.instances.clear()
        self.tensor_contracts.clear()

    def prune(self, active_names: Iterable[str]) -> bool:
        keep = set(active_names)
        removed = False
        for name in list(self.instances.keys()):
            if name not in keep:
                del self.instances[name]
                removed = True
        return removed

    def __iter__(self):
        return iter(self.instances.values())


@dataclass
class PhysicalIR:
    """Physical layer of the IR capturing placement and routing."""

    placements: Dict[str, Dict[str, int]] = field(default_factory=dict)
    plan: Dict[str, Any] = field(default_factory=dict)

    def reset(self) -> None:
        self.placements.clear()
        self.plan.clear()

    def to_dict(self) -> Dict[str, Any]:
        return {
            'placements': _deep_copy(self.placements),
            'plan': _deep_copy(self.plan),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, require_plan_buffers: bool = False) -> 'PhysicalIR':
        if not isinstance(data, dict):
            raise RuntimeError('Missing or invalid physical IR section.')

        placements = data.get('placements')
        plan = data.get('plan')
        if not isinstance(placements, dict):
            raise RuntimeError('Physical IR is missing placements.')
        if not isinstance(plan, dict):
            raise RuntimeError('Physical IR is missing plan.')
        if require_plan_buffers and not isinstance(plan.get('buffers'), list):
            raise RuntimeError('Physical IR plan is missing buffers required for IO layout reconstruction.')

        return cls(
            placements=_deep_copy(placements),
            plan=_deep_copy(plan),
        )


@dataclass
class AIEPipelineIR:
    """Three-level IR bundle shared across backend passes."""

    logical: LogicalIR = field(default_factory=LogicalIR)
    execution: ExecutionIR = field(default_factory=ExecutionIR)
    physical: PhysicalIR = field(default_factory=PhysicalIR)

    def reset(self) -> None:
        self.logical = LogicalIR()
        self.execution = ExecutionIR()
        self.physical = PhysicalIR()
