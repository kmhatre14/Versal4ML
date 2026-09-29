"""Optimizer passes specific to the AIE backend."""

from .base import AIEPass, run_aie_passes
from .choose_parallelism import ChooseParallelism
from .compact_buffer_rank import CompactBufferRank
from .concat_materialize import MaterializeConcatBuffers
from .decompose_batched_matmul import DecomposeBatchedMatmul
from .decompose_mlp_rows import DecomposeMlpRows
from .fold_apply_alpha import FoldApplyAlpha
from .fold_bias import FoldBias
from .fold_scale import FoldScale
from .fold_views import FoldViewOps
from .force_float_mode import ForceFloatMode
from .fuse_activation import FuseActivationCasts
from .fuse_pool import FusePool
from .legalize_layouts import LegalizeLayouts
from .pack import PackKernelArtifacts
from .pl_excise import ExcisePLNodes
from .placement import PlaceKernels
from .resolve import Resolve
from .transport import (
    BuildMemoryPlan,
    ClassifyTransportEntries,
    CollectMemoryEntries,
    LegalizeFanoutEntries,
    LegalizeMemtilePortLimits,
    MaterializeMemoryPlan,
    PlaceSharedBuffers,
)
from .verify_physical import VerifyPhysicalPlan

__all__ = [
    'ChooseParallelism',
    'AIEPass',
    'run_aie_passes',
    'DecomposeBatchedMatmul',
    'DecomposeMlpRows',
    'FuseActivationCasts',
    'FusePool',
    'FoldApplyAlpha',
    'FoldBias',
    'FoldScale',
    'ForceFloatMode',
    'FoldViewOps',
    'ExcisePLNodes',
    'CompactBufferRank',
    'LegalizeFanoutEntries',
    'LegalizeLayouts',
    'LegalizeMemtilePortLimits',
    'MaterializeConcatBuffers',
    'Resolve',
    'VerifyPhysicalPlan',
    'PackKernelArtifacts',
    'PlaceKernels',
    'CollectMemoryEntries',
    'ClassifyTransportEntries',
    'MaterializeMemoryPlan',
    'BuildMemoryPlan',
    'PlaceSharedBuffers',
]
