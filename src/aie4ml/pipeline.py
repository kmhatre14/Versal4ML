"""Core AIE compiler pipeline definition."""

from .passes import (
    ChooseParallelism,
    ClassifyTransportEntries,
    CollectMemoryEntries,
    CompactBufferRank,
    DecomposeBatchedMatmul,
    DecomposeMlpRows,
    ExcisePLNodes,
    DecomposeBatchedMatmul,
    DecomposeMlpRows,
    FoldApplyAlpha,
    FoldBias,
    FoldScale,
    FoldViewOps,
    ForceFloatMode,
    FuseActivationCasts,
    FusePool,
    LegalizeFanoutEntries,
    LegalizeLayouts,
    LegalizeMemtilePortLimits,
    MaterializeConcatBuffers,
    MaterializeMemoryPlan,
    PackKernelArtifacts,
    PlaceKernels,
    PlaceSharedBuffers,
    Resolve,
    VerifyPhysicalPlan,
)

HLS4ML_FLOW_SPEC = (
    ('decompose_batched_matmul', DecomposeBatchedMatmul),
    ('decompose_mlp_rows', DecomposeMlpRows),
    ('force_float', ForceFloatMode),
    ('fold_apply_alpha', FoldApplyAlpha),
    ('fold_bias', FoldBias),
    ('fold_scale', FoldScale),
    ('fuse', FuseActivationCasts),
    ('fuse_pool', FusePool),
    ('fuse_pooled', FuseActivationCasts),  # a ReLU after a fused pool: max and ReLU commute
    ('fold_views', FoldViewOps),
    ('pl_excise', ExcisePLNodes),  # before the search: it must only size the layers that stay on the AIE
    ('choose_parallelism', ChooseParallelism),  # AIEConfig Optimize
    ('resolve', Resolve),
    ('legalize_layouts', LegalizeLayouts),
    ('pack', PackKernelArtifacts),
    ('materialize_concat', MaterializeConcatBuffers),
    ('memory_collect', CollectMemoryEntries),
    ('fanout_legalize', LegalizeFanoutEntries),
    ('transport_classify', ClassifyTransportEntries),
    ('placement', PlaceKernels),
    ('memtile_legalize', LegalizeMemtilePortLimits),
    ('memory_plan', MaterializeMemoryPlan),
    ('compact_batch', CompactBufferRank),
    ('verify_physical', VerifyPhysicalPlan),
    ('place_shared_buffers', PlaceSharedBuffers),
)

DEFAULT_PIPELINE = tuple(pass_cls for _, pass_cls in HLS4ML_FLOW_SPEC)
