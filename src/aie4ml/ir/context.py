# Copyright 2025 D. Danopoulos, aie4ml
# SPDX-License-Identifier: Apache-2.0

"""Backend context shared across AIE passes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from .graph import AIEPipelineIR

CONTEXT_ATTR = '_aie_backend_context'


@dataclass
class TraitDefinition:
    """Describes an optional capability attached to IR nodes."""

    name: str
    dialects: Tuple[str, ...]
    fields: Tuple[str, ...] = ()
    description: str = ''

    def supports(self, dialect: str) -> bool:
        return not self.dialects or dialect in self.dialects


@dataclass
class TraitRegistry:
    """Central registry of trait definitions."""

    _traits: Dict[str, TraitDefinition] = field(default_factory=dict)

    def register(self, trait: TraitDefinition) -> None:
        self._traits[trait.name] = trait

    def get(self, name: str) -> TraitDefinition:
        try:
            return self._traits[name]
        except KeyError as exc:
            raise KeyError(f'Unknown trait "{name}".') from exc

    def supported_for(self, dialect: str) -> List[TraitDefinition]:
        return [trait for trait in self._traits.values() if trait.supports(dialect)]


@dataclass
class BackendPolicies:
    """Policies steering graph lowering and transformation stages."""

    fusion: Dict[str, Any] = field(default_factory=dict)
    decomposition: Dict[str, Any] = field(default_factory=dict)
    pack: Dict[str, Any] = field(default_factory=dict)
    cache: Dict[str, Any] = field(default_factory=dict)
    tensors_have_batch: bool = False


@dataclass
class DeviceSpec:
    """Model-level device specification published to passes."""

    platform: str
    generation: str
    columns: int
    rows: int
    column_start: int
    row_start: int
    plio_width_bits: int
    bank_mem_bytes: int
    max_mem_in_ports: int
    max_mem_out_ports: int
    dialect: str
    vector_bytes: int = 64
    # Memtile DMA-channel budget, distinct from the stream-port caps above. A memtile has
    # a fixed number of mm2s (read) and s2mm (write) DMA channels -- 6 each on AIE-ML --
    # and each shared-buffer reader consumes one mm2s channel, each writer one s2mm. The
    # port caps (8/8) bound a SINGLE buffer; the channel budget bounds every buffer the
    # router collocates on one memtile. Exceeding it is aiecompiler 77-4353. Defaulted so
    # a catalog that omits the keys is unaffected.
    max_mem_mm2s_channels: int = 6
    max_mem_s2mm_channels: int = 6
    # Ping-pong depth of the materialized shared buffers. 2 (double-buffered) overlaps a
    # producer's write with the consumer's read, but costs twice the DMA buffer
    # descriptors per port; a memtile has a fixed BD pool, so a graph with many
    # high-fanout shared buffers can exhaust it (aiecompiler 77-4352). Setting 1 halves
    # the BD demand and serializes those transfers.
    shared_buffer_num_buffers: int = 2
    # Keep the default 1-row top/bottom placement keepout on the single-tile attention head
    # kernels (score/ctx matmul, softmax). The keepout spreads them out for the router
    # (aiecompiler 35-3166) but costs a 2x3 block per kernel; multi-head, multi-layer graphs
    # can run out of array. False drops it for those kernels only.
    attention_vertical_keepout: bool = True
    # Same 1-row top/bottom keepout, for the single-row Dense and elementwise Add kernels.
    # Each such kernel then blocks a 2x3 region, which caps deep encoder stacks well below
    # the array's core count (a 6-encoder JetFormer-tiny needs ~305 of 296 cells with it).
    # False drops it for those kernels only; the router may then need to work harder.
    dense_vertical_keepout: bool = True
    # Concrete Vitis FPGA part string (e.g. 'xcve2802-vsvh1760-2MP-e-S'), 
    part: str = ''
    # PL on-chip budget for the data mover preload buffers, as block geometry. The buffers are
    # bound to URAM or BRAM depending on PLMemory, so both pools are carried here; system
    # planning picks the matching one. Sourced from the catalog's "UltraRAM"/"BlockRAM" entries;
    # 0 when the device does not declare a pool (only hardware-target system planning uses these).
    uram_total_bytes: int = 0
    uram_block_bytes: int = 0
    uram_blocks: int = 0
    bram_block_bytes: int = 0
    bram_blocks: int = 0
    # Per-block geometry (one RAM primitive): Depth x WidthBits. A 512-bit data-mover word is
    # width-pinned to ceil(512/WidthBits) blocks and its depth rounds up to Depth. Defaults are
    # the Versal AIE-ML values (URAM288 = 4096x72, RAMB36 SDP = 512x72) when a catalog omits them.
    uram_depth: int = 4096
    uram_width_bits: int = 72
    bram_depth: int = 512
    bram_width_bits: int = 72

    @classmethod
    def from_config(cls, platform: str, cfg: Dict[str, Any]) -> 'DeviceSpec':
        def _require_int(source: Dict[str, Any], key: str) -> int:
            if key not in source:
                raise KeyError(f'AIEConfig missing "{key}".')
            return int(source[key])

        def _require_bank_mem_bytes(source: Dict[str, Any]) -> int:
            if 'BankMemBytes' not in source:
                raise KeyError('AIEConfig Memory missing "BankMemBytes".')
            return int(source['BankMemBytes'])

        uram = cfg.get('UltraRAM', {}) or {}
        bram = cfg.get('BlockRAM', {}) or {}

        return cls(
            platform=platform,
            generation=str(cfg['Generation']),
            columns=_require_int(cfg, 'Columns'),
            rows=_require_int(cfg, 'Rows'),
            column_start=_require_int(cfg, 'ColumnStart'),
            row_start=_require_int(cfg, 'RowStart'),
            plio_width_bits=_require_int(cfg, 'PLIOWidthBits'),
            bank_mem_bytes=_require_bank_mem_bytes(cfg['Memory']),
            max_mem_in_ports=_require_int(cfg, 'MaxMemTileInPorts'),
            max_mem_out_ports=_require_int(cfg, 'MaxMemTileOutPorts'),
            dialect=detect_dialect(str(cfg['Generation'])),
            vector_bytes=int(cfg.get('VectorBytes', 64)),
            max_mem_mm2s_channels=int(cfg.get('MaxMemTileMM2SChannels', 6)),
            max_mem_s2mm_channels=int(cfg.get('MaxMemTileS2MMChannels', 6)),
            shared_buffer_num_buffers=int(cfg.get('SharedBufferNumBuffers', 2)),
            attention_vertical_keepout=bool(cfg.get('AttentionVerticalKeepout', True)),
            dense_vertical_keepout=bool(cfg.get('DenseVerticalKeepout', True)),
            part=str(cfg.get('Part', '') or ''),
            uram_total_bytes=int(uram.get('TotalBytes', 0)),
            uram_block_bytes=int(uram.get('BlockBytes', 0)),
            uram_blocks=int(uram.get('Blocks', 0)),
            bram_block_bytes=int(bram.get('BlockBytes', 0)),
            bram_blocks=int(bram.get('Blocks', 0)),
            uram_depth=int(uram.get('Depth', 4096)),
            uram_width_bits=int(uram.get('WidthBits', 72)),
            bram_depth=int(bram.get('Depth', 512)),
            bram_width_bits=int(bram.get('WidthBits', 72)),
        )


@dataclass
class ProjectConfig:
    """Project-level config populated during lowering; consumed by writer, simulation, and build."""

    output_dir: Path
    project_name: str
    stamp: Optional[str]
    custom_sources: Dict[str, str]


def detect_dialect(generation: str) -> str:
    norm = (generation or '').upper()
    if any(token in norm for token in ('AIE-ML', 'AIE-MLV2', 'XDNA', 'AIE2')):
        return 'AIE2'
    return 'AIE'


@dataclass
class AIEBackendContext:
    """Container carrying IR graph, device spec, traits and policies."""

    device: DeviceSpec
    policies: BackendPolicies
    project_config: ProjectConfig
    aie_config: Dict[str, Any] = field(default_factory=dict)
    traits: TraitRegistry = field(default_factory=TraitRegistry)
    ir: AIEPipelineIR = field(default_factory=AIEPipelineIR)
    # The source frontend model (hls4ml ModelGraph). 
    source_model: Any = None

    def reset_ir(self) -> None:
        self.ir.reset()


def ensure_backend_context(model, factory: Callable[[], AIEBackendContext]) -> AIEBackendContext:
    """Return the shared backend context, creating it if needed."""
    ctx = getattr(model, CONTEXT_ATTR, None)
    if ctx is None:
        ctx = factory()
        setattr(model, CONTEXT_ATTR, ctx)
    return ctx


def get_backend_context(model_or_ctx: Union[Any, AIEBackendContext]) -> AIEBackendContext:
    if isinstance(model_or_ctx, AIEBackendContext):
        return model_or_ctx
    ctx = getattr(model_or_ctx, CONTEXT_ATTR, None)
    if ctx is None:
        raise RuntimeError('AIE backend context missing. Run lowering before invoking downstream passes.')
    return ctx
