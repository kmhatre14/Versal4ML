# Copyright 2025 D. Danopoulos, aie4ml
# SPDX-License-Identifier: Apache-2.0

"""Place shared buffers so no memtile's DMA channels are overrun.

A memtile has a fixed number of mm2s (read) and s2mm (write) DMA channels -- 6 each on
AIE-ML. Each shared-buffer reader consumes one mm2s channel and each writer one s2mm. The
memtile *stream-port* caps (8/8, legalized in memtile.py) bound a single buffer, but
nothing bounds the set of buffers aiecompiler collocates on one memtile. Shared buffers
carry no placement constraint (only kernels do), so the router is free to park two
high-fanout buffers together and overrun the budget: in the ViT the Q/K/V projection
outputs each fan out into one buffer per head with 4 readers apiece, and two 4-reader
buffers on one memtile need 8 > 6 mm2s channels (aiecompiler 77-4353).

The fix is to give the conflicting buffers an explicit memtile. ADF's ``not_equal``
(anti-collocation) is NOT usable here -- aiecompiler rejects it between two buffer
locations ("Combination of lhs parameter 'adf::location<adf::buffer>' and rhs parameter
'adf::location<adf::buffer>' is not supported"), and AMD ships no working example of it.
The demonstrated idiom is absolute placement:

    adf::location<adf::buffer>(buf) = adf::address(col, MEMTILE_ROW, 0);

On AIE-ML there is one memtile per column, on absolute row 1, holding 512 KB. Buffers are
packed: each goes to the nearest EMPTY memtile, else the nearest one that still has the DMA
channels AND the memory for it, at the next free offset (a double-buffered buffer takes ping then pong). One
buffer per memtile would be simpler but runs out of columns: an 8-head attention has ~46
buffers for 37 memtiles, most with a single reader and writer.

This pass stays INERT unless a conflict actually exists: if no two buffers could overrun a
memtile by sharing it, nothing is emitted and aiecompiler places buffers exactly as before
(so the working SEQ=160 build and the unit tests are byte-identical). Only when a genuine
conflict is present does it pin every buffer, which is what makes the result airtight.

Each buffer is placed on the column of its producer kernel where possible (falling back to
its consumer), then to the nearest free column, so pinning does not drag a buffer far from
the kernels that feed and drain it.
"""

from __future__ import annotations

import math
import re
from itertools import combinations
from typing import Any, Dict, List, Optional

from ...ir import get_backend_context
from ..base import AIEPass

# AIE-ML memory tiles occupy one row, absolute row 1 (row 0 is the shim/PL interface row).
MEMTILE_ROW = 1
# A memtile is 512 KB; a double-buffered shared buffer pins ping at 0 and pong at the half.
MEMTILE_BYTES = 0x80000
# Packed buffers start on this boundary. ponytail: coarse (wastes <16 KB per buffer); lower it if
# a design runs out of memtile memory rather than DMA channels.
BUFFER_ALIGN = 0x4000


class PlaceSharedBuffers(AIEPass):
    """Pin shared buffers to distinct memtiles when collocation would overrun DMA channels."""

    def __init__(self):
        self.name = 'place_shared_buffers'

    def transform(self, model_or_ctx) -> bool:
        ctx = get_backend_context(model_or_ctx)
        plan = ctx.ir.physical.plan
        if not isinstance(plan, dict):
            return False
        buffers = [buf for buf in plan.get('buffers', []) if buf.get('readers') or buf.get('writers')]
        if not buffers:
            return False

        mm2s = int(getattr(ctx.device, 'max_mem_mm2s_channels', 6))
        s2mm = int(getattr(ctx.device, 'max_mem_s2mm_channels', 6))

        # readers -> mm2s channels, writers -> s2mm channels. Both counts already account for
        # fanout replicas, graph-output readers and _uN port-split shards: this runs on the
        # final materialized buffer list.
        def demand(buf) -> tuple:
            return len(buf.get('readers', [])), len(buf.get('writers', []))

        conflict = any(
            ra + rb > mm2s or wa + wb > s2mm
            for (ra, wa), (rb, wb) in combinations((demand(buf) for buf in buffers), 2)
        )
        if not conflict:
            # No pair can overrun a memtile by sharing it; leave placement to aiecompiler.
            plan['buffer_placements'] = []
            return False

        placements = self._assign_columns(ctx, buffers, mm2s, s2mm)
        plan['buffer_placements'] = placements
        return True

    def _assign_columns(self, ctx, buffers, mm2s: int, s2mm: int) -> List[Dict[str, Any]]:
        device = ctx.device
        first_col = int(device.column_start)
        last_col = int(device.columns) - 1
        # Per-column usage: [mm2s channels, s2mm channels, bytes].
        used = {col: [0, 0, 0] for col in range(first_col, last_col + 1)}

        # A buffer whose own demand exceeds the budget cannot fit a memtile even alone. That is
        # a different, pre-existing gap -- memtile.py splits on the 8-port stream limit, not the
        # 6-channel DMA limit -- so give it an empty memtile rather than rejecting it here;
        # aiecompiler reports it if the graph is ever actually routed.
        placements: List[Dict[str, Any]] = []
        for buf in buffers:
            readers, writers = len(buf.get('readers', [])), len(buf.get('writers', []))
            copies = 1 if int(buf.get('num_buffers', 2)) < 2 else 2
            size = -(-_buffer_bytes(buf) // BUFFER_ALIGN) * BUFFER_ALIGN  # ceil to the alignment

            def fits(col):
                r, w, b = used[col]
                empty = (r, w, b) == (0, 0, 0)
                in_budget = (r + readers <= mm2s and w + writers <= s2mm) or empty
                return in_budget and b + copies * size <= MEMTILE_BYTES

            candidates = [col for col in used if fits(col)]
            if not candidates:
                raise RuntimeError(
                    f"shared buffer {buf['name']!r} ({readers} readers, {writers} writers, {size} B) fits no "
                    f'memtile in columns {first_col}..{last_col} within the {mm2s} mm2s / {s2mm} s2mm '
                    'DMA-channel and memory budget.'
                )
            preferred = self._preferred_column(ctx, buf)
            target = first_col if preferred is None else min(max(int(preferred), first_col), last_col)
            # An empty memtile first (so designs that fit one buffer per memtile place exactly as
            # before), then the nearest one with room.
            col = min(candidates, key=lambda c: (used[c] != [0, 0, 0], abs(c - target), c))

            base = used[col][2]
            used[col][0] += readers
            used[col][1] += writers
            used[col][2] += copies * size
            offsets = [base + i * size for i in range(copies)]
            placements.append({'name': buf['name'], 'col': int(col), 'row': MEMTILE_ROW, 'offsets': offsets})

        return placements

    @staticmethod
    def _preferred_column(ctx, buf) -> Optional[int]:
        """Column of the kernel that writes the buffer, else the one that reads it.

        Keeps a pinned buffer next to the kernels that feed and drain it, so forcing an
        explicit memtile does not turn a short route into a cross-array one. PLIO endpoints
        have no placement and are skipped.
        """
        placements = ctx.ir.physical.placements
        for endpoints, key in ((buf.get('writers', []), 'source_endpoint'), (buf.get('readers', []), 'target_endpoint')):
            for endpoint in endpoints:
                meta = endpoint.get(key) or {}
                placement = placements.get(meta.get('op_impl'))
                if placement is not None:
                    return int(placement['col'])
        return None


def _buffer_bytes(buf) -> int:
    """Bytes of one copy of a shared buffer: its element count times the ctype width."""
    bits = re.search(r'(\d+)', str(buf.get('ctype', '')))
    elem = int(bits.group(1)) // 8 if bits else 4  # int8_t/uint16_t/...; float -> 4
    return int(math.prod(int(d) for d in buf['dimension'])) * max(1, elem)
