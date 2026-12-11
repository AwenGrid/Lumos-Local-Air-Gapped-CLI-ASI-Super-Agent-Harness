#!/usr/bin/env python3
"""
compact_faiss_fp16.py — Phase 5 Zero-Re-Embed 2x RAM & Disk Compaction Utility.

Converts existing FP32 FAISS indices (`shared_faiss.index`, `knowledge_faiss.index`, `private_faiss.index`)
into 16-bit normalized `IndexScalarQuantizer(QT_fp16, METRIC_INNER_PRODUCT)` in ~2 seconds with
atomic file replacement—cutting resident vector RAM from ~700 MB down to ~350 MB.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lumos_harness.config import HarnessConfig
from lumos_harness.memory_bridge import MemoryBridgeDaemon


def main() -> int:
    cfg = HarnessConfig.load()
    bridge = MemoryBridgeDaemon(
        base_dir=cfg.resolve_path("memory_dir"),
        sectors=cfg.memory["sectors"],
        lazy_encoder=True,
        use_fp16_index=True,
    )
    results = {}
    for sector in cfg.memory["sectors"]:
        results[sector] = bridge.compact_sector_to_fp16(sector)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
