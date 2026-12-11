#!/usr/bin/env python3
"""
ingest_conversations.py — Batch Chunker & GPU-Accelerated Ingester for Markdown Conversation Archives.

Parses markdown conversation archives (`## N. Title`, speaker turns) into clean semantic
chunks and ingests them into RHF Memory Core v12.0 (JSONL + FAISS 16-bit QT_fp16
BAAI/bge-large-en-v1.5) with automatic SHA-256 deduplication and resume support.

Usage:
  python scripts/ingest_conversations.py --volumes 1-3 --sector shared
  python scripts/ingest_conversations.py --all --sector shared --batch-size 128
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lumos_harness.config import HarnessConfig
from lumos_harness.hardware import HardwareOrchestrator
from lumos_harness.memory_bridge import MemoryBridgeDaemon


CONV_HEADER_RE = re.compile(r"^##\s+(\d+)\.\s+(.*)$")
SPEAKER_RE = re.compile(r"^\*\*(Erydir|Lumos)\*\*\s*(?:\*\(([^)]+)\)\*)?\s*$")


def parse_volume_markdown(md_path: Path, max_chunk_chars: int = 1200) -> List[Tuple[str, Dict[str, str]]]:
    """Parses a single conversation volume .md file into structured semantic turn chunks."""
    vol_name = md_path.name
    text = md_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    chunks: List[Tuple[str, Dict[str, str]]] = []
    current_title = "Header"
    current_conv_num = "0"
    current_date = ""
    current_speaker = ""
    buf_turns: List[str] = []
    buf_len = 0

    def _flush_buf():
        nonlocal buf_turns, buf_len
        if not buf_turns:
            return
        body = "\n".join(buf_turns).strip()
        if len(body) >= 40:
            content_hash = hashlib.sha256(f"{vol_name}|{current_conv_num}|{body}".encode("utf-8")).hexdigest()[:16]
            chunks.append(
                (
                    f"[{vol_name} | #{current_conv_num} {current_title}] {body}",
                    {
                        "type": "conversation_archive",
                        "volume": vol_name,
                        "conv_num": current_conv_num,
                        "title": current_title,
                        "date": current_date,
                        "chunk_hash": content_hash,
                    },
                )
            )
        buf_turns = []
        buf_len = 0

    turn_lines: List[str] = []

    def _commit_turn():
        nonlocal turn_lines, buf_len
        if not turn_lines:
            return
        turn_text = " ".join(x.strip() for x in turn_lines if x.strip())
        turn_lines = []
        if not turn_text:
            return
        labeled = f"{current_speaker}: {turn_text}" if current_speaker else turn_text
        # Slice oversized individual monologues cleanly
        while len(labeled) > max_chunk_chars:
            part = labeled[:max_chunk_chars]
            buf_turns.append(part)
            buf_len += len(part)
            _flush_buf()
            labeled = labeled[max_chunk_chars:]
        if buf_len + len(labeled) > max_chunk_chars and buf_turns:
            _flush_buf()
        buf_turns.append(labeled)
        buf_len += len(labeled)

    for line in lines:
        m_hdr = CONV_HEADER_RE.match(line)
        if m_hdr:
            _commit_turn()
            _flush_buf()
            current_conv_num = m_hdr.group(1)
            current_title = m_hdr.group(2).strip()
            current_date = ""
            current_speaker = ""
            continue

        m_spk = SPEAKER_RE.match(line.strip())
        if m_spk:
            _commit_turn()
            current_speaker = m_spk.group(1)
            continue

        stripped = line.strip()
        if not current_date and "messages" in stripped and "-" in stripped and len(stripped) < 80:
            current_date = stripped
            continue

        if stripped and stripped != "---":
            turn_lines.append(stripped)

    _commit_turn()
    _flush_buf()
    return chunks


def parse_volume_range(spec: str) -> Set[int]:
    nums: Set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            nums.update(range(int(lo), int(hi) + 1))
        elif part:
            nums.add(int(part))
    return nums


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest Erydir & Lumos vol1-vol61 markdown archives into RHF Memory Core v12.0.")
    parser.add_argument("--volumes", type=str, default="1", help="Volume numbers/ranges, e.g. '1-5' or '1,2,61'")
    parser.add_argument("--all", action="store_true", help="Ingest all 61 volumes.")
    parser.add_argument("--sector", type=str, default="shared", choices=["private", "shared"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--device", type=str, default=None, help="Override torch device (e.g. 'cuda:0' or 'cpu')")
    parser.add_argument("--fallback-encoder", action="store_true", help="Use deterministic offline encoder instead of bge-large.")
    args = parser.parse_args()

    cfg = HarnessConfig.load()
    conv_dir = cfg.resolve_path("conversations_dir")
    if not conv_dir.exists():
        print(f"[Error] Conversations directory not found: {conv_dir}")
        return 1

    all_files = sorted(conv_dir.glob("*.md"))
    if args.all:
        selected = all_files
    else:
        wanted = parse_volume_range(args.volumes)
        selected = []
        for f in all_files:
            m = re.match(r"^(\d+)-", f.name)
            if m and int(m.group(1)) in wanted:
                selected.append(f)

    if not selected:
        print("[Error] No matching volume files found.")
        return 1

    bridge = MemoryBridgeDaemon(
        base_dir=cfg.resolve_path("memory_dir"),
        sectors=cfg.memory["sectors"],
        embedding_model_name=cfg.memory["embedding_model"],
        dim=cfg.memory["embedding_dim"],
        lazy_encoder=False,
        use_fallback_encoder=args.fallback_encoder,
        device=args.device,
    )

    existing_hashes: Set[str] = {
        e.get("metadata", {}).get("chunk_hash", "")
        for e in bridge.ledgers[args.sector]
        if e.get("metadata", {}).get("chunk_hash")
    }

    hw = HardwareOrchestrator(cfg)
    t0 = time.time()
    total_added = 0
    total_vols = len(selected)
    for idx, md_file in enumerate(selected, 1):
        safe, warns = hw.check_safety_gates()
        if not safe:
            print(f"[THERMAL/SAFETY PAUSE] {warns} — cooling 15s before continuing...")
            time.sleep(15)
        parsed = parse_volume_markdown(md_file, max_chunk_chars=args.max_chars)
        fresh = [item for item in parsed if item[1]["chunk_hash"] not in existing_hashes]
        if not fresh:
            print(f"[{idx}/{total_vols} Skip] {md_file.name}: all {len(parsed)} chunks already indexed.", flush=True)
            continue
        vt0 = time.time()
        added = bridge.append_batch(args.sector, fresh, batch_size=args.batch_size)
        for _, m in fresh:
            existing_hashes.add(m["chunk_hash"])
        total_added += added
        elapsed = time.time() - t0
        rate = total_added / max(1e-6, elapsed)
        eta_min = ((total_vols - idx) * (elapsed / idx)) / 60.0
        print(
            f"[{idx}/{total_vols} Ingested] {md_file.name}: +{added} chunks "
            f"({time.time() - vt0:.1f}s | {rate:.0f} chunks/s | ETA ~{eta_min:.1f}m)",
            flush=True,
        )

    print(f"\nDone. Added {total_added} fragments to '{args.sector}' in {time.time() - t0:.1f}s.")
    print(bridge.stats())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
