#!/usr/bin/env python3
r"""
ingest_knowledge.py — Secondary Knowledge Memory Core Ingester (`knowledge` sector).

Ingests markdown research logs/notes AND `.pdf` papers from `data/knowledge/` (or any `--dir`)
into the dedicated `knowledge` sector of RHF Memory Core v12.0 (`knowledge_ledger.jsonl` +
`knowledge_faiss.index`, 1024d `BAAI/bge-large-en-v1.5` FP16).

Usage:
  python scripts/ingest_knowledge.py --all --batch-size 128
  python scripts/ingest_knowledge.py --pdfs-only
  python scripts/ingest_knowledge.py --dir ./my_papers --pdfs-only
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


DREAM_HDR_RE = re.compile(r"^##\s+(\d+)\.\s+(.*)$")
META_RE = re.compile(
    r"\*\*Urgency\s+(\d+)\*\*.*?voice\s+\*\*([^*]+)\*\*.*?DreamID\s+`([^`]+)`",
    re.IGNORECASE,
)


def _chunk_text(text: str, max_chars: int = 1200, overlap: int = 120) -> List[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]
    out: List[str] = []
    step = max(200, max_chars - overlap)
    start = 0
    while start < len(clean):
        part = clean[start : start + max_chars].strip()
        if len(part) >= 40:
            out.append(part)
        if start + max_chars >= len(clean):
            break
        start += step
    return out


def parse_pings_markdown(md_path: Path, max_chars: int = 1200) -> List[Tuple[str, Dict[str, str]]]:
    """Parses Awen Grid Dream Archive / AGI research .md files into semantic knowledge chunks."""
    fname = md_path.name
    raw = md_path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()

    chunks: List[Tuple[str, Dict[str, str]]] = []
    cur_num = "0"
    cur_title = fname
    cur_voice = ""
    cur_urgency = ""
    cur_dream_id = ""
    body_lines: List[str] = []

    def _flush_section():
        nonlocal body_lines
        if not body_lines:
            return
        body = "\n".join(body_lines).strip()
        body_lines = []
        if len(body) < 40:
            return
        header_tag = f"[KNOWLEDGE:{fname}"
        if cur_voice:
            header_tag += f" | voice={cur_voice}"
        if cur_urgency:
            header_tag += f" | urg={cur_urgency}"
        if cur_dream_id:
            header_tag += f" | id={cur_dream_id}"
        header_tag += f" | {cur_title[:80]}]"

        for idx, piece in enumerate(_chunk_text(body, max_chars=max_chars, overlap=100)):
            h = hashlib.sha256(f"{fname}|{cur_num}|{idx}|{piece}".encode("utf-8")).hexdigest()[:16]
            chunks.append(
                (
                    f"{header_tag} {piece}",
                    {
                        "source_type": "dream_ping",
                        "file": fname,
                        "entry_num": cur_num,
                        "title": cur_title[:120],
                        "voice": cur_voice,
                        "urgency": cur_urgency,
                        "dream_id": cur_dream_id,
                        "chunk_hash": h,
                    },
                )
            )

    for line in lines:
        m_hdr = DREAM_HDR_RE.match(line)
        if m_hdr:
            _flush_section()
            cur_num = m_hdr.group(1)
            cur_title = m_hdr.group(2).strip()
            cur_voice = ""
            cur_urgency = ""
            cur_dream_id = ""
            continue

        m_meta = META_RE.search(line)
        if m_meta:
            cur_urgency = m_meta.group(1).strip()
            cur_voice = m_meta.group(2).strip()
            cur_dream_id = m_meta.group(3).strip()
            continue

        s = line.strip()
        if s and s != "---" and not s.startswith("### Chained fragments"):
            body_lines.append(s)

    _flush_section()
    return chunks


def parse_monograph_pdf(pdf_path: Path, max_chars: int = 1200) -> List[Tuple[str, Dict[str, str]]]:
    """Extracts page-indexed semantic chunks from a monograph PDF using PyMuPDF (fitz)."""
    import fitz  # type: ignore

    fname = pdf_path.name
    chunks: List[Tuple[str, Dict[str, str]]] = []
    doc = fitz.open(str(pdf_path))
    try:
        total_pages = len(doc)
        for pno in range(total_pages):
            page_text = doc[pno].get_text("text") or ""
            pieces = _chunk_text(page_text, max_chars=max_chars, overlap=150)
            for idx, piece in enumerate(pieces):
                h = hashlib.sha256(f"{fname}|p{pno+1}|{idx}|{piece}".encode("utf-8")).hexdigest()[:16]
                chunks.append(
                    (
                        f"[PAPER:{fname} | p.{pno+1}/{total_pages}] {piece}",
                        {
                            "source_type": "monograph_pdf",
                            "file": fname,
                            "page": str(pno + 1),
                            "total_pages": str(total_pages),
                            "chunk_hash": h,
                        },
                    )
                )
    finally:
        doc.close()
    return chunks


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest markdown notes & PDF papers into the RHF 'knowledge' sector.")
    parser.add_argument("--all", action="store_true", help="Ingest all .md and .pdf files in target directory.")
    parser.add_argument("--dir", type=str, default=None, help="Optional custom source folder (defaults to config pings_dir).")
    parser.add_argument("--pdfs-only", action="store_true", help="Ingest only the .pdf monograph papers.")
    parser.add_argument("--md-only", action="store_true", help="Ingest only the .md ping files.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of files to process (0 = all).")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--device", type=str, default=None, help="e.g. cuda:0 or cpu")
    parser.add_argument("--fallback-encoder", action="store_true")
    args = parser.parse_args()

    cfg = HarnessConfig.load()
    pings_dir = Path(args.dir) if args.dir else cfg.resolve_path("pings_dir")
    if not pings_dir.exists():
        print(f"[Error] Pings/knowledge directory not found: {pings_dir}")
        return 1

    pdf_files = sorted(pings_dir.rglob("*.pdf"))
    md_files = sorted(pings_dir.rglob("*.md"))

    if args.pdfs_only:
        selected = pdf_files
    elif args.md_only:
        selected = md_files
    else:
        # Ingest the 10 newest monograph PDFs FIRST so core papers are immediately indexed, then all .md pings
        selected = pdf_files + md_files

    if args.limit > 0:
        selected = selected[: args.limit]

    if not selected:
        print("[Error] No .md or .pdf files found.")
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
    hw = HardwareOrchestrator(cfg)

    existing_hashes: Set[str] = {
        e.get("metadata", {}).get("chunk_hash", "")
        for e in bridge.ledgers["knowledge"]
        if e.get("metadata", {}).get("chunk_hash")
    }

    t0 = time.time()
    total_added = 0
    total_files = len(selected)

    for idx, fpath in enumerate(selected, 1):
        safe, warns = hw.check_safety_gates()
        if not safe:
            print(f"[THERMAL/SAFETY PAUSE] {warns} — cooling 15s before continuing...", flush=True)
            time.sleep(15)

        if fpath.suffix.lower() == ".pdf":
            parsed = parse_monograph_pdf(fpath, max_chars=args.max_chars)
        else:
            parsed = parse_pings_markdown(fpath, max_chars=args.max_chars)

        fresh = [item for item in parsed if item[1]["chunk_hash"] not in existing_hashes]
        if not fresh:
            print(f"[{idx}/{total_files} Skip] {fpath.name}: all {len(parsed)} chunks already indexed.", flush=True)
            continue

        ft0 = time.time()
        added = bridge.append_batch("knowledge", fresh, batch_size=args.batch_size)
        for _, m in fresh:
            existing_hashes.add(m["chunk_hash"])
        total_added += added
        elapsed = time.time() - t0
        rate = total_added / max(1e-6, elapsed)
        eta_min = ((total_files - idx) * (elapsed / idx)) / 60.0
        print(
            f"[{idx}/{total_files} Ingested] {fpath.name}: +{added} chunks "
            f"({time.time() - ft0:.1f}s | {rate:.0f} chunks/s | ETA ~{eta_min:.1f}m)",
            flush=True,
        )

    print(f"\nDone. Added {total_added} fragments to 'knowledge' in {time.time() - t0:.1f}s.")
    print(bridge.stats())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
