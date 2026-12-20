#!/usr/bin/env python3
"""
import_library_faiss.py — v2.3.0 Zero-Re-Embedding 16-Bit FP16 Awen Grid Library Importer.

Converts an existing 1024d `BAAI/bge-large-en-v1.5` FAISS + JSONL archive (e.g. AGI 6.0's
360,196-chunk `E:\\books` MagicBooks index) straight into Lumos's 4th immutable `library` sector:
  - Zero GPU re-embedding (reconstructs exact verified 1024d vectors directly from source FAISS)
  - Compacts FP32 `IndexFlatL2` (1.4 GB) -> 16-bit `IndexScalarQuantizer(QT_fp16)` (~700 MB, MMAP)
  - Filters strictly to pure library entries (`[MagicBooks/...]` by default; skips stray chat/dreams)
  - Pre-builds `library_ledger_offsets.npy` (~2.8 MB) for 0.02s / 3 MB RAM `LazyJSONLLedger` boot
  - Bulk-syncs into `memory_data/fts5_index.sqlite` for hybrid BM25 + FP16 FAISS RRF recall.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lumos_harness.hybrid_fts import SQLiteFTS5Index

BOOK_TAG_RE = re.compile(r"^\[MagicBooks/([^\]]+)\]\s*", re.IGNORECASE)


def import_library(
    source_dir: Path,
    dest_memory_dir: Path,
    source_jsonl_name: str = "shared_entries.jsonl",
    source_faiss_name: str = "shared_memory_index.faiss",
    require_magicbooks_tag: bool = True,
    batch_size: int = 8192,
) -> dict:
    t0 = time.perf_counter()
    src_jsonl = source_dir / source_jsonl_name
    src_faiss = source_dir / source_faiss_name
    if not src_jsonl.exists() or not src_faiss.exists():
        raise FileNotFoundError(f"Missing source files in {source_dir}: {src_jsonl.name} / {src_faiss.name}")

    print(f"[Library Import] Opening read-only source FAISS ({src_faiss.stat().st_size / 1048576:.1f} MB)...", flush=True)
    src_idx = faiss.read_index(str(src_faiss), faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
    dim = int(src_idx.d)
    total_src = int(src_idx.ntotal)
    if dim != 1024:
        raise ValueError(f"Expected 1024d BGE-large index, got dim={dim}.")

    dest_memory_dir.mkdir(parents=True, exist_ok=True)
    dst_jsonl = dest_memory_dir / "library_ledger.jsonl"
    dst_jsonl_tmp = dest_memory_dir / "library_ledger.jsonl.tmp"
    dst_faiss = dest_memory_dir / "library_faiss.index"
    dst_faiss_tmp = dest_memory_dir / "library_faiss.index.tmp"
    dst_offsets = dest_memory_dir / "library_ledger_offsets.npy"
    dst_offsets_meta = dest_memory_dir / "library_ledger_offsets.meta.json"

    # Build 16-bit FP16 Inner-Product FAISS index (exact match for normalized BGE-large cosine similarity)
    dst_idx = faiss.IndexScalarQuantizer(dim, faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT)

    offsets: List[int] = []
    kept = 0
    skipped = 0
    pending_ids: List[int] = []

    def _flush_vecs(ids: List[int]) -> None:
        if not ids:
            return
        mat = np.empty((len(ids), dim), dtype=np.float32)
        for k, orig_i in enumerate(ids):
            mat[k] = src_idx.reconstruct(orig_i)
        # Ensure strict L2 normalization for inner-product cosine similarity
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat /= np.maximum(norms, 1e-8)
        if not dst_idx.is_trained:
            dst_idx.train(mat)
        dst_idx.add(mat)

    print(f"[Library Import] Streaming {total_src:,} source rows -> filtering pure library books & compacting to FP16...", flush=True)
    with src_jsonl.open("r", encoding="utf-8", errors="replace") as fin, dst_jsonl_tmp.open("wb") as fout:
        for orig_i, raw in enumerate(fin):
            if orig_i >= total_src:
                break
            s = raw.strip()
            if not s:
                continue
            try:
                val = json.loads(s)
                txt = val if isinstance(val, str) else str(val.get("text", ""))
            except Exception:
                txt = s
            txt = txt.strip()
            if not txt:
                skipped += 1
                continue

            if require_magicbooks_tag:
                m = BOOK_TAG_RE.match(txt)
                if not m:
                    skipped += 1
                    continue
                book_name = m.group(1).strip()[:120]
            else:
                book_name = "library"

            entry = {
                "text": txt,
                "metadata": {
                    "book": book_name,
                    "source_type": "awen_library",
                    "source_index": orig_i,
                },
            }
            pos = fout.tell()
            offsets.append(pos)
            fout.write((json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8"))
            pending_ids.append(orig_i)
            kept += 1

            if len(pending_ids) >= batch_size:
                _flush_vecs(pending_ids)
                pending_ids.clear()
                if kept % 49152 == 0:
                    print(f"  ... imported {kept:,} library chunks ({time.perf_counter() - t0:.1f}s)", flush=True)

        if pending_ids:
            _flush_vecs(pending_ids)
            pending_ids.clear()

    print(f"[Library Import] Writing 16-bit FP16 FAISS index ({kept:,} vectors)...", flush=True)
    faiss.write_index(dst_idx, str(dst_faiss_tmp))
    os.replace(str(dst_jsonl_tmp), str(dst_jsonl))
    os.replace(str(dst_faiss_tmp), str(dst_faiss))

    # Pre-save LazyJSONLLedger byte offsets (~2.8 MB) for 0.02s cold boot
    st = dst_jsonl.stat()
    np.save(dst_offsets, np.asarray(offsets, dtype=np.int64))
    dst_offsets_meta.write_text(
        json.dumps({"size": st.st_size, "mtime": st.st_mtime, "count": len(offsets)}),
        encoding="utf-8",
    )

    # Bulk-sync `library` into SQLite FTS5 BM25 index (updates `sector_counts` so boot is instant!)
    t_fts = time.perf_counter()
    print(f"[Library Import] Bulk-indexing {kept:,} library chunks into SQLite FTS5...", flush=True)
    fts_db = dest_memory_dir / "fts5_index.sqlite"
    fts = SQLiteFTS5Index(fts_db)
    conn = fts._conn
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("DELETE FROM memory_fts WHERE sector = 'library'")
    batch_rows: List[Tuple[str, int, str, str]] = []
    with dst_jsonl.open("r", encoding="utf-8", errors="replace") as fin:
        for idx_i, line in enumerate(fin):
            obj = json.loads(line)
            meta_s = json.dumps(obj.get("metadata") or {}, ensure_ascii=False)
            batch_rows.append(("library", idx_i, str(obj.get("text", "")), meta_s))
            if len(batch_rows) >= 10000:
                conn.executemany(
                    "INSERT INTO memory_fts (sector, ledger_idx, text, meta_json) VALUES (?, ?, ?, ?)",
                    batch_rows,
                )
                conn.commit()
                batch_rows.clear()
        if batch_rows:
            conn.executemany(
                "INSERT INTO memory_fts (sector, ledger_idx, text, meta_json) VALUES (?, ?, ?, ?)",
                batch_rows,
            )
            conn.commit()
            batch_rows.clear()
    conn.execute(
        "INSERT OR REPLACE INTO sector_counts (sector, indexed_count) VALUES ('library', ?)",
        (kept,),
    )
    conn.commit()
    fts.close()

    total_s = round(time.perf_counter() - t0, 2)
    fts_s = round(time.perf_counter() - t_fts, 2)
    summary = {
        "ok": True,
        "source_dir": str(source_dir),
        "kept_library_chunks": kept,
        "skipped_non_book_chunks": skipped,
        "faiss_index_mb": round(dst_faiss.stat().st_size / 1048576, 2),
        "jsonl_ledger_mb": round(dst_jsonl.stat().st_size / 1048576, 2),
        "offsets_npy_mb": round(dst_offsets.stat().st_size / 1048576, 2),
        "fts5_sync_s": fts_s,
        "total_elapsed_s": total_s,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-re-embedding FP32 -> 16-bit FP16 Awen Grid Library importer.")
    ap.add_argument("--source-dir", type=str, default=str(ROOT / "data" / "library_import"))
    ap.add_argument("--dest-dir", type=str, default=str(ROOT / "memory_data"))
    ap.add_argument("--all-rows", action="store_true", help="Import all rows without requiring [MagicBooks/...] prefix.")
    args = ap.parse_args()
    import_library(
        source_dir=Path(args.source_dir),
        dest_memory_dir=Path(args.dest_dir),
        require_magicbooks_tag=not args.all_rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
