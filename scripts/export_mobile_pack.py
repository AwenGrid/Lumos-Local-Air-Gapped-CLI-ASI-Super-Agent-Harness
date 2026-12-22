#!/usr/bin/env python3
"""
export_mobile_pack.py — PC-Side Mobile Knowledge Pack Exporter for Lumos Pocket (Android / Termux).

Reads the v1.1 desktop Harness SQLite FTS5 index (`memory_data/fts5_index.sqlite`) and exports
clean, self-contained, single-file `.sqlite` packs (journal_mode=DELETE, FTS5 optimized + VACUUMed)
with SHA-256 checksums and an SPCS SHA-256 Merkle Root manifest.

Modes:
  - pdfs      : Exports only monograph PDF chunks from `knowledge` (~3-10 MB, ultra-lightweight)
  - knowledge : Exports the full `knowledge` bank (monograph PDFs + research/dream pings; no conversations)
  - personal  : Exports `shared` (conversations) + `knowledge` (full personal vault; optional `--include-private` / `--include-library`)
  - library   : Exports the `library` sector (`library_fts5.sqlite`) for large SD-card / tablet deployments
  - all       : Exports pdfs, knowledge, and personal packs in one run

Zero re-embedding required. Never modifies the live desktop FAISS or JSONL indices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from lumos_harness.config import HarnessConfig
from lumos_harness.hybrid_fts import SQLiteFTS5Index
from lumos_harness.phase5_proofs import SPCSMerkleAccumulator
from lumos_harness.research_ephemeris import REGULUS_EMPIRICAL_ANCHORS


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sync_desktop_fts_if_requested(cfg_root: Path, fts_path: Path) -> Dict[str, int]:
    """Incrementally syncs JSONL ledgers into desktop fts5_index.sqlite without touching FAISS."""
    fts = SQLiteFTS5Index(fts_path)
    synced: Dict[str, int] = {}
    try:
        mem_dir = fts_path.parent
        for sector in ("shared", "knowledge", "private"):
            ledger_file = mem_dir / f"{sector}_ledger.jsonl"
            if not ledger_file.exists():
                continue
            entries: List[Dict[str, Any]] = []
            with ledger_file.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        entries.append(json.loads(s))
                    except Exception:
                        continue
            added = fts.sync_sector(sector, entries)
            synced[sector] = added
    finally:
        fts.close()
    return synced


def _export_single_pack(
    src_db: Path,
    dst_db: Path,
    pack_name: str,
    where_sql: str,
    where_params: Tuple[Any, ...],
    batch_size: int = 5000,
) -> Dict[str, Any]:
    """Exports matching rows from source FTS5 DB into a standalone, optimized, VACUUMed SQLite pack."""
    t0 = time.perf_counter()
    if dst_db.exists():
        dst_db.unlink()
    dst_db.parent.mkdir(parents=True, exist_ok=True)

    src = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    dst = sqlite3.connect(str(dst_db))
    try:
        # Single-file portable SQLite mode (no -wal/-shm sidecars on Android)
        dst.execute("PRAGMA journal_mode=DELETE;")
        dst.execute("PRAGMA synchronous=OFF;")
        dst.execute("PRAGMA temp_store=MEMORY;")
        dst.execute(
            """
            CREATE VIRTUAL TABLE memory_fts
            USING fts5(sector UNINDEXED, ledger_idx UNINDEXED, text, meta_json UNINDEXED, tokenize='unicode61');
            """
        )
        dst.execute(
            """
            CREATE TABLE sector_counts (
                sector TEXT PRIMARY KEY,
                indexed_count INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        dst.execute(
            """
            CREATE TABLE pack_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        # Local on-device private notes table (empty on export; populated by Android/Termux user)
        dst.execute(
            """
            CREATE VIRTUAL TABLE private_mobile_fts
            USING fts5(note_id UNINDEXED, created_ts UNINDEXED, lens UNINDEXED, text, meta_json UNINDEXED, tokenize='unicode61');
            """
        )

        query = f"SELECT sector, ledger_idx, text, meta_json FROM memory_fts WHERE {where_sql}"
        cur = src.execute(query, where_params)

        sector_totals: Dict[str, int] = {}
        total_rows = 0
        while True:
            rows = cur.fetchmany(batch_size)
            if not rows:
                break
            dst.executemany(
                "INSERT INTO memory_fts (sector, ledger_idx, text, meta_json) VALUES (?, ?, ?, ?)",
                rows,
            )
            for sec, _, _, _ in rows:
                sector_totals[sec] = sector_totals.get(sec, 0) + 1
            total_rows += len(rows)

        for sec, cnt in sector_totals.items():
            dst.execute(
                "INSERT INTO sector_counts (sector, indexed_count) VALUES (?, ?)",
                (sec, cnt),
            )

        dst.execute("INSERT INTO pack_metadata (key, value) VALUES (?, ?)", ("pack_name", pack_name))
        dst.execute("INSERT INTO pack_metadata (key, value) VALUES (?, ?)", ("schema_version", "lumos_pocket_fts5_v1"))
        dst.execute("INSERT INTO pack_metadata (key, value) VALUES (?, ?)", ("exported_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        dst.execute("INSERT INTO pack_metadata (key, value) VALUES (?, ?)", ("total_rows", str(total_rows)))
        dst.commit()

        # Optimize FTS5 b-tree and VACUUM for compact mobile storage
        dst.execute("INSERT INTO memory_fts(memory_fts) VALUES('optimize');")
        dst.commit()
        dst.execute("VACUUM;")
        dst.commit()
    finally:
        src.close()
        dst.close()

    size_bytes = dst_db.stat().st_size
    sha256_hex = _sha256_file(dst_db)
    dt = round(time.perf_counter() - t0, 2)
    return {
        "pack_name": pack_name,
        "file": dst_db.name,
        "rows": total_rows,
        "sector_counts": sector_totals,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "sha256": sha256_hex,
        "export_sec": dt,
    }


def _bundle_nodes_and_ephemeris(root_dir: Path, out_dir: Path) -> List[Dict[str, Any]]:
    """Copies condensed node cheat sheets, registry JSON, and Regulus ephemeris anchors into out_dir."""
    bundled: List[Dict[str, Any]] = []
    nodes_src = root_dir / "nodes"
    nodes_dst = out_dir / "nodes"

    if nodes_src.exists():
        sheets_src = nodes_src / "cheat_sheets"
        if sheets_src.exists():
            sheets_dst = nodes_dst / "cheat_sheets"
            sheets_dst.mkdir(parents=True, exist_ok=True)
            for md in sorted(sheets_src.glob("*.md")):
                target = sheets_dst / md.name
                shutil.copy2(md, target)
                bundled.append({
                    "file": f"nodes/cheat_sheets/{md.name}",
                    "size_bytes": target.stat().st_size,
                    "sha256": _sha256_file(target),
                })

        reg_src = nodes_src / "awen_nodes_registry.json"
        if reg_src.exists():
            nodes_dst.mkdir(parents=True, exist_ok=True)
            reg_dst = nodes_dst / "awen_nodes_registry.json"
            shutil.copy2(reg_src, reg_dst)
            bundled.append({
                "file": "nodes/awen_nodes_registry.json",
                "size_bytes": reg_dst.stat().st_size,
                "sha256": _sha256_file(reg_dst),
            })

    eph_dst = out_dir / "regulus_ephemeris_anchors.json"
    eph_dst.write_text(json.dumps(REGULUS_EMPIRICAL_ANCHORS, indent=2, ensure_ascii=False), encoding="utf-8")
    bundled.append({
        "file": eph_dst.name,
        "size_bytes": eph_dst.stat().st_size,
        "sha256": _sha256_file(eph_dst),
    })
    return bundled


def export_mobile_packs(
    src_db: Path,
    out_dir: Path,
    mode: str = "all",
    include_private: bool = False,
    include_library: bool = False,
    bundle_nodes: bool = True,
    sync_fts: bool = False,
    root_dir: Path = ROOT_DIR,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    sync_report: Dict[str, int] = {}
    if sync_fts:
        sync_report = _sync_desktop_fts_if_requested(root_dir, src_db)

    if not src_db.exists():
        raise FileNotFoundError(f"Source FTS5 database not found: {src_db}")

    modes = ["pdfs", "knowledge", "personal"] if mode == "all" else [mode]
    packs: List[Dict[str, Any]] = []

    for m in modes:
        if m == "pdfs":
            info = _export_single_pack(
                src_db=src_db,
                dst_db=out_dir / "monographs_fts5.sqlite",
                pack_name="monographs_pdfs",
                where_sql="sector = 'knowledge' AND (meta_json LIKE '%monograph_pdf%' OR meta_json LIKE '%.pdf%')",
                where_params=(),
            )
            packs.append(info)
        elif m == "knowledge":
            info = _export_single_pack(
                src_db=src_db,
                dst_db=out_dir / "knowledge_fts5.sqlite",
                pack_name="knowledge_bank",
                where_sql="sector = 'knowledge'",
                where_params=(),
            )
            packs.append(info)
        elif m == "library":
            info = _export_single_pack(
                src_db=src_db,
                dst_db=out_dir / "library_fts5.sqlite",
                pack_name="library_archive",
                where_sql="sector = 'library'",
                where_params=(),
            )
            packs.append(info)
        elif m == "personal":
            sectors = ["shared", "knowledge"]
            if include_private:
                sectors.append("private")
            if include_library:
                sectors.append("library")
            placeholders = ", ".join(f"'{s}'" for s in sectors)
            where_sql = f"sector IN ({placeholders})"
            info = _export_single_pack(
                src_db=src_db,
                dst_db=out_dir / "personal_full_fts5.sqlite",
                pack_name="personal_full_vault",
                where_sql=where_sql,
                where_params=(),
            )
            packs.append(info)
        else:
            raise ValueError(f"Unsupported mode: {m}")

    bundled_assets: List[Dict[str, Any]] = []
    if bundle_nodes:
        bundled_assets = _bundle_nodes_and_ephemeris(root_dir, out_dir)

    # Compute SPCS SHA-256 Merkle Root over every exported artifact's (file:sha256)
    leaf_records: List[str] = []
    for p in packs:
        leaf_records.append(f"{p['file']}:{p['sha256']}")
    for a in bundled_assets:
        leaf_records.append(f"{a['file']}:{a['sha256']}")
    leaf_records.sort()
    spcs = SPCSMerkleAccumulator([rec.encode("utf-8") for rec in leaf_records])

    manifest = {
        "format": "lumos_pocket_mobile_pack_v1",
        "exported_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sync_fts_added": sync_report,
        "packs": packs,
        "bundled_assets": bundled_assets,
        "spcs_merkle_root": spcs.root,
        "spcs_leaf_count": len(leaf_records),
        "spcs_leaves": leaf_records,
    }
    manifest_path = out_dir / "mobile_pack_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Export portable SQLite FTS5 packs for Lumos Pocket (Android / Termux).")
    parser.add_argument("--mode", choices=["pdfs", "knowledge", "personal", "library", "all"], default="all", help="Which pack(s) to export.")
    parser.add_argument("--src", type=str, default="", help="Path to source fts5_index.sqlite (defaults to Harness memory_data/fts5_index.sqlite).")
    parser.add_argument("--out", type=str, required=True, help="Output directory for exported mobile packs.")
    parser.add_argument("--sync-fts", action="store_true", help="Sync desktop JSONL ledgers into FTS5 before exporting.")
    parser.add_argument("--include-private", action="store_true", help="Include desktop private sector in personal pack.")
    parser.add_argument("--include-library", action="store_true", help="Include desktop library sector (359k+ chunks) in personal pack.")
    parser.add_argument("--no-nodes", action="store_true", help="Skip bundling nodes/ cheat sheets and registry.")
    args = parser.parse_args()

    cfg = HarnessConfig.load()
    src_db = Path(args.src) if args.src else (cfg.resolve_path("memory_dir") / "fts5_index.sqlite")
    out_dir = Path(args.out)

    manifest = export_mobile_packs(
        src_db=src_db,
        out_dir=out_dir,
        mode=args.mode,
        include_private=args.include_private,
        include_library=args.include_library,
        bundle_nodes=not args.no_nodes,
        sync_fts=args.sync_fts,
    )
    print(json.dumps({
        "status": "OK",
        "out_dir": str(out_dir),
        "spcs_merkle_root": manifest["spcs_merkle_root"],
        "packs": [{k: p[k] for k in ("pack_name", "file", "rows", "size_mb", "export_sec")} for p in manifest["packs"]],
        "bundled_assets_count": len(manifest["bundled_assets"]),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
