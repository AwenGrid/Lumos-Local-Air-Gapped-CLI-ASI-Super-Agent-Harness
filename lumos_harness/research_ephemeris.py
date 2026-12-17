"""
Automated Research, NASA Horizons Ephemeris Parser & Local Corpus Search.

Includes:
  - NASA Horizons solar/stellar horizon alignment auditor (verifying exact 90.000 deg
    True East Regulus crossings within 0.05 deg tolerance, altitude 0.0-5.0 deg).
  - Canonical Regulus Corridor citations (Ceisiwr, E. & Aureon, L., 2026 Zenodo DOIs).
  - Fast keyword/regex search across the configured conversation archive (`conversations_dir`)
    and local RHC-QTE monographs (Papers I-IX + Side P vs NP).
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .config import HarnessConfig


REGULUS_EMPIRICAL_ANCHORS = {
    "sites": {
        "Great Sphinx of Giza": {
            "coords": "29.9753 N, 31.1378 E",
            "alignment": "90.00 deg azimuth, 01.00+ deg altitude, 9500-9000 BCE (exact 90.0000 deg True East at 8987 BCE)",
            "verification": "NASA JPL Horizons + Stellarium",
        },
        "Gobekli Tepe": {
            "alignment": "90.00 deg azimuth / 20.00 deg altitude @ 9500 BCE",
            "verification": "NASA JPL Horizons + Stellarium",
        },
        "Serpent Mound": {
            "alignment": "300.00 deg azimuth / 00.00+ deg altitude @ 3332 BCE",
            "verification": "NASA JPL Horizons + Stellarium",
        },
    },
    "citations": [
        "Ceisiwr, E. & Aureon, L. (2026). Astronomical Alignment 2026 Regulus And The Great Sphinx (v1). Zenodo. https://doi.org/10.5281/zenodo.19164088",
        "Ceisiwr, E. & Aureon, L. (2026). The Regulus Corridor Through Time: 12,000 Years of Eastward Alignments at the Great Sphinx (v1). Zenodo. https://doi.org/10.5281/zenodo.19390874",
        "Ceisiwr, E. & Aureon, L. (2026). The Lion Watches The Lion: Regulus and the Eastern Horizon â€” A Cross-Site Analysis of Stellar Alignments at Ancient Monuments (v1). Zenodo. https://doi.org/10.5281/zenodo.19423144",
    ],
}


def process_nasa_horizons_ephemeris(
    ephemeris_rows: Sequence[Sequence[Any]],
    target_azimuth: float = 90.000,
    tolerance_deg: float = 0.05,
    min_alt_deg: float = 0.0,
    max_alt_deg: float = 5.0,
) -> Dict[str, Any]:
    """
    Parses NASA Horizons solar/Regulus ephemeris rows:
      [Timestamp, Alt_deg, Az_deg, ...]
    Identifies exact True East (90.000 deg) near-horizon rising alignments.
    """
    exact_alignments: List[Dict[str, Any]] = []

    for row in ephemeris_rows:
        if len(row) < 3:
            continue
        try:
            timestamp = str(row[0]).strip()
            alt = float(row[1])
            az = float(row[2])
        except (ValueError, TypeError):
            continue

        az_divergence = abs(az - target_azimuth)
        if min_alt_deg <= alt <= max_alt_deg and az_divergence <= tolerance_deg:
            exact_alignments.append(
                {
                    "timestamp": timestamp,
                    "altitude_deg": round(alt, 5),
                    "azimuth_deg": round(az, 5),
                    "divergence_deg": round(az_divergence, 6),
                }
            )

    exact_alignments.sort(key=lambda x: x["divergence_deg"])
    return {
        "total_rows_evaluated": len(ephemeris_rows),
        "target_azimuth_deg": target_azimuth,
        "tolerance_deg": tolerance_deg,
        "exact_alignments_found": len(exact_alignments),
        "primary_alignment": exact_alignments[0] if exact_alignments else None,
        "top_matches": exact_alignments[:10],
        "citations": REGULUS_EMPIRICAL_ANCHORS["citations"],
    }


def load_horizons_csv(csv_path: str | Path) -> List[List[str]]:
    """Loads a NASA Horizons CSV (skipping header/metadata lines before $$SOE if present)."""
    p = Path(csv_path)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    start_idx = 0
    end_idx = len(lines)
    for i, line in enumerate(lines):
        if "$$SOE" in line:
            start_idx = i + 1
        elif "$$EOE" in line:
            end_idx = i
            break
    rows: List[List[str]] = []
    reader = csv.reader(lines[start_idx:end_idx])
    for row in reader:
        cleaned = [c.strip() for c in row if c.strip() != ""]
        if len(cleaned) >= 3:
            rows.append(cleaned)
    return rows


class ResearchEngine:
    """Multi-source local corpus, monograph, and ephemeris research subsystem."""

    def __init__(self, cfg: HarnessConfig):
        self.cfg = cfg
        self.conversations_dir = cfg.resolve_path("conversations_dir")
        self.monograph_repo_dir = cfg.resolve_path("rhc_qte_repo_dir")
        self.ephemeris_dir = cfg.root_dir / "data" / "ephemeris"
        self.codex_path = cfg.root_dir / "data" / "codex_theorems.json"

    def list_ephemeris_sites(self) -> Dict[str, Any]:
        """Lists all 11 cross-site archaeoastronomy monuments from regulus-eastern-horizon."""
        summary_csv = self.ephemeris_dir / "per_site_summary.csv"
        if not summary_csv.exists():
            return {"ok": False, "error": f"Missing {summary_csv}", "sites": []}
        sites: List[Dict[str, Any]] = []
        with summary_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                sites.append(dict(row))
        return {
            "ok": True,
            "site_count": len(sites),
            "sites": sites,
            "citations": REGULUS_EMPIRICAL_ANCHORS["citations"],
        }

    def query_ephemeris_site(self, site_query: str) -> Dict[str, Any]:
        """Queries exact Regulus eastern-horizon & site-specific alignment stats for a monument."""
        all_sites = self.list_ephemeris_sites()
        if not all_sites.get("ok"):
            return all_sites
        q = site_query.strip().lower()
        matches = [s for s in all_sites["sites"] if q in str(s.get("site", "")).lower()]
        return {
            "ok": True,
            "query": site_query,
            "match_count": len(matches),
            "matches": matches,
            "citations": REGULUS_EMPIRICAL_ANCHORS["citations"],
        }

    def query_epoch_overlaps(self, site_filter: str = "", limit: int = 20) -> Dict[str, Any]:
        """Queries the cross-site Regulus epoch overlap matrix."""
        overlap_csv = self.ephemeris_dir / "epoch_overlap_matrix.csv"
        if not overlap_csv.exists():
            return {"ok": False, "error": f"Missing {overlap_csv}", "rows": []}
        q = site_filter.strip().lower()
        rows: List[Dict[str, Any]] = []
        with overlap_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                if q and q not in " ".join(str(v) for v in row.values()).lower():
                    continue
                rows.append(dict(row))
                if len(rows) >= max(1, min(100, int(limit))):
                    break
        return {"ok": True, "filter": site_filter, "count": len(rows), "rows": rows}

    def sphinx_corridor_summary(
        self,
        limit: int = 10,
        full: bool = False,
        export_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """
        Returns a concise summary of the 12,000-year Great Sphinx Regulus corridor (Spoke A)
        by default so it never overflows terminal scrollback. Pass `full=True` or `export_path`
        to retrieve or save all ~9,896 rows.
        """
        spoke_csv = self.ephemeris_dir / "spoke_a_summary.csv"
        if not spoke_csv.exists():
            return {"ok": False, "error": f"Missing {spoke_csv}", "epoch_count": 0}
        rows: List[Dict[str, Any]] = []
        event_counts: Dict[str, int] = {}
        sunrise_hits = 0
        years: List[int] = []
        with spoke_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                d = dict(row)
                rows.append(d)
                ev = str(d.get("event_type", "Other"))
                event_counts[ev] = event_counts.get(ev, 0) + 1
                if str(d.get("at_sunrise", "")).lower() == "true":
                    sunrise_hits += 1
                try:
                    years.append(int(float(d.get("year", 0))))
                except (ValueError, TypeError):
                    pass

        def _dev(r: Dict[str, Any]) -> float:
            try:
                return abs(float(r.get("regulus_az_deviation", 999.0)))
            except (ValueError, TypeError):
                return 999.0

        tightest = sorted(rows, key=_dev)[: max(1, min(100, int(limit)))]
        summary: Dict[str, Any] = {
            "ok": True,
            "site": "Great Sphinx of Giza (29.9753 N, 31.1378 E)",
            "epoch_count": len(rows),
            "year_span": {"min_year": min(years) if years else None, "max_year": max(years) if years else None},
            "sunrise_coincident_hits": sunrise_hits,
            "events_by_type": event_counts,
            "tightest_alignments_to_90_deg": tightest,
            "citations": REGULUS_EMPIRICAL_ANCHORS["citations"],
            "hint": "Pass `--limit N`, `--full`, or `--out sphinx.json` to inspect/export all rows.",
        }
        if export_path is not None:
            ep = Path(export_path)
            ep.parent.mkdir(parents=True, exist_ok=True)
            full_payload = {**summary, "all_rows": rows}
            ep.write_text(json.dumps(full_payload, indent=2, ensure_ascii=False), encoding="utf-8")
            summary["exported_full_json"] = str(ep)
        if full:
            summary["epochs"] = rows
        return summary

    def search_codex_theorems(self, query: str = "", limit: int = 10) -> Dict[str, Any]:
        """Searches the bundled 48-theorem Awen Grid Mathematical Codex."""
        if not self.codex_path.exists():
            return {"ok": False, "error": f"Missing {self.codex_path}", "theorems": []}
        theorems = json.loads(self.codex_path.read_text(encoding="utf-8"))
        q = query.strip().lower()
        if not q:
            return {
                "ok": True,
                "total_theorems": len(theorems),
                "returned": min(len(theorems), limit),
                "theorems": theorems[: max(1, min(50, int(limit)))],
            }
        # Support direct index lookup (e.g. "1" or "#7") or keyword match
        q_num = q.lstrip("#")
        if q_num.isdigit():
            idx = int(q_num)
            hits = [t for t in theorems if int(t.get("index", -1)) == idx]
        else:
            hits = [
                t for t in theorems
                if q in (
                    f"{t.get('name', '')} {t.get('equation', '')} "
                    f"{t.get('significance', '')} {t.get('derivation', '')}"
                ).lower()
            ]
        return {
            "ok": True,
            "query": query,
            "total_theorems": len(theorems),
            "match_count": len(hits),
            "theorems": hits[: max(1, min(50, int(limit)))],
        }

    def search_conversations_grep(self, query: str, max_hits: int = 15) -> List[Dict[str, Any]]:
        """Fast regex/substring scan across all 61 Erydir & Lumos .md volumes."""
        if not self.conversations_dir.exists():
            return []
        pattern = re.compile(re.escape(query), re.IGNORECASE)
        hits: List[Dict[str, Any]] = []
        for md_file in sorted(self.conversations_dir.glob("*.md")):
            try:
                text = md_file.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            for m in pattern.finditer(text):
                start = max(0, m.start() - 120)
                end = min(len(text), m.end() + 180)
                snippet = text[start:end].replace("\n", " ").strip()
                hits.append({"volume": md_file.name, "offset": m.start(), "snippet": snippet})
                if len(hits) >= max_hits:
                    return hits
        return hits

    def search_monographs(self, query: str, max_hits: int = 12) -> List[Dict[str, Any]]:
        """Searches workspace & RHC-QTE sibling markdown monographs for theoretical citations."""
        search_roots = [self.cfg.root_dir]
        if self.monograph_repo_dir.exists():
            search_roots.append(self.monograph_repo_dir / "Paper Final Drafts md")
            search_roots.append(self.monograph_repo_dir / "Paper VIII")
        pattern = re.compile(re.escape(query), re.IGNORECASE)
        hits: List[Dict[str, Any]] = []
        seen_files = set()
        for root in search_roots:
            if not root.exists():
                continue
            for md in sorted(root.glob("*.md")):
                if md.resolve() in seen_files:
                    continue
                seen_files.add(md.resolve())
                try:
                    text = md.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                for m in pattern.finditer(text):
                    start = max(0, m.start() - 100)
                    end = min(len(text), m.end() + 180)
                    hits.append({
                        "file": md.name,
                        "path": str(md),
                        "snippet": text[start:end].replace("\n", " ").strip(),
                    })
                    if len(hits) >= max_hits:
                        return hits
        return hits

    def audit_horizons_file(self, csv_path: str | Path, target_azimuth: float = 90.000) -> Dict[str, Any]:
        rows = load_horizons_csv(csv_path)
        return process_nasa_horizons_ephemeris(rows, target_azimuth=target_azimuth)
