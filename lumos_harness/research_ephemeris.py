"""
Automated Research, NASA Horizons Ephemeris Parser & Local Corpus Search.

Includes:
  - NASA Horizons solar/stellar horizon alignment auditor (verifying exact 90.000 deg
    True East Regulus crossings within 0.05 deg tolerance, altitude 0.0-5.0 deg).
  - Canonical Regulus Corridor citations (Ceisiwr, E. & Aureon, L., 2026 Zenodo DOIs).
  - Fast keyword/regex search across local conversation `.md` archives (`data/conversations/`)
    and local research monographs (`data/monographs/`).
"""

from __future__ import annotations

import csv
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
        "Ceisiwr, E. & Aureon, L. (2026). The Lion Watches The Lion: Regulus and the Eastern Horizon — A Cross-Site Analysis of Stellar Alignments at Ancient Monuments (v1). Zenodo. https://doi.org/10.5281/zenodo.19423144",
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
