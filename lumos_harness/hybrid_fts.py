"""
hybrid_fts.py — SQLite FTS5 (BM25) Side-Index & Reciprocal Rank Fusion (RRF) Engine (v1.1).

Pairs zero-RAM-overhead lexical BM25 retrieval with the 16-bit FAISS dense vector store:
  - Captures exact tokens dense embeddings miss: DreamID hashes, patent IDs (US11354666B1),
    DOIs, coordinates (90.00 deg), exact function/kernel names, and transliterations.
  - Symbol-safe FTS5 query sanitizer prevents SQLite syntax errors on math/punctuation.
  - Incremental sync directly from JSONL ledgers (zero re-embedding required).
  - Reciprocal Rank Fusion (RRF, k=60) merges dense FAISS + lexical BM25 candidates cleanly.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-]+")
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "what", "when",
    "where", "which", "about", "into", "your", "they", "them", "been", "were",
    "would", "could", "should", "there", "their", "just", "like", "then", "than",
}


def sanitize_fts5_query(raw_query: str, max_terms: int = 12) -> str:
    """
    Converts arbitrary user prose/math/symbols into a safe FTS5 MATCH expression.
    Quotes every token so hyphens, dots, colons, and operators never cause FTS syntax errors.
    """
    raw_tokens = TOKEN_RE.findall(raw_query or "")
    cleaned: List[str] = []
    seen = set()
    for tok in raw_tokens:
        t = tok.strip(".-_")
        if len(t) < 2:
            continue
        low = t.lower()
        if low in STOPWORDS or low in seen:
            continue
        seen.add(low)
        # Escape any stray double quotes (TOKEN_RE already excludes them)
        safe_tok = t.replace('"', '""')
        cleaned.append(f'"{safe_tok}"')
        if len(cleaned) >= max_terms:
            break
    if not cleaned:
        # Fallback to any 1-char+ alphanumeric token if all were stopwords
        fallback = [t.strip(".-_") for t in raw_tokens if t.strip(".-_")]
        cleaned = [f'"{t}"' for t in fallback[:4]]
    return " OR ".join(cleaned)


class SQLiteFTS5Index:
    """Thread-safe SQLite FTS5 BM25 side-index synchronized with RHF Memory Core JSONL ledgers."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts
                USING fts5(sector UNINDEXED, ledger_idx UNINDEXED, text, meta_json UNINDEXED, tokenize='unicode61');
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sector_counts (
                    sector TEXT PRIMARY KEY,
                    indexed_count INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def sector_count(self, sector: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT indexed_count FROM sector_counts WHERE sector = ?", (sector,)
            ).fetchone()
            return int(row[0]) if row else 0

    def sync_sector(self, sector: str, entries: Sequence[Dict[str, Any]], batch_size: int = 2000) -> int:
        """Incrementally indexes any new ledger entries into SQLite FTS5."""
        with self._lock:
            cur_cnt = self.sector_count(sector)
            total = len(entries)
            if cur_cnt == total:
                return 0
            if cur_cnt > total:
                # Ledger truncated/rebuilt -> reset this sector cleanly
                self._conn.execute("DELETE FROM memory_fts WHERE sector = ?", (sector,))
                cur_cnt = 0

            added = 0
            for start in range(cur_cnt, total, batch_size):
                end = min(total, start + batch_size)
                rows = [
                    (
                        sector,
                        idx,
                        entries[idx].get("text", ""),
                        json.dumps(entries[idx].get("metadata", {}), ensure_ascii=False),
                    )
                    for idx in range(start, end)
                ]
                self._conn.executemany(
                    "INSERT INTO memory_fts (sector, ledger_idx, text, meta_json) VALUES (?, ?, ?, ?)",
                    rows,
                )
                added += len(rows)
            self._conn.execute(
                "INSERT INTO sector_counts (sector, indexed_count) VALUES (?, ?) "
                "ON CONFLICT(sector) DO UPDATE SET indexed_count = excluded.indexed_count",
                (sector, total),
            )
            self._conn.commit()
            return added

    def append_one(self, sector: str, ledger_idx: int, text: str, metadata: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO memory_fts (sector, ledger_idx, text, meta_json) VALUES (?, ?, ?, ?)",
                (sector, ledger_idx, text, json.dumps(metadata, ensure_ascii=False)),
            )
            self._conn.execute(
                "INSERT INTO sector_counts (sector, indexed_count) VALUES (?, ?) "
                "ON CONFLICT(sector) DO UPDATE SET indexed_count = MAX(indexed_count, excluded.indexed_count)",
                (sector, ledger_idx + 1),
            )
            self._conn.commit()

    def search_bm25(self, query: str, sector: Optional[str] = None, top_k: int = 15) -> List[Dict[str, Any]]:
        """Executes BM25 lexical search with symbol-safe FTS5 query sanitization."""
        fts_expr = sanitize_fts5_query(query)
        if not fts_expr:
            return []
        with self._lock:
            try:
                if sector and sector != "all":
                    rows = self._conn.execute(
                        """
                        SELECT sector, ledger_idx, text, meta_json, bm25(memory_fts) AS rank_score
                        FROM memory_fts
                        WHERE memory_fts MATCH ? AND sector = ?
                        ORDER BY rank_score ASC
                        LIMIT ?
                        """,
                        (fts_expr, sector, top_k),
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        """
                        SELECT sector, ledger_idx, text, meta_json, bm25(memory_fts) AS rank_score
                        FROM memory_fts
                        WHERE memory_fts MATCH ?
                        ORDER BY rank_score ASC
                        LIMIT ?
                        """,
                        (fts_expr, top_k),
                    ).fetchall()
            except sqlite3.OperationalError:
                return []

        results: List[Dict[str, Any]] = []
        for sec, lidx, txt, mjson, rscore in rows:
            try:
                meta = json.loads(mjson) if mjson else {}
            except Exception:
                meta = {}
            # SQLite bm25() is more negative for stronger matches; convert to positive relevance
            bm25_pos = round(1.0 / (1.0 + max(0.0, float(rscore) + 20.0) * 0.05), 6) if rscore is not None else 0.5
            results.append({
                "sector": sec,
                "index": int(lidx),
                "score": bm25_pos,
                "bm25_raw": float(rscore) if rscore is not None else 0.0,
                "text": txt,
                "metadata": meta,
            })
        return results

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT sector, indexed_count FROM sector_counts").fetchall()
            counts = {r[0]: int(r[1]) for r in rows}
            size_mb = round(self.db_path.stat().st_size / (1024 * 1024), 2) if self.db_path.exists() else 0.0
            return {"db_path": str(self.db_path), "size_mb": size_mb, "sector_counts": counts}


def rrf_fuse(
    dense_hits: Sequence[Dict[str, Any]],
    lexical_hits: Sequence[Dict[str, Any]],
    top_k: int = 6,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    lexical_weight: float = 1.0,
) -> List[Dict[str, Any]]:
    """
    Reciprocal Rank Fusion (RRF):
      RRF(d) = dense_weight / (k + rank_dense(d)) + lexical_weight / (k + rank_bm25(d))
    """
    fused: Dict[Tuple[str, int], Dict[str, Any]] = {}

    for rank, item in enumerate(dense_hits, 1):
        key = (str(item.get("sector", "")), int(item.get("index", -1)))
        entry = fused.setdefault(
            key,
            {
                "sector": item.get("sector", ""),
                "index": int(item.get("index", -1)),
                "text": item.get("text", ""),
                "metadata": item.get("metadata", {}),
                "rrf_score": 0.0,
                "dense_sim": None,
                "bm25_raw": None,
                "match_mode": "",
            },
        )
        entry["rrf_score"] += dense_weight / float(rrf_k + rank)
        entry["dense_sim"] = float(item.get("score", 0.0))

    for rank, item in enumerate(lexical_hits, 1):
        key = (str(item.get("sector", "")), int(item.get("index", -1)))
        entry = fused.setdefault(
            key,
            {
                "sector": item.get("sector", ""),
                "index": int(item.get("index", -1)),
                "text": item.get("text", ""),
                "metadata": item.get("metadata", {}),
                "rrf_score": 0.0,
                "dense_sim": None,
                "bm25_raw": None,
                "match_mode": "",
            },
        )
        entry["rrf_score"] += lexical_weight / float(rrf_k + rank)
        entry["bm25_raw"] = float(item.get("bm25_raw", 0.0))

    out: List[Dict[str, Any]] = []
    for entry in fused.values():
        has_d = entry["dense_sim"] is not None
        has_l = entry["bm25_raw"] is not None
        entry["match_mode"] = "hybrid" if (has_d and has_l) else ("semantic" if has_d else "lexical")
        # Normalize primary `score` to display cleanly (prefer dense_sim boosted by RRF or scaled RRF)
        entry["score"] = round(entry["rrf_score"] * (rrf_k + 1), 4)
        out.append(entry)

    out.sort(key=lambda r: (r["rrf_score"], r["dense_sim"] or 0.0), reverse=True)
    return out[:top_k]


EXACT_ANCHOR_RE = re.compile(
    r"\b(?:US\d{6,}[A-Z]\d?|10\.\d{4,}/[^\s]+|[0-9a-f]{10,}|90\.00\d*)\b",
    re.IGNORECASE,
)


def _extract_terms(text: str) -> set[str]:
    terms = set()
    for tok in TOKEN_RE.findall((text or "").lower()):
        t = tok.strip(".-_")
        if len(t) >= 3 and t not in STOPWORDS:
            terms.add(t)
    return terms


def rerank_associator_coherence(
    candidates: Sequence[Dict[str, Any]],
    query: str,
    node_bias_terms: Sequence[str] = (),
    cross_bank_terms: Sequence[str] = (),
    top_k: int = 6,
    max_boost: float = 0.20,
    max_penalty: float = 0.12,
) -> List[Dict[str, Any]]:
    """
    v1.2 Three-Way Associator Coherence Reranker (CPU-only, < 5 ms):
    Scores candidates across the coherence triad:
      Leg 1: Query intent token overlap
      Leg 2: Active node lens `symbolic_bias` terms
      Leg 3: Cross-bank (`shared` <-> `knowledge`) bridging terminology

    Bounds adjustment strictly to [-max_penalty, +max_boost] and exempts exact
    lexical anchors (patent IDs, DOIs, DreamID hex sigils, 90.00 coordinates)
    from drift attenuation so single-bank exact identifiers are never buried.
    """
    if not candidates:
        return []

    q_terms = _extract_terms(query)
    bias_set = {t.lower().strip() for t in node_bias_terms if len(t.strip()) >= 3}
    cross_set = {t.lower().strip() for t in cross_bank_terms if len(t.strip()) >= 3}
    query_anchors = {m.group(0).lower() for m in EXACT_ANCHOR_RE.finditer(query or "")}

    reranked: List[Dict[str, Any]] = []
    for item in candidates:
        c = dict(item)
        txt = c.get("text", "")
        txt_low = txt.lower()
        t_terms = _extract_terms(txt)

        # Leg 1: Query coverage
        leg_q = len(q_terms & t_terms) / max(1, len(q_terms)) if q_terms else 0.0
        # Leg 2: Node lens bias alignment
        leg_bias = (
            min(1.0, sum(1 for b in bias_set if b in txt_low) / max(1.0, min(4.0, float(len(bias_set)))))
            if bias_set
            else 0.0
        )
        # Leg 3: Cross-bank coherence
        leg_cross = (
            min(1.0, len(cross_set & t_terms) / max(1.0, min(5.0, float(len(cross_set)))))
            if cross_set
            else 0.0
        )

        legs_active = sum(1 for v in (leg_q, leg_bias, leg_cross) if v >= 0.15)
        triad_coherence = (0.45 * leg_q) + (0.30 * leg_bias) + (0.25 * leg_cross)

        has_exact_anchor = bool(query_anchors and any(a in txt_low for a in query_anchors))
        is_strong_lexical = c.get("match_mode") in ("hybrid", "lexical") and has_exact_anchor

        if legs_active >= 2:
            # Triadic alignment boost
            delta = min(max_boost, max_boost * triad_coherence)
        elif legs_active == 0 and not is_strong_lexical:
            # Isolated drift attenuation (exempting exact lexical anchors)
            delta = -max_penalty
        else:
            delta = 0.0 if is_strong_lexical else (0.04 * triad_coherence)

        base_rrf = float(c.get("rrf_score", c.get("score", 0.0)))
        adj_score = base_rrf * (1.0 + delta)
        c["associator_coherence"] = round(triad_coherence, 4)
        c["associator_delta"] = round(delta, 4)
        c["associator_legs"] = legs_active
        c["exact_anchor_protected"] = has_exact_anchor
        c["associator_score"] = round(adj_score, 6)
        reranked.append(c)

    reranked.sort(key=lambda r: (r["associator_score"], r.get("dense_sim") or 0.0), reverse=True)
    return reranked[:top_k]


# --- v1.3 Legacy-Deprecation Quarantine Filter & Loose-Coupled c_1 Probe Mode ---

LEGACY_RETIRED_PATTERNS: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    (
        "retired_lion_05352",
        re.compile(r"\b0\.5352\d*\b|\b0\.536\b(?=\s*(?:spiral|lion|rate|const))", re.IGNORECASE),
        "L=0.535233/0.536 superseded by scale-invariant L=0.99627 (Digital Collider §6.5)",
    ),
    (
        "retired_k_elg",
        re.compile(r"\bK_?ELG\b|9\.880?\s*[×x\*]?\s*10\^?-?22|9\.880?e-22", re.IGNORECASE),
        "K_ELG (9.880e-22) retired as QHS v2.0 input label (Digital Collider falsifiability audit)",
    ),
    (
        "retired_ubbm_1147",
        re.compile(r"\b1147\s*:\s*1\b|shannon[\s\-]+bypass|\bUBBM\b.{0,40}\b(?:85|90|95)\s*%", re.IGNORECASE),
        "1147:1 / Shannon-bypass UBBM retired; real Phase 5 Delta codec achieves -30% to -37% on correlated telemetry",
    ),
    (
        "retired_f_048_peak",
        re.compile(r"\bF\s*=\s*0\.4800\d*\b|spontaneous\s+resonance\s+peak\s+at\s+F\s*=\s*0\.48", re.IGNORECASE),
        "F=0.48 spontaneous peak not reproduced on blind sweep; Paper VIII unitary lock uses eta=1.00 (eta=0.96 is drag)",
    ),
)

HISTORICAL_QUERY_RE = re.compile(
    r"\b(?:retired|legacy|deprecated|falsified|historical|0\.5352|k_?elg|1147:1|ubbm|0\.48)\b",
    re.IGNORECASE,
)


def detect_legacy_retired_hits(text: str) -> List[Tuple[str, str]]:
    """Returns list of (code, reason) for any retired legacy constant found in `text`."""
    found: List[Tuple[str, str]] = []
    for code, pat, reason in LEGACY_RETIRED_PATTERNS:
        if pat.search(text or ""):
            found.append((code, reason))
    return found


def apply_legacy_quarantine_filter(
    chunks: Sequence[Dict[str, Any]],
    query: str = "",
    downweight: float = 0.15,
) -> List[Dict[str, Any]]:
    """
    v1.3 Non-Destructive Post-Retrieval Legacy Quarantine Filter:
      - Never deletes or mutates stored JSONL/SQLite rows.
      - Prepends `[LEGACY-RETIRED: ...]` tag onto the injected copy of any chunk referencing
        retired constants (0.535233, K_ELG, 1147:1 UBBM, F=0.48 spontaneous peak).
      - Applies a modest `-downweight` score offset unless the user's query explicitly asks
        about retired/historical constants (in which case the warning tag stays visible without penalty).
    """
    explicit_historical = bool(HISTORICAL_QUERY_RE.search(query or ""))
    out: List[Dict[str, Any]] = []
    for item in chunks:
        c = dict(item)
        txt = c.get("text", "")
        hits = detect_legacy_retired_hits(txt)
        if hits:
            reasons = "; ".join(r for _, r in hits[:2])
            tag = f"[LEGACY-RETIRED: {reasons}] "
            if not txt.startswith("[LEGACY-RETIRED:"):
                c["text"] = tag + txt
            c["legacy_quarantined"] = True
            c["legacy_codes"] = [code for code, _ in hits]
            if not explicit_historical:
                base_s = float(c.get("associator_score", c.get("rrf_score", c.get("score", 0.0))))
                c["quarantine_adjusted_score"] = round(base_s * max(0.1, 1.0 - downweight), 6)
            else:
                c["quarantine_adjusted_score"] = float(c.get("associator_score", c.get("rrf_score", c.get("score", 0.0))))
        else:
            c["legacy_quarantined"] = False
            c["legacy_codes"] = []
            c["quarantine_adjusted_score"] = float(c.get("associator_score", c.get("rrf_score", c.get("score", 0.0))))
        out.append(c)

    if not explicit_historical:
        out.sort(key=lambda r: r["quarantine_adjusted_score"], reverse=True)
    return out


def build_c1_probe_manifest(
    chunks: Sequence[Dict[str, Any]],
    max_total_chars: int = 2700,
    lead_chars: int = 140,
) -> Dict[str, Any]:
    """
    v1.3 Loose-Coupled c_1 Probe Mode (Tesla Colorado Springs Notes, Dec 2, 1899, p. 308):
    Compresses up to 12 retrieved `[S1..S12]` chunks into a lightweight Probe Manifest
    (< ~700 tokens / <= 2,400 chars) preserving `[S_i]` IDs, exact lexical anchors
    (DOIs, patent IDs, DreamIDs, coordinates), legacy tags, and a 1-2 sentence lead.
    """
    lines: List[str] = []
    total_chars = 0
    for idx, ch in enumerate(chunks[:12], 1):
        txt = (ch.get("text") or "").replace("\n", " ").strip()
        anchors = sorted({m.group(0) for m in EXACT_ANCHOR_RE.finditer(txt)})[:3]
        anchor_str = f" anchors={','.join(anchors)}" if anchors else ""
        sec = ch.get("sector", "mem")
        lead = txt[:lead_chars]
        line = f"[S{idx}] ({sec}{anchor_str}): {lead}"
        if total_chars + len(line) > max_total_chars and lines:
            break
        lines.append(line)
        total_chars += len(line) + 1

    manifest_text = "\n".join(lines)
    est_tokens = max(1, len(manifest_text) // 4)
    return {
        "probe_count": len(lines),
        "chars": len(manifest_text),
        "estimated_tokens": est_tokens,
        "manifest_text": manifest_text,
    }


def expand_cited_probe_chunks(
    reply_text: str,
    chunks: Sequence[Dict[str, Any]],
    max_expand: int = 3,
    chunk_chars: int = 900,
) -> List[Dict[str, Any]]:
    """Stage 2 (On-Demand Deep Tap): Expands only the `[S_i]` chunks cited in a draft reply."""
    cited_nums: List[int] = []
    for m in re.finditer(r"\[S(\d{1,2})\]", reply_text or ""):
        n = int(m.group(1))
        if 1 <= n <= len(chunks) and n not in cited_nums:
            cited_nums.append(n)
        if len(cited_nums) >= max_expand:
            break
    expanded: List[Dict[str, Any]] = []
    for n in cited_nums:
        ch = dict(chunks[n - 1])
        ch["citation_id"] = f"S{n}"
        ch["expanded_text"] = (ch.get("text") or "")[:chunk_chars]
        expanded.append(ch)
    return expanded
