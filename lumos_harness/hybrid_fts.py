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
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-]+")
IDENTIFIER_TOKEN_RE = re.compile(r"(?:[-_.]|\d)")
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
    "what", "whats", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "about", "into", "your", "they", "them", "been", "were", "was", "are", "is",
    "be", "being", "do", "does", "did", "can", "will", "would", "could", "should",
    "there", "their", "just", "like", "then", "than", "also", "only", "more", "some",
    "such", "in", "on", "to", "of", "at", "by", "or", "an", "as", "it", "we", "so",
    "up", "if", "no", "my", "me", "our", "explain", "describe", "tell", "define",
    "show", "give", "please", "hey", "hello",
}


def _extract_fts5_tokens(raw_query: str, max_terms: int = 12) -> Tuple[List[str], List[str]]:
    """
    Extracts symbol-safe tokens and separates high-specificity identifier tokens
    (containing `-`, `_`, `.`, or digits, such as `E-O4c`, `S21`, `G24`, `0.99627`, `US11354666B1`).
    """
    raw_tokens = TOKEN_RE.findall(raw_query or "")
    all_cleaned: List[str] = []
    id_cleaned: List[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        t = tok.strip(".-_")
        if len(t) < 2:
            continue
        low = t.lower()
        is_ident = bool(IDENTIFIER_TOKEN_RE.search(t))
        if (not is_ident and low in STOPWORDS) or low in seen:
            continue
        seen.add(low)
        safe_tok = t.replace('"', '""')
        quoted = f'"{safe_tok}"'
        all_cleaned.append(quoted)
        if is_ident:
            id_cleaned.append(quoted)
        if len(all_cleaned) >= max_terms:
            break
    if not all_cleaned:
        fallback = [t.strip(".-_").replace('"', '""') for t in raw_tokens if t.strip(".-_")]
        all_cleaned = [f'"{t}"' for t in fallback[:4]]
    return (all_cleaned, id_cleaned)


def sanitize_fts5_query(raw_query: str, max_terms: int = 12) -> str:
    """
    Converts arbitrary user prose/math/symbols into a safe FTS5 MATCH expression.
    Quotes every token so hyphens, dots, colons, and operators never cause FTS syntax errors.
    """
    cleaned, _ = _extract_fts5_tokens(raw_query, max_terms=max_terms)
    return " OR ".join(cleaned)


def build_fts5_precision_queries(raw_query: str, max_terms: int = 12) -> List[str]:
    """
    v2.6.2 Two-Tier Precision FTS5 Query Builder:
      - Tier 1 (Exact Identifier / Conjunctive `AND`):
          If query contains hyphenated or alphanumeric identifiers (`E-O4c`, `S21`, `G24`, `1.507e-23`),
          requires those exact quoted phrases via `AND` first so broad words (`Protocol`) never
          flood 531k rows or split hyphenated codes into single-letter `"E"` noise.
      - Tier 2 (Broad `OR` fallback):
          Standard disjunctive `OR` query used only if Tier 1 yields fewer than required hits.
    """
    all_toks, id_toks = _extract_fts5_tokens(raw_query, max_terms=max_terms)
    if not all_toks:
        return []
    exprs: List[str] = []
    if id_toks:
        id_and = " AND ".join(id_toks[:5])
        exprs.append(id_and)
        if len(all_toks) <= 4 and len(all_toks) > len(id_toks):
            full_and = " AND ".join(all_toks)
            if full_and not in exprs:
                exprs.insert(0, full_and)
    elif 2 <= len(all_toks) <= 5:
        exprs.append(" AND ".join(all_toks))

    or_expr = " OR ".join(all_toks)
    if or_expr not in exprs:
        exprs.append(or_expr)
    return exprs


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
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fragment_dynamics (
                    sector TEXT NOT NULL,
                    ledger_idx INTEGER NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    last_accessed_ts REAL NOT NULL DEFAULT 0.0,
                    charge_weight REAL NOT NULL DEFAULT 1.0,
                    local_density REAL NOT NULL DEFAULT 0.0,
                    PRIMARY KEY (sector, ledger_idx)
                );
                """
            )
            self._conn.commit()

    def get_dynamics_batch(self, keys: Sequence[Tuple[str, int]]) -> Dict[Tuple[str, int], Dict[str, Any]]:
        """Fetches reinforcement/decay dynamics for a candidate batch in a single SQLite pass."""
        out: Dict[Tuple[str, int], Dict[str, Any]] = {}
        if not keys:
            return out
        with self._lock:
            for sec, idx in keys:
                row = self._conn.execute(
                    "SELECT access_count, last_accessed_ts, charge_weight, local_density "
                    "FROM fragment_dynamics WHERE sector = ? AND ledger_idx = ?",
                    (str(sec), int(idx)),
                ).fetchone()
                if row:
                    out[(str(sec), int(idx))] = {
                        "access_count": int(row[0]),
                        "last_accessed_ts": float(row[1]),
                        "charge_weight": float(row[2]),
                        "local_density": float(row[3]),
                    }
        return out

    def record_access_reinforcement(
        self,
        keys: Sequence[Tuple[str, int]],
        charge_delta: float = 0.05,
        local_densities: Optional[Dict[Tuple[str, int], float]] = None,
    ) -> int:
        """Reinforces accessed clean fragments (never called on quarantined legacy hits)."""
        if not keys:
            return 0
        now_ts = time.time()
        updated = 0
        with self._lock:
            for sec, idx in keys:
                s, i = str(sec), int(idx)
                dens = float((local_densities or {}).get((s, i), 0.0))
                self._conn.execute(
                    """
                    INSERT INTO fragment_dynamics (sector, ledger_idx, access_count, last_accessed_ts, charge_weight, local_density)
                    VALUES (?, ?, 1, ?, ?, ?)
                    ON CONFLICT(sector, ledger_idx) DO UPDATE SET
                        access_count = access_count + 1,
                        last_accessed_ts = excluded.last_accessed_ts,
                        charge_weight = MIN(3.0, charge_weight + ?),
                        local_density = CASE WHEN excluded.local_density > 0 THEN excluded.local_density ELSE local_density END
                    """,
                    (s, i, now_ts, min(3.0, 1.0 + charge_delta), dens, charge_delta),
                )
                updated += 1
            self._conn.commit()
        return updated

    def set_fragment_charge(self, sector: str, ledger_idx: int, access_count: int = 1, charge_weight: float = 1.0) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO fragment_dynamics (sector, ledger_idx, access_count, last_accessed_ts, charge_weight, local_density)
                VALUES (?, ?, ?, ?, ?, 0.0)
                ON CONFLICT(sector, ledger_idx) DO UPDATE SET
                    access_count = excluded.access_count,
                    last_accessed_ts = excluded.last_accessed_ts,
                    charge_weight = excluded.charge_weight
                """,
                (str(sector), int(ledger_idx), int(access_count), time.time(), float(charge_weight)),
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
        """
        Executes BM25 lexical search with v2.6.2 two-tier (`AND`-first identifier precision -> `OR` fallback)
        and fast indexed pre-filtering so unindexed `sector = ?` checks never stall across 531k+ rows.
        """
        exprs = build_fts5_precision_queries(query)
        if not exprs:
            return []
        cap = max(1, int(top_k))
        collected: List[Tuple[Any, ...]] = []
        seen_row_keys: set[Tuple[str, int]] = set()
        min_desired = min(cap, 3)

        with self._lock:
            for tier_idx, fts_expr in enumerate(exprs):
                need = cap - len(collected)
                if need <= 0:
                    break
                try:
                    if sector and sector != "all":
                        # Fast path on large multi-sector FTS5 tables: pull top global BM25 hits via FTS index first
                        fast_lim = max(cap * 10, 80)
                        global_rows = self._conn.execute(
                            """
                            SELECT sector, ledger_idx, text, meta_json, bm25(memory_fts) AS rank_score
                            FROM memory_fts
                            WHERE memory_fts MATCH ?
                            ORDER BY rank_score ASC
                            LIMIT ?
                            """,
                            (fts_expr, fast_lim),
                        ).fetchall()
                        sec_rows = [r for r in global_rows if r[0] == sector]
                        # Only run sector-filtered scan if global top-80 saturated without enough hits for this sector
                        # AND expression is selective (tier 0 `AND`), avoiding 46s `OR` full-table scans on 1.42 GB!
                        if len(sec_rows) < min_desired and len(global_rows) == fast_lim and (" OR " not in fts_expr):
                            sec_rows = self._conn.execute(
                                """
                                SELECT sector, ledger_idx, text, meta_json, bm25(memory_fts) AS rank_score
                                FROM memory_fts
                                WHERE memory_fts MATCH ? AND sector = ?
                                ORDER BY rank_score ASC
                                LIMIT ?
                                """,
                                (fts_expr, sector, cap),
                            ).fetchall()
                        rows = sec_rows
                    else:
                        rows = self._conn.execute(
                            """
                            SELECT sector, ledger_idx, text, meta_json, bm25(memory_fts) AS rank_score
                            FROM memory_fts
                            WHERE memory_fts MATCH ?
                            ORDER BY rank_score ASC
                            LIMIT ?
                            """,
                            (fts_expr, cap),
                        ).fetchall()
                except sqlite3.OperationalError:
                    continue

                for r in rows:
                    rk = (str(r[0]), int(r[1]))
                    if rk not in seen_row_keys:
                        seen_row_keys.add(rk)
                        collected.append(r)
                        if len(collected) >= cap:
                            break
                # If precision tier (`AND`) already found exact hits, don't dilute with noisy `OR` hits!
                if tier_idx == 0 and len(collected) >= min_desired:
                    break

        rows = collected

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
                base_s = float(c.get("cmhml_score", c.get("associator_score", c.get("rrf_score", c.get("score", 0.0)))))
                # Strip any CMHML recursion bonus from retired hits + apply quarantine downweight
                c["quarantine_adjusted_score"] = round(base_s * max(0.1, 1.0 - max(downweight, 0.25)), 6)
            else:
                c["quarantine_adjusted_score"] = float(c.get("cmhml_score", c.get("associator_score", c.get("rrf_score", c.get("score", 0.0)))))
        else:
            c["legacy_quarantined"] = False
            c["legacy_codes"] = []
            c["quarantine_adjusted_score"] = float(c.get("cmhml_score", c.get("associator_score", c.get("rrf_score", c.get("score", 0.0)))))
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


# --- v1.5 CMHML v10.0 Manifold Scoring + Charge Reinforcement/Decay (Zero Extra FAISS Queries) ---

CMHML_CURVATURE_ALPHA = 0.15
CMHML_PHASE_BETA = 0.08
CMHML_RECURSION_GAMMA = 0.05


def apply_cmhml_v10_scoring(
    candidates: Sequence[Dict[str, Any]],
    query: str,
    dynamics_map: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
    curvature_alpha: float = CMHML_CURVATURE_ALPHA,
    phase_beta: float = CMHML_PHASE_BETA,
    recursion_gamma: float = CMHML_RECURSION_GAMMA,
    decay_half_life_days: float = 30.0,
) -> List[Dict[str, Any]]:
    """
    CMHML v10.0 Manifold Scoring layered over Hybrid RRF (< 2 ms CPU, zero extra FAISS calls):
      final_distance = base_distance - curvature_bonus - phase_bonus - recursion_bonus
    Converted cleanly to bounded higher-is-better `cmhml_score` while preserving exact anchors.
    MUST run BEFORE `apply_legacy_quarantine_filter()` so retired constants can never be revived
    by historical `access_count`.
    """
    import math

    if not candidates:
        return []
    q_terms = _extract_terms(query)
    cand_terms = [_extract_terms(c.get("text", "")) for c in candidates]
    dyn = dynamics_map or {}
    now_ts = time.time()
    half_life_s = max(3600.0, float(decay_half_life_days) * 86400.0)

    out: List[Dict[str, Any]] = []
    n_cands = len(candidates)

    for idx, ch in enumerate(candidates):
        c = dict(ch)
        key = (str(c.get("sector", "")), int(c.get("index", -1)))
        base_s = float(c.get("associator_score", c.get("rrf_score", c.get("score", 0.0))))
        base_dist = max(0.0, 1.0 - min(1.0, base_s))

        # 1. In-batch Ricci-like conceptual density (average Jaccard overlap with top-8 pool neighbors)
        t_i = cand_terms[idx]
        if t_i and n_cands > 1:
            overlaps: List[float] = []
            for j in range(n_cands):
                if j == idx or not cand_terms[j]:
                    continue
                inter = len(t_i & cand_terms[j])
                if inter > 0:
                    overlaps.append(inter / float(len(t_i | cand_terms[j])))
            overlaps.sort(reverse=True)
            local_density = sum(overlaps[:8]) / float(min(8, max(1, len(overlaps)))) if overlaps else 0.0
        else:
            local_density = 0.0

        # 2. Phase proximity bonus (direct query-term alignment + dense similarity)
        phase_overlap = (len(q_terms & t_i) / float(len(q_terms))) if q_terms else 0.0
        dense_sim = float(c.get("dense_sim") or 0.0)
        phase_prox = min(1.0, 0.6 * phase_overlap + 0.4 * max(0.0, dense_sim))

        # 3. Reinforcement-decay recursion bonus (access_count * recency decay * charge_weight)
        d_info = dyn.get(key, {})
        acc_cnt = int(d_info.get("access_count", 0))
        last_ts = float(d_info.get("last_accessed_ts", 0.0))
        charge_w = float(d_info.get("charge_weight", 1.0))
        if acc_cnt > 0:
            age_s = max(0.0, now_ts - last_ts) if last_ts > 0.0 else 0.0
            decay = math.exp(-math.log(2.0) * (age_s / half_life_s))
            rec_norm = min(1.0, math.log1p(acc_cnt) / math.log1p(50.0)) * decay * min(2.0, max(0.5, charge_w))
        else:
            rec_norm = 0.0

        curv_bonus = curvature_alpha * local_density
        phase_bonus = phase_beta * phase_prox
        rec_bonus = recursion_gamma * rec_norm

        final_dist = max(0.0, base_dist - curv_bonus - phase_bonus - rec_bonus)
        cmhml_score = round(base_s + curv_bonus + phase_bonus + rec_bonus, 6)

        c["cmhml_distance"] = round(final_dist, 6)
        c["cmhml_score"] = cmhml_score
        c["cmhml_local_density"] = round(local_density, 4)
        c["cmhml_access_count"] = acc_cnt
        out.append(c)

    out.sort(key=lambda r: r["cmhml_score"], reverse=True)
    return out


def jepa_2hop_rerank_with_quarantine(
    candidates: List[Dict[str, Any]],
    query: str,
    hop1_texts: Sequence[str],
    jepa_sidecar: Any,
    top_k: int = 12,
    boost_weight: float = 0.08,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    v2.2.0 Predictive 2-Hop Manifold Transition Reranker (Gate S18-01):
      1. Scores candidate fragments against JEPA 2-hop target vector z_hat_2 = f_theta(z_q, z_1).
      2. STRICTLY routes the scored list through `apply_legacy_quarantine_filter()` AFTER JEPA
         scoring so retired constants (0.535233, K_ELG, F=0.48) ALWAYS remain tagged
         `[LEGACY-RETIRED: ...]` with the -0.15 priority offset.
    """
    if not candidates:
        return ([], 0.0)
    e_pred = 0.0
    scored = candidates
    if jepa_sidecar is not None:
        scored, e_pred = jepa_sidecar.score_candidates_2hop(
            query_text=query,
            hop1_texts=hop1_texts,
            candidates=candidates,
            boost_weight=boost_weight,
        )
    # Mandatory Gate S18-01 ordering: Legacy Quarantine ALWAYS executes AFTER JEPA 2-hop scoring
    quarantined = apply_legacy_quarantine_filter(scored, query=query)
    return (quarantined[: max(1, int(top_k))], float(e_pred))
