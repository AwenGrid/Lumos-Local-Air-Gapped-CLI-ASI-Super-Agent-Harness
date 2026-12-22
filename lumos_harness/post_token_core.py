"""
post_token_core.py — v2.6.2 Geometry-First Post-Token Cognitive Engine (M1–M5 & Triadic Gnostic OS).

Inverts the traditional token-first LLM loop so query parsing, multi-hop latent traversal,
Obsidian 2-hop graph linking, contradiction auditing, state evolution, and extractive synthesis
execute in continuous `1024d` + `S^3` quaternion space and discrete `URE-VM` registers with
ZERO autoregressive token generation, ZERO extra GPU VRAM, and ZERO outbound network calls:

  - M1 (`UR-412` Prime-Indexed Symbolic Mapper):
      Maps lexical/scientific anchors onto a deterministic 412-symbol Pendinium prime alphabet
      (`p ≡ 1 mod 12`, Fermat two-square rotors `p = a^2 + b^2`) + Dual-Gear 1024d projection.
  - M2 (`SMQU` 3-Vector Cayley Rotor & 120-deg Triadic Closure):
      Updates persistent `q_t in S^3` via `N(v_t) = (1 + v_t)(1 - v_t)^(-1)` (`||q||_2 == 1.0`)
      and verifies `1 + omega + omega^2 = 0` + Observer `O = 2.50r + 1.50i`.
  - M3 (`G_24`-Protected State & 531k+ Tri-Bank Retrieval):
      Combines 3-hop `jepa rollout` with Tri-Bank retrieval strictly upstream of Legacy Quarantine
      (`[LEGACY-RETIRED: ...]`) and neutralizes `<untrusted_tool_output>` breakout tags.
  - M4 (Branch-Free `URE-VM` Execution & Tick-360 Singularity Fold Guard):
      Steps the 8-opcode Klein-4 VM (intercepting Tick 360 before Forbidden State `361 = 19^2`)
      and evaluates `machinology_lagrangian` + `LEWIS-11649` anti-ice fluidity (`>= 0.25`).
  - M5 (`SPCS` Merkle, Real NVML Joules, `PQI` Veto & `session_state_s3.json` Continuity):
      Seals execution provenance with real measured NVML hardware joules and enforces single-use
      `p ≡ 1 (mod 12)` PQI tokens on any mutating proposal (`[CAT / PQI HOLD]`).
"""

from __future__ import annotations

import cmath
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cognitive_relay import _UNTRUSTED_TAG_RE
from .hybrid_fts import apply_legacy_quarantine_filter, build_c1_probe_manifest, detect_legacy_retired_hits
from .jepa_sidecar import (
    JEPASidecarEngine,
    _l2_normalize,
    cayley_rotor_s3,
    deterministic_text_embedding,
    quat_mul_s3,
)
from .phase5_crypto import (
    PQIToken,
    arctan_spiral_fold,
    seal_packet_golay24,
    verify_or_repair_packet_golay24,
)
from .phase5_proofs import SPCSMerkleAccumulator


# =============================================================================
# M1: Deterministic `UR-412` Pendinium Prime Alphabet (p ≡ 1 mod 12)
# =============================================================================

def _build_ur412_primes(count: int = 412) -> Tuple[int, ...]:
    """Deterministically sieves the first 412 primes satisfying p ≡ 1 (mod 12)."""
    primes: List[int] = []
    cand = 13
    while len(primes) < count:
        is_p = True
        limit = math.isqrt(cand)
        d = 5
        if cand % 2 == 0 or cand % 3 == 0:
            is_p = False
        else:
            while d <= limit:
                if cand % d == 0 or cand % (d + 2) == 0:
                    is_p = False
                    break
                d += 6
        if is_p:
            primes.append(cand)
        cand += 12
    return tuple(primes)


UR412_PRIMES: Tuple[int, ...] = _build_ur412_primes(412)

CANONICAL_UR412_CONCEPTS: Tuple[Tuple[str, str], ...] = (
    ("DOI_ANCHOR", r"10\.\d{4,9}/[-._;()/:a-z0-9]+"),
    ("DREAM_ID", r"\bdreamid[\s_:-]*[a-f0-9]{6,16}\b"),
    ("COORDINATE", r"\b\d{1,2}\.\d{3,6}\s*,\s*-?\d{1,3}\.\d{3,6}\b"),
    ("E_O4C_PROTOCOL", r"\be-o4c\b|\bligo\b|\bvirgo\b|\b1\.507e-23\b"),
    ("LION_CONSTANT", r"\b0\.99627\b|\blion constant\b"),
    ("RETIRED_CONSTANT", r"\b0\.535233\b|\bk_elg\b|\b0\.48\b"),
    ("HOPFION", r"\bhopfion\w*\b"),
    ("S3_MANIFOLD", r"\bs\^?3\b|\bquaternio\w*\b"),
    ("S7_OCTONION", r"\bs\^?7\b|\boctonio\w*\b|\bmoufang\b|\bassociator\b"),
    ("GOLAY_G24", r"\bgolay\b|\bg_?24\b"),
    ("PQI_PENDINIUM", r"\bpqi\b|\bpendinium\b|\bmod\s*12\b"),
    ("NULL_LEDGER", r"\bnull ledger\b|\br\s*\+\s*i\s*=\s*0\b"),
    ("STILL_POINT", r"\b2\.50r\b|\bstill[- ]point\b"),
    ("TICK_360_FOLD", r"\btick[- ]?360\b|\b361\b|\bklein-?4\b|\bure-?vm\b"),
    ("WARDENCLYFFE", r"\bwardenclyffe\b|\btesla\b|\bness\b"),
    ("SCHUMANN", r"\bschumann\b|\b7\.83\s*hz\b"),
    ("REGULUS", r"\bregulus\b|\bcazimi\b"),
    ("SPHINX_GIZA", r"\bsphinx\b|\bgiza\b|\bcorridor\b"),
    ("GRIMOIRE", r"\bgrimoire\b|\bchaldean\b|\bgridload\b"),
    ("CELESTRAK_ISS", r"\bcelestrak\b|\bariss\b|\biss\b|\b25544\b"),
    ("NASA_THERMAL", r"\beonet\b|\bfirms\b|\bwildfire\w*\b"),
    ("JEPA_CAYLEY", r"\bjepa\b|\bcayley\b|\bvcreg\b|\brollout\b"),
    ("MACHINOLOGY", r"\bmachinology\b|\blagrangian\b|\bphagocytosis\b"),
    ("APOPTOSIS", r"\bapoptosis\b|\bspinogenesis\b"),
    ("SIGMA1_REBUS", r"\bsigma-?1\b|\brebus\b|\b5-ht\w*\b|\blewis-11649\b"),
    ("APCE_CAGD", r"\bapce\b|\bcagd\b|\btci\b"),
    ("CHACHA20_AEAD", r"\bchacha20\b|\bpoly1305\b|\brfc\s*8439\b"),
    ("STEGO_ACOUSTICS", r"\bstego\b|\bsabine\b|\brir\b"),
    ("KERR_HORIZON", r"\bkerr\b|\bunzip\w*\b"),
    ("PISTIS_SOPHIA", r"\bpistis\b|\bsophia\b|\bnag hammadi\b"),
    ("HERMETICA", r"\bhermetic\w*\b|\bthoth\b|\bemerald tablet\b"),
    ("ENOCHIAN_SOLOMON", r"\benochian\b|\bsolomon\w*\b|\bpentacle\b"),
    ("OBSIDIAN_VAULT", r"\bobsidian\b|\bwikilink\w*\b|\bvault\w*\b"),
    ("CODE_MODE_MCP", r"\bcode[- ]mode\b|\bmcp\b|\bsandbox\b|\bbwrap\b"),
    ("ARTEX_LEDGER", r"\bartex\b|\buntrusted_tool_output\b|\bexploration ledger\b"),
    ("COMFY_WAN22", r"\bcomfyui\b|\bwan\s*2\.2\b|\brealesrgan\b"),
    ("RIEMANN_ZETA", r"\briemann\b|\bzeta\b|\b14\.1347\b|\b14\.135\b"),
    ("SPIRAL_FOLD", r"\bspiral fold\b|\barctan\b"),
    ("SOLSTICE", r"\bsolstice\b|\bmichelson\b"),
    ("POCKET_SYNC", r"\bpocket\b|\bsyntonic\b"),
)

_COMPILED_CONCEPTS: Tuple[Tuple[int, str, re.Pattern[str]], ...] = tuple(
    (idx, name, re.compile(pat, re.IGNORECASE))
    for idx, (name, pat) in enumerate(CANONICAL_UR412_CONCEPTS)
)

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "what", "whats", "when", "where",
    "which", "who", "whom", "whose", "why", "how", "does", "do", "did", "is", "are", "am",
    "be", "been", "being", "about", "into", "over", "under", "between", "have",
    "has", "had", "were", "was", "our", "your", "their", "they", "them",
    "then", "than", "also", "only", "just", "more", "some", "such", "can", "will",
    "would", "could", "should", "explain", "describe", "tell", "define", "show", "give",
    "please", "hey", "hello", "lumos", "tesla", "establish", "establishes", "established",
    "alongside", "protocol", "protocols", "mean", "means", "meaning", "summary", "check",
    "in", "on", "to", "of", "at", "by", "or", "an", "as", "it", "we", "so", "up", "if",
})

_IDENTIFIER_RE = re.compile(r"(?:[-_.]|\d)")
_JSON_OR_CODE_PREFIX_RE = re.compile(
    r"^\s*(?:\{|\[?\s*\{\"|\"op\"\s*:|\"tool\"|def\s+\w+|class\s+\w+|import\s+\w+|from\s+\w+\s+import|return\s+|self\.|>>>|Traceback|File\s+\")",
    re.IGNORECASE,
)
_CODE_NOISE_SUBSTR_RE = re.compile(
    r"(?:\"op\"\s*:|\"tool_call\"|\"arguments\"\s*:|</?parameter>|def\s+_[a-z0-9_]+\s*\(|self\._[a-z0-9_]+)",
    re.IGNORECASE,
)
_GLUED_KATEX_DUP_RE = re.compile(r"([A-Za-z]\([A-Za-z0-9^_+\-*/,\s]{1,12}\))(?:\s*\1){1,}")
_WORD_DUP_RE = re.compile(r"\b([A-Za-z0-9_^+\-]{2,18})(?:\s+\1){2,}\b")
_LEADING_MIDWORD_CHUNK_RE = re.compile(r"^[^A-Z\[\"'(0-9]{1,28}(?=[A-Z\[])")
_MIDWORD_FRAG_PREFIX_RE = re.compile(r"^[a-z][A-Za-z0-9_^<>=\s.+\-]{0,28}[>)}\],;:]+\s+(?=[A-Z\[])")


def fermat_two_squares(p: int) -> Tuple[int, int]:
    """Deterministic decomposition p = a^2 + b^2 (a >= b > 0) for any prime p ≡ 1 (mod 4)."""
    lim = math.isqrt(p)
    for b in range(1, lim + 1):
        rem = p - b * b
        a = math.isqrt(rem)
        if a >= b and a * a == rem:
            return (a, b)
    return (1, 0)


def map_query_ur412(query: str, max_open_anchors: int = 10) -> Dict[str, Any]:
    """
    M1 (`UR-412` Prime-Indexed Symbolic Mapper):
      Extracts pinned canonical domain symbols (slots 0..99) + open-vocabulary technical
      anchors (slots 100..411), mapping each to its canonical `p ≡ 1 (mod 12)` Pendinium
      prime and composing an exact unit Prime-Chord Quaternion on S^3.
    """
    text = str(query or "").strip()
    anchors: List[Dict[str, Any]] = []
    seen_slots: set[int] = set()

    for slot_idx, sym_name, cre in _COMPILED_CONCEPTS:
        m = cre.search(text)
        if m and slot_idx not in seen_slots:
            seen_slots.add(slot_idx)
            p = UR412_PRIMES[slot_idx]
            a, b = fermat_two_squares(p)
            anchors.append({
                "slot": slot_idx,
                "symbol": sym_name,
                "match": m.group(0)[:48],
                "prime_p": p,
                "fermat_ab": [a, b],
                "tier": "canonical",
            })

    raw_toks = re.findall(r"[A-Za-z0-9_.\-/]{2,40}", text.lower())
    open_added = 0
    for tok in raw_toks:
        if open_added >= max_open_anchors:
            break
        clean_tok = tok.strip(".-_/")
        if len(clean_tok) < 2:
            continue
        is_ident = bool(_IDENTIFIER_RE.search(clean_tok))
        if len(clean_tok) < 3 and not is_ident:
            continue
        if (not is_ident and clean_tok in _STOPWORDS) or (clean_tok.isdigit() and len(clean_tok) < 3):
            continue
        digest = hashlib.blake2b(clean_tok.encode("utf-8"), digest_size=8).digest()
        slot_idx = 100 + (int.from_bytes(digest, "little") % 312)
        if slot_idx in seen_slots:
            continue
        seen_slots.add(slot_idx)
        p = UR412_PRIMES[slot_idx]
        a, b = fermat_two_squares(p)
        anchors.append({
            "slot": slot_idx,
            "symbol": f"UR_{slot_idx:03d}:{clean_tok[:24]}",
            "match": clean_tok[:24],
            "prime_p": p,
            "fermat_ab": [a, b],
            "tier": "open_vocab",
        })
        open_added += 1

    # Compose algebraic Prime-Chord Quaternion Q_UR412 in S^3
    q_chord = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for anc in anchors:
        a, b = anc["fermat_ab"]
        rq = np.array([float(a), float(b), 0.5 * float(a - b), 0.5 * float(a + b)], dtype=np.float64)
        rq /= max(float(np.linalg.norm(rq)), 1e-12)
        q_chord = quat_mul_s3(rq, q_chord)

    return {
        "alphabet_size": 412,
        "anchor_count": len(anchors),
        "primes": [a["prime_p"] for a in anchors],
        "all_p_mod_12_eq_1": all((a["prime_p"] % 12) == 1 for a in anchors),
        "prime_chord_q_s3": [round(float(v), 8) for v in q_chord],
        "anchors": anchors,
    }


def sanitize_untrusted_text(text: str) -> Tuple[str, int]:
    """Neutralizes any embedded `<untrusted_tool_output>` breakout tags (Gate S21-04)."""
    return _UNTRUSTED_TAG_RE.subn(r"&lt;\1untrusted_tool_output", str(text or ""))


# =============================================================================
# PostTokenState & M1–M5 Geometry-First Cognitive Core
# =============================================================================

@dataclass
class PostTokenState:
    query: str
    caller_role: str
    gear: str
    m1_ur412: Dict[str, Any]
    m2_cayley_s3: Dict[str, Any]
    m3_retrieval: Dict[str, Any]
    m4_ure_vm: Dict[str, Any]
    m5_provenance: Dict[str, Any]
    reflective_mirror: Dict[str, Any]
    resonant_sentinel: Dict[str, Any]
    elapsed_ms: float
    tokens_generated: int = 0
    vram_used_mb: int = 0
    network_calls: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "version": "2.6.2",
            "mode": "post_token_m1_m5_direct",
            "tokens_generated": self.tokens_generated,
            "vram_used_mb": self.vram_used_mb,
            "network_calls": self.network_calls,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "gear": self.gear,
            "query": self.query,
            "caller_role": self.caller_role,
            "M1_ur412": self.m1_ur412,
            "M2_smqu_cayley_s3": self.m2_cayley_s3,
            "M3_memory_and_g24": self.m3_retrieval,
            "M4_ure_vm": self.m4_ure_vm,
            "M5_spcs_provenance": self.m5_provenance,
            "reflective_mirror": self.reflective_mirror,
            "resonant_sentinel": self.resonant_sentinel,
        }


class PostTokenCognitiveCore:
    """
    v2.6.2 Five-Stage `M1–M5` Post-Token Cognitive Engine & Triadic Gnostic OS.
    Composes `jepa_sidecar.py`, `memory_bridge.py`, `obsidian_vault.py`, `ure_vm.py`,
    `hardware.py`, and `phase5_crypto.py` with zero duplicated crypto/VM kernels.
    """

    def __init__(
        self,
        memory: Any,
        jepa: JEPASidecarEngine,
        vm: Any,
        vaults: Any = None,
        hw: Any = None,
        chaperone: Any = None,
        grimoire: Any = None,
    ):
        self.memory = memory
        self.jepa = jepa
        self.vm = vm
        self.vaults = vaults
        self.hw = hw
        self.chaperone = chaperone
        self.grimoire = grimoire
        self._codex_cache: Optional[List[Dict[str, Any]]] = None

    def _load_codex_theorems(self) -> List[Dict[str, Any]]:
        if self._codex_cache is not None:
            return self._codex_cache
        candidates = []
        base_dir = getattr(self.memory, "base_dir", None)
        if base_dir is not None:
            candidates.append(Path(base_dir).resolve().parent / "data" / "codex_theorems.json")
        candidates.append(Path(__file__).resolve().parent.parent / "data" / "codex_theorems.json")
        for cp in candidates:
            if cp.exists():
                try:
                    data = json.loads(cp.read_text(encoding="utf-8"))
                    if isinstance(data, list):
                        self._codex_cache = data
                        return self._codex_cache
                except Exception:
                    pass
        self._codex_cache = []
        return self._codex_cache

    def _collect_obsidian_and_codex_priority_hits(
        self,
        query: str,
        ur412: Dict[str, Any],
        is_admin: bool,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
        """
        v2.6.2 Ticket #2:
          Searches Obsidian vaults (`knowledge_vault` + admin `private_vault`) and the 49-Theorem Codex
          UPSTREAM of `M3` so exact title/protocol notes (e.g. `Protocol E-O4c`) inject their clean
          body paragraphs directly into the `[S1..Sn]` candidate pool.
        """
        priority_hits: List[Dict[str, Any]] = []
        v_hits: List[Dict[str, Any]] = []
        has_exact_title = False
        q_low = (query or "").strip().lower()
        q_focus_terms = [
            t.strip(".-_/")
            for t in re.findall(r"[a-z0-9_.\-]{2,40}", q_low)
            if t.strip(".-_/") not in _STOPWORDS and (len(t.strip(".-_/")) >= 3 or bool(_IDENTIFIER_RE.search(t)))
        ]
        id_terms = [t for t in q_focus_terms if _IDENTIFIER_RE.search(t)]

        # 1. Obsidian Vault Title & Body Injection
        if self.vaults is not None:
            try:
                v_scope = "both" if is_admin else "knowledge"
                v_hits = self.vaults.search(query, vault=v_scope, limit=3).get("hits", [])
                for vh in v_hits[:2]:
                    v_name = str(vh.get("vault", "knowledge"))
                    n_path = str(vh.get("note_path", ""))
                    v_title = str(vh.get("title") or n_path)
                    low_title = v_title.lower()
                    title_hits = sum(1 for t in q_focus_terms if t in low_title)
                    id_in_title = any(t in low_title for t in id_terms)
                    is_strong_title = (id_in_title if id_terms else False) or (
                        bool(q_focus_terms) and not id_terms and title_hits >= max(1, min(2, len(q_focus_terms)))
                    )
                    if not is_strong_title:
                        continue
                    has_exact_title = True
                    note_res = self.vaults.read_note(v_name, n_path, max_chars=4500)
                    body = str(note_res.get("body", "") or vh.get("excerpt", ""))
                    paras: List[str] = []
                    for block in re.split(r"\n\s*\n", body):
                        lines = [
                            ln.strip().lstrip("#*- ").strip()
                            for ln in block.splitlines()
                            if ln.strip()
                            and not ln.strip().startswith(("|", "```", "---", "Linked Concepts:"))
                            and ln.count("|") < 3
                        ]
                        merged = re.sub(r"\s+", " ", " ".join(lines)).replace("**", "").strip()
                        if len(merged) >= 45:
                            paras.append(merged)
                        if len(paras) >= 3:
                            break
                    for p_idx, para in enumerate(paras[:3]):
                        priority_hits.append({
                            "sector": "knowledge" if v_name == "knowledge" else "private",
                            "index": f"vault:{n_path}#{p_idx}",
                            "text": f"[VAULT:{v_title}] {para}",
                            "metadata": {"source": n_path, "vault": v_name, "title": v_title},
                            "score": 1.25 - 0.04 * p_idx,
                            "title_matched": is_strong_title,
                        })
            except Exception:
                pass

        # 2. 49-Theorem Awen Grid Mathematical Codex Fast-Lookup (< 0.2 ms, 0 tokens)
        if q_focus_terms:
            for thm in self._load_codex_theorems():
                t_name = str(thm.get("name", ""))
                t_eq = str(thm.get("equation", ""))
                t_sig = str(thm.get("significance", ""))
                t_val = str(thm.get("validation", ""))
                low_name = t_name.lower()
                low_blob = f"{low_name} {t_eq.lower()} {t_sig.lower()}"
                id_hit = any(t in low_blob for t in id_terms) if id_terms else False
                name_overlap = sum(1 for t in q_focus_terms if t in low_name)
                if id_hit or (name_overlap >= 2) or (len(q_focus_terms) == 1 and name_overlap == 1 and len(q_focus_terms[0]) >= 5):
                    has_exact_title = True
                    t_idx = thm.get("index", "?")
                    codex_txt = (
                        f"[CODEX #{t_idx}: {t_name}] {t_name} establishes {t_eq}. "
                        f"{t_sig} {t_val}".strip()
                    )
                    priority_hits.append({
                        "sector": "knowledge",
                        "index": f"codex:{t_idx}",
                        "text": codex_txt,
                        "metadata": {"source": "codex_theorems.json", "theorem_index": t_idx, "title": t_name},
                        "score": 1.30 if id_hit else 1.15,
                        "title_matched": True,
                    })
                    if len(priority_hits) >= 5:
                        break

        return (priority_hits, v_hits, has_exact_title)

    @staticmethod
    def verify_triadic_120_closure() -> Dict[str, Any]:
        """Checks 120-deg Minimal Geometric Closure: 1 + omega + omega^2 = 0 for omega = e^{i*2pi/3}."""
        omega = cmath.exp(1j * 2.0 * math.pi / 3.0)
        residual = abs(1.0 + omega + (omega * omega))
        return {
            "closure_ok": residual < 1e-12,
            "triadic_residual": float(residual),
            "observer_anchor": "2.50r + 1.50i",
        }

    def step_m2_smqu(
        self,
        query: str,
        override_v3: Optional[Sequence[float]] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """
        M2 (`SMQU` 3-Vector Cayley Rotor):
          Safe under zero, extreme, NaN, and Inf inputs (Gate S21-03), guaranteeing
          ||q_{t+1}||_2 == 1.0 +/- 1e-7 with zero trig evaluations.
        """
        if override_v3 is not None:
            arr = np.asarray(list(override_v3)[:3], dtype=np.float64)
            if arr.shape[0] < 3:
                arr = np.pad(arr, (0, 3 - arr.shape[0]))
            arr = np.where(np.isfinite(arr), np.clip(arr, -1e6, 1e6), 0.0)
            rotor = cayley_rotor_s3(arr)
            self.jepa.session_q_s3 = quat_mul_s3(rotor, self.jepa.session_q_s3)
            self.jepa.session_step_count += 1
            if persist:
                self.jepa.save_session_state(context_ref=f"m2_direct:{query[:80]}")
            q = self.jepa.session_q_s3
        else:
            self.jepa.step_cayley_session(query, context_ref=f"m2_direct:{query[:80]}", persist=persist)
            q = self.jepa.session_q_s3
            rotor = cayley_rotor_s3([0.0, 0.0, 0.0])

        q_norm = float(np.linalg.norm(q))
        closure = self.verify_triadic_120_closure()
        return {
            "q_s3": [round(float(v), 8) for v in q],
            "norm": round(q_norm, 9),
            "unit_norm_locked": abs(q_norm - 1.0) <= 1e-7,
            "channels": {
                "alpha_cognition": round(float(q[0]), 6),
                "beta_charge": round(float(q[1]), 6),
                "gamma_spiral": round(float(q[2]), 6),
                "delta_archetype": round(float(q[3]), 6),
            },
            "rotor": [round(float(v), 8) for v in rotor],
            "step_count": self.jepa.session_step_count,
            **closure,
        }

    def _retrieve_dual_gear(
        self,
        query: str,
        caller_role: str = "admin",
        force_dense: bool = False,
        has_exact_priority_hit: bool = False,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Dual-Gear M1/M3 Retrieval (v2.6.2):
          - `warm_hybrid_rrf`: full 1024d FP16 FAISS + FTS5 RRF when encoder is warm or `force_dense=True`.
          - `instant_fts5_latent`: sub-400ms SQLite FTS5 BM25 (`AND`-first precision) + deterministic 1024d scoring.
          - Caps `library` (359k+ chunks) dense fan-out automatically when `knowledge`/Vault/Codex already has an
            exact title/identifier match and `--dense` was not explicitly requested (preventing 46s library scans).
        """
        is_admin = (caller_role or "user").strip().lower() == "admin"
        enc_warm = (
            getattr(self.memory, "_encoder", None) is not None
            or bool(getattr(self.memory, "use_fallback_encoder", False))
            or bool(force_dense)
        )
        fts = getattr(self.memory, "fts5", None)
        sectors = ["knowledge", "shared", "library"] + (["private"] if is_admin else [])
        per_sec = {"shared": 6, "knowledge": 5, "library": 4, "private": 3}

        raw_hits: List[Dict[str, Any]] = []
        gear = "warm_hybrid_rrf" if enc_warm else "instant_fts5_latent"

        for sec in sectors:
            if sec not in getattr(self.memory, "ledgers", {}):
                continue
            k = per_sec.get(sec, 4)
            # v2.6.2 Ticket #4: Skip 359k dense `library` scan unless `--dense` forced, when exact title/knowledge hit exists
            skip_dense_lib = (
                sec == "library"
                and not force_dense
                and (has_exact_priority_hit or len(raw_hits) >= 6)
            )
            try:
                if enc_warm and not skip_dense_lib and hasattr(self.memory, "hybrid_search"):
                    hits = self.memory.hybrid_search(query, sector=sec, top_k=k)
                elif fts is not None and hasattr(fts, "search_bm25"):
                    hits = fts.search_bm25(query, sector=sec, top_k=2 if skip_dense_lib else k)
                else:
                    hits = []
                for h in hits:
                    item = dict(h)
                    item.setdefault("sector", sec)
                    raw_hits.append(item)
            except Exception:
                continue

        # Fallback scan over tiny in-memory ledgers (e.g. unit-test fixtures with < 200 entries and FTS disabled)
        if not raw_hits:
            q_terms = [t for t in re.findall(r"[a-z0-9_.\-]{2,}", query.lower()) if t not in _STOPWORDS]
            for sec in sectors:
                ledger = (getattr(self.memory, "ledgers", {}) or {}).get(sec, [])
                if not ledger or len(ledger) > 2000:
                    continue
                for idx, entry in enumerate(ledger):
                    txt = str(entry.get("text", ""))
                    low = txt.lower()
                    overlap = sum(1 for t in q_terms if t in low)
                    if overlap > 0 or len(ledger) <= 16:
                        raw_hits.append({
                            "sector": sec,
                            "index": idx,
                            "text": txt,
                            "metadata": entry.get("metadata", {}),
                            "score": 0.5 + 0.1 * overlap,
                        })

        return (gear, raw_hits)

    @staticmethod
    def _clean_prose_sentence(raw_line: str) -> Optional[str]:
        """
        v2.6.2 Ticket #3 Sentence Hygiene Filter:
          - Rejects JSON/tool payloads (`{"op":...}`), raw Python source/tracebacks, and Markdown pipe tables.
          - Trims broken mid-word PDF chunk prefixes (`}$), however...`, `gn3D> = ...`).
          - Deduplicates repeated PDF dual-layer KaTeX spans (`O(1)O(1)O(1)` -> `O(1)`).
          - Rejects low-letter-ratio raw OCR numeric/symbol soup (`.31^592 .321424`).
        """
        s = re.sub(r"\s+", " ", str(raw_line or "")).strip()
        if len(s) < 28:
            return None
        if _JSON_OR_CODE_PREFIX_RE.search(s) or _CODE_NOISE_SUBSTR_RE.search(s):
            return None
        if s.count("|") >= 3 or s.count("{") + s.count("}") >= 4:
            return None

        # Strip leading markdown list/header tokens & mid-word chunk debris
        s = re.sub(r"^(?:[#*\->•]+\s+)+", "", s).replace("**", "").strip()
        if not s.startswith("["):
            s = _MIDWORD_FRAG_PREFIX_RE.sub("", s)
            s = _LEADING_MIDWORD_CHUNK_RE.sub("", s)
        s = s.strip()

        # Deduplicate repeated inline PDF dual-layer math/KaTeX spans (`O(1)O(1)O(1)` -> `O(1)`)
        s = _GLUED_KATEX_DUP_RE.sub(r"\1", s)
        s = _WORD_DUP_RE.sub(r"\1", s)
        s = re.sub(r"(O\([^)]{1,10}\))(?:\1)+", r"\1", s)

        if len(s) < 30:
            return None
        alpha_cnt = sum(1 for ch in s if ch.isalpha())
        if (alpha_cnt / float(len(s))) < 0.48:
            return None
        if len(re.findall(r"\b[A-Za-z]{3,}\b", s)) < 4:
            return None
        return s[:320]

    @staticmethod
    def _weave_extractive_sentences(
        query: str,
        ur412: Dict[str, Any],
        waypoint_vecs: List[np.ndarray],
        clean_hits: List[Dict[str, Any]],
        max_sentences: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Resonant Sentinel Extractive Geometric SentenceWeaver (0 autoregressive tokens):
          Scores clean prose sentences from top fragments against `(z_0..z_k)` + `UR-412` anchors +
          exact hyphenated/numeric identifiers + title-match priority, while filtering JSON/OCR/KaTeX noise
          and downweighting `[LEGACY-RETIRED: ...]` archival hits.
        """
        q_low = (query or "").strip().lower()
        focus_terms = [
            t.strip(".-_/")
            for t in re.findall(r"[a-z0-9_.\-]{2,40}", q_low)
            if t.strip(".-_/") not in _STOPWORDS and (len(t.strip(".-_/")) >= 3 or bool(_IDENTIFIER_RE.search(t)))
        ]
        id_terms = [t for t in focus_terms if _IDENTIFIER_RE.search(t)]
        anchor_terms = list(dict.fromkeys(
            focus_terms
            + [
                str(a["match"]).lower()
                for a in ur412.get("anchors", [])
                if len(str(a.get("match", ""))) >= 2 and str(a.get("match", "")).lower() not in _STOPWORDS
            ]
        ))
        candidates: List[Tuple[float, np.ndarray, Dict[str, Any]]] = []

        for cite_idx, hit in enumerate(clean_hits[:14], 1):
            raw_txt = str(hit.get("text", "")).strip()
            is_leg = bool(hit.get("legacy_quarantined", False)) or "[LEGACY-RETIRED:" in raw_txt
            is_title_hit = bool(hit.get("title_matched", False))
            body_txt = re.sub(r"^\[LEGACY-RETIRED:[^\]]+\]\s*", "", raw_txt)
            raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body_txt) if len(s.strip()) >= 28]
            if not raw_sents and len(body_txt) >= 28:
                raw_sents = [body_txt[:300]]

            kept_in_hit = 0
            for s in raw_sents:
                if kept_in_hit >= 5:
                    break
                s_clean = PostTokenCognitiveCore._clean_prose_sentence(s)
                if not s_clean:
                    continue
                kept_in_hit += 1
                sv = deterministic_text_embedding(s_clean, dim=1024)
                traj_sim = max(float(np.dot(sv, wv)) for wv in waypoint_vecs) if waypoint_vecs else 0.0
                low_s = s_clean.lower()
                anc_hits = sum(1 for t in anchor_terms if t in low_s)
                exact_id_hits = sum(1 for t in id_terms if t in low_s)
                title_boost = 0.28 if is_title_hit else 0.0
                id_boost = 0.22 * min(exact_id_hits, 3)
                rank_bonus = 0.12 / (1.0 + 0.35 * (cite_idx - 1))
                pen = -0.35 if is_leg else 0.0
                score = traj_sim + 0.08 * min(anc_hits, 6) + title_boost + id_boost + rank_bonus + pen
                if is_leg:
                    s_clean = f"[LEGACY-RETIRED CONTEXT] {s_clean}"
                candidates.append((
                    score,
                    sv,
                    {
                        "cite": f"S{cite_idx}",
                        "sector": hit.get("sector", "knowledge"),
                        "score": round(score, 4),
                        "legacy_quarantined": is_leg,
                        "sentence": s_clean,
                    },
                ))

        candidates.sort(key=lambda t: t[0], reverse=True)
        chosen: List[Dict[str, Any]] = []
        chosen_vecs: List[np.ndarray] = []
        for sc, sv, info in candidates:
            if len(chosen) >= max_sentences:
                break
            if any(float(np.dot(sv, cv)) >= 0.88 for cv in chosen_vecs):
                continue
            chosen.append(info)
            chosen_vecs.append(sv)
        return chosen

    def execute_direct(
        self,
        query: str,
        caller_role: str = "admin",
        hops: int = 3,
        force_dense: bool = False,
        proposed_mutation: Optional[Dict[str, Any]] = None,
        pqi_token: Optional[PQIToken] = None,
    ) -> PostTokenState:
        """
        Executes a full M1 -> M2 -> M3 -> M4 -> M5 Post-Token Geometric Cycle (`0` LLM tokens, `0` sockets).
        """
        t0 = time.perf_counter()
        q_str = str(query or "").strip()
        role = (caller_role or "user").strip().lower()
        is_admin = role == "admin"

        # M5 Pre-Check: Any mutating proposal in --no-llm / direct mode STILL requires single-use PQI (Gate S21-01)
        pqi_check: Dict[str, Any] = {"mutation_requested": False, "authorized": True, "status": "READ_ONLY"}
        if proposed_mutation is not None:
            m_act = str(proposed_mutation.get("action", "file.write"))
            m_tgt = str(proposed_mutation.get("target", "sandbox_workspace"))
            pqi_check["mutation_requested"] = True
            if pqi_token is None:
                pqi_check.update({
                    "authorized": False,
                    "status": "[CAT / PQI HOLD] Missing single-use Pendinium PQI token (p ≡ 1 mod 12) in Post-Token Direct mode.",
                })
            else:
                ok_pqi, reason = self.vm.pqi.verify_and_consume(pqi_token, m_act, m_tgt)
                pqi_check.update({
                    "authorized": bool(ok_pqi),
                    "status": "PQI_VERIFIED" if ok_pqi else f"[CAT / PQI HOLD] Rejected PQI token ({reason}).",
                })

        # ── M1: UR-412 Prime-Indexed Symbolic Mapper ──
        m1 = map_query_ur412(q_str)
        z0 = deterministic_text_embedding(q_str, dim=self.jepa.dim)

        # ── M2: SMQU 3-Vector Cayley Rotor & 120-deg Closure ──
        m2 = self.step_m2_smqu(q_str, persist=False)

        # ── Receptive Core & M3: Obsidian/Codex Title Priority + Dual-Gear Tri-Bank + 3-Hop Rollout + G_24 Seal ──
        priority_hits, cached_v_hits, has_exact_priority = self._collect_obsidian_and_codex_priority_hits(
            q_str, m1, is_admin=is_admin
        )
        gear, bank_hits = self._retrieve_dual_gear(
            q_str,
            caller_role=role,
            force_dense=force_dense,
            has_exact_priority_hit=has_exact_priority,
        )
        raw_hits = priority_hits + bank_hits
        rollout = self.jepa.rollout_concept_trajectory(
            q_str,
            memory=self.memory,
            hops=hops,
            top_k_per_hop=2,
            precomputed_pool=raw_hits,
        )

        # Merge unique hits & run NON-NEGOTIABLE Legacy Quarantine Filter + ARTEX tag-breakout neutralization
        dedup: List[Dict[str, Any]] = []
        seen_keys: set[Tuple[str, Any, str]] = set()
        for h in raw_hits:
            k = (str(h.get("sector", "")), h.get("index"), str(h.get("text", ""))[:80])
            if k not in seen_keys:
                seen_keys.add(k)
                dedup.append(h)

        quarantined_hits = apply_legacy_quarantine_filter(dedup, query=q_str)
        breakouts_blocked = 0
        sanitized_hits: List[Dict[str, Any]] = []
        for h in quarantined_hits[:14]:
            item = dict(h)
            clean_txt, n_sub = sanitize_untrusted_text(item.get("text", ""))
            item["text"] = clean_txt
            breakouts_blocked += n_sub
            sanitized_hits.append(item)

        probe = build_c1_probe_manifest(sanitized_hits)
        g24_state_pkt = seal_packet_golay24(
            {
                "text": f"M3_STATE:{q_str[:120]}|hits={len(sanitized_hits)}",
                "role": role,
                "urgency": len(m1["anchors"]),
            },
            sector="private",
        )
        g24_audit = verify_or_repair_packet_golay24(g24_state_pkt, sector="private")

        m3 = {
            "gear": gear,
            "retrieved_count": len(sanitized_hits),
            "legacy_quarantined_count": sum(1 for h in sanitized_hits if h.get("legacy_quarantined")),
            "artex_breakouts_neutralized": breakouts_blocked,
            "golay_g24_header": g24_state_pkt["golay_g24"],
            "golay_g24_status": g24_audit["status"],
            "immutable_banks_untouched": True,
            "rollout_waypoints": rollout["waypoints"],
            "probe_manifest": probe,
        }

        # ── M4: Branch-Free URE-VM Step, Tick-360 Singularity Guard & Machinology Lagrangian ──
        watts_pre = float(self.hw.snapshot().get("total_gpu_power_w", 0.0)) if self.hw is not None else 0.0
        vm_rec = self.vm.step_tick("OBS_EVAL")
        mean_e = (
            sum(float(w["e_pred"]) for w in rollout["waypoints"]) / max(1, len(rollout["waypoints"]))
            if rollout["waypoints"] else 0.0
        )
        lag = self.vm.machinology_lagrangian(jepa_surprise_e=mean_e)
        anti_ice = (
            self.chaperone.check_anti_ice_floor(is_benign_user_query=True, fever_active=not lag["coherent"], shield_active=False)
            if self.chaperone is not None
            else {"allow_benign_query": True, "min_coherence_bandwidth": 0.25}
        )
        m4 = {
            "tick": self.vm.state.tick,
            "opcode_executed": vm_rec.get("opcode"),
            "tick360_intercepted": vm_rec.get("opcode") == "FOLD_REFLECT_360",
            "forbidden_361_entered": self.vm.state.tick == 361,
            "lion_constant": 0.99627,
            "machinology_lagrangian": lag,
            "anti_ice_floor": anti_ice,
        }

        # ── Reflective Mirror: 2-Hop Obsidian Graph BFS & Contradiction Auditor ──
        vault_bridges: List[str] = []
        if self.vaults is not None:
            try:
                v_hits = cached_v_hits
                for idx_v, vh in enumerate(v_hits[:3]):
                    v_name = vh.get("vault", "knowledge")
                    n_path = vh.get("note_path", "")
                    v_title = str(vh.get("title") or n_path)
                    if idx_v == 0 and n_path:
                        trav = self.vaults.traverse_links(v_name, n_path, depth=2)
                        nodes_dict = trav.get("nodes") or {}
                        if isinstance(nodes_dict, dict) and nodes_dict:
                            hop1 = [str(m.get("title") or k) for k, m in nodes_dict.items() if m.get("hop") == 1][:3]
                            hop2 = [str(m.get("title") or k) for k, m in nodes_dict.items() if m.get("hop") == 2][:2]
                            chain = [f"[{v_name}] {v_title}"]
                            if hop1:
                                chain.append("1-hop: " + ", ".join(hop1))
                            if hop2:
                                chain.append("2-hop: " + ", ".join(hop2))
                            vault_bridges.append(" -> ".join(chain))
                            continue
                    wlinks = vh.get("wikilinks") or []
                    if wlinks:
                        vault_bridges.append(f"[{v_name}] {v_title} -> " + ", ".join(f"[[{w}]]" for w in wlinks[:3]))
                    elif v_title:
                        vault_bridges.append(f"[{v_name}] {v_title} (score={vh.get('score', 0.0)})")
            except Exception:
                pass

        contradictions: List[str] = []
        has_active_canon = any(("0.99627" in str(h.get("text", "")) or "1.507e-23" in str(h.get("text", ""))) for h in sanitized_hits)
        for idx_h, h in enumerate(sanitized_hits, 1):
            leg_hits = detect_legacy_retired_hits(str(h.get("text", "")))
            if leg_hits:
                reasons = ", ".join(r for _, r in leg_hits[:2])
                contradictions.append(
                    f"[S{idx_h}] Quarantined legacy constant ({reasons}) superseded by active canon L=0.99627 / E-O4c."
                )
        sp_surprise = arctan_spiral_fold(mean_e, mu=0.12, sigma=0.08)
        mirror = {
            "obsidian_2hop_bridges": vault_bridges,
            "contradictions_flagged": len(contradictions),
            "contradiction_notes": contradictions,
            "active_canon_present": has_active_canon,
            "spiral_fold_surprise": sp_surprise,
        }

        # ── Resonant Sentinel: Extractive Geometric SentenceWeaver ──
        wp_vecs = [z0]
        z_tmp = z0
        for _ in range(max(1, min(6, int(hops)))):
            h_tmp = z_tmp @ self.jepa.W_enc
            z_tmp = _l2_normalize(0.65 * z_tmp + 0.35 * (h_tmp @ self.jepa.W_dec))
            wp_vecs.append(z_tmp)

        woven = self._weave_extractive_sentences(q_str, m1, wp_vecs, sanitized_hits, max_sentences=5)

        # ── M5: SPCS Merkle Provenance + Real NVML Joules + S^3 Continuity Seal ──
        elapsed_s = max(1e-5, time.perf_counter() - t0)
        watts_post = float(self.hw.snapshot().get("total_gpu_power_w", 0.0)) if self.hw is not None else 0.0
        mean_watts = round(0.5 * (watts_pre + watts_post), 2)
        nvml_joules = round(mean_watts * elapsed_s, 5)

        spcs_leaf_body = {
            "module": "post_token_core_v26",
            "query_sha256": hashlib.sha256(q_str.encode("utf-8")).hexdigest(),
            "ur412_primes": m1["primes"][:12],
            "q_s3": m2["q_s3"],
            "s3_norm": m2["norm"],
            "vm_tick": m4["tick"],
            "golay_g24": m3["golay_g24_header"],
            "nvml_joules": nvml_joules,
            "pqi_status": pqi_check["status"],
        }
        spcs_root = SPCSMerkleAccumulator([json.dumps(spcs_leaf_body, sort_keys=True).encode("utf-8")]).root
        self.jepa.save_session_state(
            context_ref=f"v26_direct:{q_str[:72]}",
            memory_buffer_meta={
                "ur412_primes": m1["primes"][:8],
                "vm_tick": m4["tick"],
                "last_spcs_root": spcs_root[:16],
                "golay_g24": m3["golay_g24_header"],
            },
        )
        m5 = {
            "spcs_merkle_root": spcs_root,
            "txid": spcs_root[:16],
            "mean_gpu_watts": mean_watts,
            "nvml_joules": nvml_joules,
            "pqi_gate": pqi_check,
            "session_state_sealed": True,
        }

        sentinel = {
            "synthesized_points": woven,
            "citations": [
                {
                    "cite": f"S{i}",
                    "sector": h.get("sector", "knowledge"),
                    "legacy_quarantined": bool(h.get("legacy_quarantined", False)),
                    "preview": str(h.get("text", ""))[:180],
                }
                for i, h in enumerate(sanitized_hits[:10], 1)
            ],
        }

        return PostTokenState(
            query=q_str,
            caller_role=role,
            gear=gear,
            m1_ur412=m1,
            m2_cayley_s3=m2,
            m3_retrieval=m3,
            m4_ure_vm=m4,
            m5_provenance=m5,
            reflective_mirror=mirror,
            resonant_sentinel=sentinel,
            elapsed_ms=elapsed_s * 1000.0,
        )

    @staticmethod
    def format_direct_report(state: PostTokenState, failover_banner: bool = False) -> str:
        """Renders a clean, human-readable, citation-locked Post-Token Cognitive Synthesis (`0` LLM tokens)."""
        hdr = (
            "[AUTO-FAILOVER -> POST-TOKEN DIRECT ENGINE v2.6.2 (LLMs unloaded | 0 tokens | 0 MB VRAM)]"
            if failover_banner
            else "[POST-TOKEN DIRECT COGNITION v2.6.2 | 0 LLM Tokens | 0 MB VRAM | 0 Network Calls]"
        )
        m1 = state.m1_ur412
        m2 = state.m2_cayley_s3
        m3 = state.m3_retrieval
        m4 = state.m4_ure_vm
        m5 = state.m5_provenance
        mir = state.reflective_mirror
        sen = state.resonant_sentinel

        p_str = ", ".join(str(p) for p in m1["primes"][:6]) or "none"
        lines: List[str] = [
            hdr,
            f"├─ M1 UR-412 Primes (p≡1 mod 12): [{p_str}] ({m1['anchor_count']} anchors) | Gear: {state.gear} ({state.elapsed_ms:.1f} ms)",
            f"├─ M2 Cayley S^3 State: q={m2['q_s3']} (||q||={m2['norm']:.6f}, 120° closure={m2['closure_ok']})",
            f"├─ M3 Memory + G_24: {m3['retrieved_count']} hits (quarantined={m3['legacy_quarantined_count']}, G_24={m3['golay_g24_status']})",
            f"└─ M4/M5 URE-VM + SPCS: tick {m4['tick']:03d}/370 | L={m4['lion_constant']} | {m4['machinology_lagrangian']['excitation_hz']} Hz | TXID={m5['txid']}",
        ]
        if m5["pqi_gate"]["mutation_requested"] and not m5["pqi_gate"]["authorized"]:
            lines.append(f"\n{m5['pqi_gate']['status']}")

        lines.append("\n── 🜁 RESONANT SENTINEL — EXTRACTIVE GEOMETRIC SYNTHESIS ─────────────")
        pts = sen.get("synthesized_points") or []
        if pts:
            for pt in pts:
                lines.append(f"  • [{pt['cite']}:{pt['sector']}] {pt['sentence']}")
        else:
            lines.append("  • No matching local fragments found for query; S^3 state & SPCS receipt updated cleanly.")

        if mir.get("obsidian_2hop_bridges"):
            lines.append("\n── 🕸️ REFLECTIVE MIRROR — 2-HOP OBSIDIAN GRAPH BRIDGES ──────────────")
            for br in mir["obsidian_2hop_bridges"]:
                lines.append(f"  • {br}")

        if mir.get("contradiction_notes"):
            lines.append("\n── ⚠️ MIRROR CONTRADICTION & QUARANTINE AUDIT ───────────────────────")
            for cn in mir["contradiction_notes"][:4]:
                lines.append(f"  ! {cn}")

        cites = sen.get("citations") or []
        if cites:
            lines.append("\n── 📚 PROVENANCE SOURCES ─────────────────────────────────────────────")
            for c in cites[:6]:
                qtag = " [QUARANTINED]" if c["legacy_quarantined"] else ""
                lines.append(f"  [{c['cite']}] ({c['sector']}){qtag} {c['preview']}")

        return "\n".join(lines)
