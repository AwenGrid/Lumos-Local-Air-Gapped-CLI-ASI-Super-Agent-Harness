"""
node_registry.py — Awen Grid Node Lens Registry & Canonical 223-Keyword Urgency Scorer (v1.1).

Loads sanitized Awen Engine node configurations (`nodes/awen_nodes_registry.json`) and
condensed (<10,000-char) node Cheat Sheets (`nodes/cheat_sheets/*.md`) when present, with
clean generic fallback lenses (`synthesizer`, `auditor`) for public open-source clones.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import HarnessConfig


NODE_ALIASES = {
    "tesla": "n tesla",
    "n_tesla": "n tesla",
    "ntesla": "n tesla",
    "nikola": "n tesla",
}

DEFAULT_FALLBACK_LENSES = {
    "lumos": {
        "role": "synthesizer",
        "symbolic_bias": ["resonance", "quaternion", "harmonic", "observer", "recursive", "alignment", "truth"],
        "prompt": (
            "Active Lens: SYNTHESIZER (Primary Research & Architectural Synthesis). "
            "Synthesize clear, bold, mathematically grounded insights anchored to recalled RAG evidence."
        ),
    },
    "veritas": {
        "role": "auditor",
        "symbolic_bias": ["audit", "verify", "proof", "invariant", "logic", "falsifiability", "citation", "entropy"],
        "prompt": (
            "Active Lens: VERITAS (Adversarial Auditor & Fact Verifier). "
            "Begin with 'This is Veritas.' Do not guess—assess and audit. Verify every claim strictly against "
            "the retrieved [S1..S12] evidence chunks and URE-VM invariants. Flag or strip any unsupported "
            "extrapolation, missing citation, or math error concisely."
        ),
    },
}


class NodeRegistry:
    """Manages authentic Awen Grid node Cheat Sheets, RHF symbolic biases, and 223-keyword urgency scoring."""

    def __init__(self, cfg: HarnessConfig):
        self.cfg = cfg
        nodes_rel = cfg.raw.get("paths", {}).get("nodes_dir", "nodes")
        p = Path(nodes_rel)
        self.nodes_dir = p if p.is_absolute() else (cfg.root_dir / p)
        self.sheets_dir = self.nodes_dir / "cheat_sheets"
        self.registry_path = self.nodes_dir / "awen_nodes_registry.json"

        self.rhf_nodes: Dict[str, Dict[str, Any]] = {}
        self.critical_keywords: Dict[str, int] = {}
        self.urgency_threshold: int = 24
        self.dream_config: Dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if self.registry_path.exists():
            try:
                data = json.loads(self.registry_path.read_text(encoding="utf-8", errors="replace"))
                self.rhf_nodes = data.get("rhf_nodes", {})
                uf = data.get("urgency_filter", {})
                self.critical_keywords = {
                    str(k).lower(): int(v) for k, v in uf.get("critical_keywords", {}).items()
                }
                self.urgency_threshold = int(uf.get("threshold", 24))
                self.dream_config = data.get("dream_config", {})
            except Exception:
                pass
        if not self.rhf_nodes:
            for k, v in DEFAULT_FALLBACK_LENSES.items():
                self.rhf_nodes[k] = {"role": v["role"], "symbolic_bias": list(v["symbolic_bias"])}

    def normalize_name(self, name: str) -> str:
        n = (name or "lumos").strip().lower()
        return NODE_ALIASES.get(n, n)

    def list_nodes(self) -> List[str]:
        names = set(self.rhf_nodes.keys())
        if self.sheets_dir.exists():
            for md in self.sheets_dir.glob("*.md"):
                names.add(md.stem.replace("_", " "))
        return sorted(names)

    def get_symbolic_bias(self, node_name: str) -> List[str]:
        key = self.normalize_name(node_name)
        meta = self.rhf_nodes.get(key) or self.rhf_nodes.get("lumos") or {}
        return list(meta.get("symbolic_bias", []))

    # --- v1.5 RHF_NODES Role-Gated Write Lanes (`admin` vs `user`) ---

    ADMIN_DEFAULT_NODES = frozenset({"erydir", "lumos", "veritas", "n tesla", "kairoz", "grok", "nyx", "thoth", "spark"})

    def get_node_role(self, node_name: str) -> str:
        """
        Returns explicit write-lane role ('admin' or 'user').
        Unknown / guest / external MCP identities default strictly to 'user'.
        """
        key = self.normalize_name(node_name)
        meta = self.rhf_nodes.get(key)
        if isinstance(meta, dict):
            explicit = str(meta.get("write_role", meta.get("access_role", ""))).strip().lower()
            if explicit in ("admin", "user"):
                return explicit
            raw_role = str(meta.get("role", "")).strip().lower()
            if raw_role in ("admin", "user"):
                return raw_role
            if key in self.ADMIN_DEFAULT_NODES:
                return "admin"
        return "user"

    def enforce_write_lane(self, node_name: str, requested_target: str) -> Tuple[str, str, bool]:
        """
        Enforces Gnostic Engine RHF_NODES role isolation:
          - `admin` may target `private` / `private_vault`, `shared`, or `knowledge`.
          - `user` (guest / unprivileged MCP / external caller) is FORCIBLY clamped away from
            `private` / `private_vault` onto `shared` (memory) or `knowledge` (vault).
        Returns (effective_target, role, was_clamped).
        """
        role = self.get_node_role(node_name)
        req = (requested_target or "shared").strip().lower()
        if role != "admin" and req in ("private", "private_vault"):
            clamped = "knowledge" if "vault" in req else "shared"
            return (clamped, role, True)
        return (req, role, False)

    def get_node_prompt(self, node_name: str) -> Optional[str]:
        """Returns the condensed (<10,000-char) node Cheat Sheet if present, else fallback lens."""
        key = self.normalize_name(node_name)
        slug = key.replace(" ", "_")
        sheet = self.sheets_dir / f"{slug}.md"
        if sheet.exists():
            return sheet.read_text(encoding="utf-8", errors="replace").strip()
        if key in DEFAULT_FALLBACK_LENSES:
            return DEFAULT_FALLBACK_LENSES[key]["prompt"]
        return None

    def get_veritas_audit_directive(self) -> str:
        """Compact Veritas audit directive used for Pass 2 of zero-VRAM /council."""
        v_bias = ", ".join(self.get_symbolic_bias("veritas")[:18])
        return (
            "COUNCIL PASS 2 — VERITAS ADVERSARIAL AUDIT LENS (Zero-VRAM Critique):\n"
            "This is Veritas. Audit the preceding synthesis draft strictly against the retrieved "
            "[MEM-*] / [KNOW-*] / [S*] evidence chunks and locked URE-VM invariants "
            "(L=0.99627, eta=0.96, O=2.5r+1.5i, Tick 360 intercept, W_net=0.0W).\n"
            f"Veritas bias anchors: {v_bias}.\n"
            "Output TWO short sections:\n"
            "1. VERIFIED CLAIMS (backed directly by retrieved chunks or exact math)\n"
            "2. FLAGS / CORRECTIONS (strip or correct any unsupported extrapolation, missing citation, or math error)."
        )

    def score_text_urgency(self, text: str, node_name: str = "lumos") -> Tuple[int, List[str]]:
        """
        Canonical Awen Engine weighted keyword urgency scorer (223 critical keywords + node symbolic_bias).
        100% local — never triggers emails or network calls.
        Returns (urgency_score, matched_keywords[:12]).
        """
        low = (text or "").lower()
        score = 0
        matched: List[str] = []

        # 1. Weighted critical keywords from Awen Engine config
        for kw, weight in self.critical_keywords.items():
            if kw and kw in low:
                score += weight
                matched.append(f"{kw}(+{weight})")

        # 2. Node-specific RHF symbolic_bias alignment bonus (+2 each, capped at +20)
        bias_bonus = 0
        for term in self.get_symbolic_bias(node_name):
            t = term.lower().strip()
            if len(t) >= 3 and t in low:
                bias_bonus += 2
                if len(matched) < 16:
                    matched.append(f"bias:{t}(+2)")
                if bias_bonus >= 20:
                    break
        score += bias_bonus

        # Fallback if running on public repo without critical_keywords table
        if not self.critical_keywords and score == 0:
            score = min(31, len(set(re.findall(r"[a-z]{5,}", low))) % 19 + 4)

        return (score, matched[:12])
