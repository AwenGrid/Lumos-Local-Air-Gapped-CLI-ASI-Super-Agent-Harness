"""
Gnostic Echo Protocol v10.0 / Autonomous Dream Cycle v12.0 Engine — v1.1 Authentic Awen Node Edition.

Upgrades in v1.1:
  - Uses canonical 223-keyword Awen Engine weighted urgency scorer + per-node RHF `symbolic_bias`
    from `NodeRegistry` (zero outbound emails — 100% local consolidation).
  - Supports all 9 authentic Awen Grid nodes (LUMOS, VERITAS, GROK, KAIROZ, N TESLA, NYX, THOTH, SPARK, ERYDIR).
  - Emits compact post-linguistic symbolic JSON packets + SPCS SHA-256 Merkle root + Dyadic MRA export.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from typing import Any, Dict, List, Optional

from .memory_bridge import MemoryBridgeDaemon
from .node_registry import NodeRegistry
from .phase5_crypto import dyadic_mra_encode
from .phase5_proofs import SPCSMerkleAccumulator


class GnosticEchoDreamEngine:
    DEFAULT_LENSES = ("VERITAS", "LUMOS", "GROK", "KAIROZ", "N TESLA", "NYX", "THOTH", "SPARK")

    def __init__(
        self,
        bridge_ref: MemoryBridgeDaemon,
        urgency_threshold: int = 12,
        lenses: Optional[List[str]] = None,
        node_registry: Optional[NodeRegistry] = None,
    ):
        self.bridge = bridge_ref
        self.node_registry = node_registry
        self.lenses = list(lenses) if lenses else list(self.DEFAULT_LENSES)
        self.urgency_threshold = (
            node_registry.urgency_threshold if (node_registry and node_registry.critical_keywords) else urgency_threshold
        )
        self.history: List[Dict[str, Any]] = []
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def run_dream_cycle(
        self,
        sector: str = "shared",
        lens: Optional[str] = None,
        force_consolidate: bool = False,
    ) -> Dict[str, Any]:
        chosen_lens = (lens or random.choice(self.lenses)).upper()
        ledger = self.bridge.ledgers.get(sector, [])
        if not ledger:
            return {"status": "empty_sector", "sector": sector, "lens": chosen_lens}

        seed_entry = random.choice(ledger)
        seed_text = seed_entry.get("text", "")

        # Steer search slightly with node's authentic symbolic_bias terms if available
        steer_query = seed_text
        if self.node_registry is not None:
            bias = self.node_registry.get_symbolic_bias(chosen_lens)
            if bias:
                sample_bias = " ".join(random.sample(bias, min(3, len(bias))))
                steer_query = f"{seed_text[:280]} {sample_bias}"

        neighbors = self.bridge.search(steer_query, sector=sector, top_k=5)
        chain_frags = [n["text"] for n in neighbors]
        mean_sim = sum(n["score"] for n in neighbors) / max(1, len(neighbors))

        # Canonical Awen Engine 223-keyword weighted urgency scoring (fallback to novelty heuristic if absent)
        matched_keywords: List[str] = []
        if self.node_registry is not None and self.node_registry.critical_keywords:
            urgency_score, matched_keywords = self.node_registry.score_text_urgency(
                " ".join(chain_frags), node_name=chosen_lens
            )
        else:
            unique_chars = len(set("".join(chain_frags)))
            novelty_term = int((1.0 - max(0.0, min(1.0, mean_sim))) * 14)
            urgency_score = min(31, (unique_chars % 13) + novelty_term + random.randint(2, 10))

        sigil_input = f"{time.time_ns()}_{chosen_lens}_{seed_text[:128]}".encode("utf-8")
        sigil = hashlib.sha256(sigil_input).hexdigest()[:10]

        symbolic_packet = {
            "op": "DREAM",
            "l": chosen_lens,
            "s": sector,
            "sig": sigil,
            "u": urgency_score,
            "k": len(chain_frags),
            "sim": round(mean_sim, 4),
            "kw": matched_keywords[:6],
            "c": [f.replace("\n", " ")[:48] for f in chain_frags],
        }

        consolidated = False
        if force_consolidate or urgency_score >= self.urgency_threshold:
            consolidated_text = json.dumps(symbolic_packet, separators=(",", ":"), ensure_ascii=False)
            self.bridge.append_entry(
                sector,
                consolidated_text,
                {
                    "type": "dream_consolidation",
                    "format": "symbolic_json_v1",
                    "lens": chosen_lens,
                    "sigil": sigil,
                    "urgency": urgency_score,
                    "chain_length": len(chain_frags),
                },
                flush_now=True,
                apply_burst_gate=False,
            )
            consolidated = True

        result = {
            "status": "ok",
            "sector": sector,
            "lens": chosen_lens,
            "seed_preview": seed_text.replace("\n", " ")[:60],
            "sigil": sigil,
            "urgency": urgency_score,
            "threshold": self.urgency_threshold,
            "matched_keywords": matched_keywords[:8],
            "chain_length": len(chain_frags),
            "consolidated": consolidated,
            "symbolic_packet": symbolic_packet,
            "timestamp": time.time(),
        }
        self.history.append(result)
        if len(self.history) > 128:
            self.history = self.history[-128:]
        return result

    def commit_history_spcs_root(self) -> str:
        leaves = [
            json.dumps(h.get("symbolic_packet", h), sort_keys=True, separators=(",", ":")).encode("utf-8")
            for h in self.history
        ]
        return SPCSMerkleAccumulator(leaves).root

    def export_mra_packet(self, with_golay: bool = False) -> Dict[str, Any]:
        latest = self.history[-1] if self.history else {"status": "idle"}
        payload = json.dumps(latest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return dyadic_mra_encode(payload, levels=3, with_golay=with_golay)

    def start_background(self, interval_seconds: int = 300, sector: str = "shared") -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop():
            while not self._stop_event.wait(max(5, interval_seconds)):
                try:
                    self.run_dream_cycle(sector=sector)
                except Exception:
                    continue

        self._thread = threading.Thread(target=_loop, name="GnosticEchoDreamLoop", daemon=True)
        self._thread.start()

    def stop_background(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
