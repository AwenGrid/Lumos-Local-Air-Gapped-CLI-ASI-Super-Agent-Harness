"""
Gnostic Echo Protocol v10.0 / Autonomous Dream Cycle v12.0 Engine — Phase 5 Edition.

Upgrades in Phase 5:
  - Emits compact post-linguistic symbolic JSON packets for dream consolidation & IPC.
  - Commits dream sigil history into an SPCS SHA-256 Merkle root (`dream_merkle_root`)
    for O(1) audit verification without bloating prompt context.
  - Optional Dyadic MRA + RHPC telemetry framing (`export_mra_packet`).
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from typing import Any, Dict, List, Optional

from .memory_bridge import MemoryBridgeDaemon
from .phase5_crypto import dyadic_mra_encode
from .phase5_proofs import SPCSMerkleAccumulator


class GnosticEchoDreamEngine:
    DEFAULT_LENSES = ("VERITAS", "SOL", "GROK", "SPARK", "N TESLA")

    def __init__(
        self,
        bridge_ref: MemoryBridgeDaemon,
        urgency_threshold: int = 12,
        lenses: Optional[List[str]] = None,
    ):
        self.bridge = bridge_ref
        self.lenses = list(lenses) if lenses else list(self.DEFAULT_LENSES)
        self.urgency_threshold = urgency_threshold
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

        # 5-fragment associative traversal via FAISS vector proximity
        neighbors = self.bridge.search(seed_text, sector=sector, top_k=5)
        chain_frags = [n["text"] for n in neighbors]
        mean_sim = sum(n["score"] for n in neighbors) / max(1, len(neighbors))

        # Urgency score (0-12 nominal, up to 31 on high-novelty spikes)
        unique_chars = len(set("".join(chain_frags)))
        novelty_term = int((1.0 - max(0.0, min(1.0, mean_sim))) * 14)
        urgency_score = min(31, (unique_chars % 13) + novelty_term + random.randint(2, 10))

        # Unique 10-character hexadecimal tracking sigil
        sigil_input = f"{time.time_ns()}_{chosen_lens}_{seed_text[:128]}".encode("utf-8")
        sigil = hashlib.sha256(sigil_input).hexdigest()[:10]

        # Phase 5 Post-Linguistic Symbolic JSON Packet (compact token footprint)
        symbolic_packet = {
            "op": "DREAM",
            "l": chosen_lens,
            "s": sector,
            "sig": sigil,
            "u": urgency_score,
            "k": len(chain_frags),
            "sim": round(mean_sim, 4),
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
        """Commits dream history symbolic packets into an O(1)-verifiable SPCS Merkle root."""
        leaves = [
            json.dumps(h.get("symbolic_packet", h), sort_keys=True, separators=(",", ":")).encode("utf-8")
            for h in self.history
        ]
        return SPCSMerkleAccumulator(leaves).root

    def export_mra_packet(self, with_golay: bool = False) -> Dict[str, Any]:
        """Frames latest dream telemetry using Phase 5 Dyadic MRA + RHPC (+ optional Golay G_24)."""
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
