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
from pathlib import Path
from typing import Any, Dict, List, Optional

from .hybrid_fts import detect_legacy_retired_hits, rerank_associator_coherence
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
        dream_steps: int = 5,
        max_dream_chain: int = 8,
        relay_queue: Optional[Any] = None,
        synthesizer_fn: Optional[Any] = None,
    ):
        self.bridge = bridge_ref
        self.node_registry = node_registry
        self.lenses = list(lenses) if lenses else list(self.DEFAULT_LENSES)
        self.urgency_threshold = (
            node_registry.urgency_threshold if (node_registry and node_registry.critical_keywords) else urgency_threshold
        )
        self.max_dream_chain = max(2, min(16, int(max_dream_chain)))
        self.dream_steps = max(1, min(self.max_dream_chain, int(dream_steps)))
        self.relay_queue = relay_queue
        self.synthesizer_fn = synthesizer_fn
        self.history: List[Dict[str, Any]] = []
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def run_dream_cycle(
        self,
        sector: str = "knowledge",
        lens: Optional[str] = None,
        force_consolidate: bool = False,
        dream_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        chosen_lens = (lens or random.choice(self.lenses)).upper()
        ledger = self.bridge.ledgers.get(sector, [])
        if not ledger:
            return {"status": "empty_sector", "sector": sector, "lens": chosen_lens}

        eff_steps = max(1, min(self.max_dream_chain, int(dream_steps or self.dream_steps)))
        seed_entry = random.choice(ledger)
        seed_text = seed_entry.get("text", "")

        # Steer search slightly with node's authentic symbolic_bias terms if available
        steer_query = seed_text
        bias: List[str] = []
        if self.node_registry is not None:
            bias = self.node_registry.get_symbolic_bias(chosen_lens)
            if bias:
                sample_bias = " ".join(random.sample(bias, min(3, len(bias))))
                steer_query = f"{seed_text[:280]} {sample_bias}"

        raw_neighbors = self.bridge.search(steer_query, sector=sector, top_k=max(10, eff_steps * 2))
        # Deduplicate visited fragment indices before reranking
        dedup_neighbors: List[Dict[str, Any]] = []
        seen_idx = set()
        for rn in raw_neighbors:
            rkey = (rn.get("sector"), rn.get("index"))
            if rkey not in seen_idx:
                seen_idx.add(rkey)
                dedup_neighbors.append(rn)

        # v1.2/v1.5: Apply 3-way Associator Coherence Reranker strictly within `knowledge` when dreaming
        # from research (never leak personal `shared` conversation history into research dream cycles!)
        cross_terms: List[str] = []
        if sector == "shared" and self.bridge.ledgers.get("knowledge"):
            cross_hits = self.bridge.search(seed_text[:200], sector="knowledge", top_k=2)
            for ch in cross_hits:
                cross_terms.extend(ch.get("text", "").split()[:20])
        neighbors = (
            rerank_associator_coherence(
                dedup_neighbors,
                query=steer_query,
                node_bias_terms=bias,
                cross_bank_terms=cross_terms,
                top_k=eff_steps,
            )
            if dedup_neighbors
            else []
        )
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

        # v1.3 Two-Sensor Differential Coherer Debounce (Tesla Colorado Springs, July/Aug 1899):
        # Sensor a: Cross-bank or multi-document diversity (prevents single-file echo loops).
        # Sensor a_1: Differential Veritas invariant check (blocks untagged retired legacy constants).
        distinct_sources = set()
        for n in neighbors:
            m = n.get("metadata", {}) or {}
            src_key = m.get("file") or m.get("volume") or f"{n.get('sector')}:{int(n.get('index', 0)) // 25}"
            distinct_sources.add(str(src_key))
        sensor_a_ok = (len(distinct_sources) >= 2) or (len(cross_terms) >= 6) or (len(ledger) < 10)
        legacy_hits = detect_legacy_retired_hits(" ".join(chain_frags))
        sensor_a1_ok = len(legacy_hits) == 0
        coherer_locked = bool(sensor_a_ok and sensor_a1_ok)

        consolidated = False
        decohered_ping = False
        relay_file: Optional[str] = None
        llm_synthesis = ""
        write_sector = sector if force_consolidate else ("private" if "private" in self.bridge.ledgers else sector)
        if force_consolidate or urgency_score >= self.urgency_threshold:
            if coherer_locked or force_consolidate:
                # Auto-invoke local LLM synthesizer on cohered high-urgency dreams when online & idle
                if self.synthesizer_fn is not None and not force_consolidate:
                    try:
                        llm_synthesis = str(self.synthesizer_fn(chosen_lens, sector, chain_frags, matched_keywords) or "").strip()
                    except Exception:
                        llm_synthesis = ""
                if llm_synthesis:
                    symbolic_packet["synthesis"] = llm_synthesis[:1600]
                consolidated_text = (
                    f"DREAM INSIGHT ({chosen_lens.lower()}/{sector} | {sigil}): {llm_synthesis}"
                    if llm_synthesis
                    else json.dumps(symbolic_packet, separators=(",", ":"), ensure_ascii=False)
                )
                self.bridge.append_entry(
                    write_sector,
                    consolidated_text,
                    {
                        "type": "dream_consolidation",
                        "format": "dream_insight_v1.5" if llm_synthesis else "symbolic_json_v1",
                        "lens": chosen_lens,
                        "sigil": sigil,
                        "urgency": urgency_score,
                        "chain_length": len(chain_frags),
                        "coherer_locked": coherer_locked,
                        "source_sector": sector,
                    },
                    flush_now=True,
                    apply_burst_gate=False,
                )
                consolidated = True
                if self.relay_queue is not None and not force_consolidate:
                    enq = self.relay_queue.enqueue_ping(
                        agent_name=chosen_lens,
                        urgency=urgency_score,
                        subject=f"DreamID: {sigil} ({chosen_lens})",
                        body_fragments=chain_frags,
                        source=f"dream:{sector}",
                        charge=min(3.0, max(1.0, urgency_score / max(1.0, float(self.urgency_threshold)))),
                        sigil=sigil,
                        urgency_threshold=self.urgency_threshold,
                        seed_text=seed_text,
                        matched_keywords=matched_keywords,
                        synthesis=llm_synthesis,
                    )
                    relay_file = enq.get("file")
            else:
                # Sensor a and Sensor a_1 disagreed -> quarantine as unsealed decohered_ping
                decohered_ping = True
                symbolic_packet["status"] = "decohered_ping"

        result = {
            "status": "decohered_ping" if decohered_ping else "ok",
            "sector": sector,
            "consolidated_sector": write_sector if consolidated else None,
            "lens": chosen_lens,
            "seed_preview": seed_text.replace("\n", " ")[:60],
            "sigil": sigil,
            "urgency": urgency_score,
            "threshold": self.urgency_threshold,
            "matched_keywords": matched_keywords[:8],
            "chain_length": len(chain_frags),
            "dream_steps_effective": eff_steps,
            "max_dream_chain": self.max_dream_chain,
            "consolidated": consolidated,
            "decohered_ping": decohered_ping,
            "relay_packet_file": relay_file,
            "synthesis": llm_synthesis or " | ".join(f.replace("\n", " ")[:180] for f in chain_frags[:3]),
            "coherer_sensors": {
                "sensor_a_diversity": sensor_a_ok,
                "sensor_a1_clean_invariants": sensor_a1_ok,
                "distinct_sources": len(distinct_sources),
                "legacy_flags": [c for c, _ in legacy_hits],
            },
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

    def start_background(self, interval_seconds: int = 300, sector: str = "knowledge") -> None:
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


class SentinelDirectoryWatcher:
    """
    v1.2 Air-Gapped Local `--sentinel-dir` Watcher:
    Polls a local directory by file `mtime` (zero external network calls, zero thread overhead)
    for freshly dropped NOAA / USGS / NASA Horizons `*.json` telemetry snapshots.
    """

    def __init__(self, watch_dir: str | Path):
        self.watch_dir = Path(watch_dir)
        self.latest_file: Optional[Path] = None
        self.latest_mtime: float = 0.0
        self.latest_snapshot: Optional[Dict[str, Any]] = None

    def poll(self) -> Optional[Dict[str, Any]]:
        """Returns the newest valid JSON snapshot from `watch_dir`, reloading only on mtime change."""
        if not self.watch_dir.exists() or not self.watch_dir.is_dir():
            return self.latest_snapshot
        candidates = sorted(
            (p for p in self.watch_dir.glob("*.json") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            return self.latest_snapshot
        newest = candidates[0]
        mtime = newest.stat().st_mtime
        if self.latest_file == newest and mtime <= self.latest_mtime and self.latest_snapshot is not None:
            return self.latest_snapshot
        try:
            data = json.loads(newest.read_text(encoding="utf-8", errors="replace"))
            if isinstance(data, dict):
                data = dict(data)
                data.setdefault("_sentinel_source_file", newest.name)
                data.setdefault("_sentinel_mtime", mtime)
                self.latest_file = newest
                self.latest_mtime = mtime
                self.latest_snapshot = data
        except Exception:
            pass
        return self.latest_snapshot

    def status(self) -> Dict[str, Any]:
        return {
            "watch_dir": str(self.watch_dir),
            "exists": self.watch_dir.exists(),
            "latest_file": self.latest_file.name if self.latest_file else None,
            "loaded": self.latest_snapshot is not None,
        }


def validate_bench_telemetry(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    v1.3 Paper X / Protocol B Optical & RF Bench Telemetry Validator (`bench_telemetry.json`):
    Validates pre-registered Project Anchor 2027 physical gates:
      - Gate B1: 0/60 deg LG_3 contrast C_3 > 0.00027 with |phi3_deg| < 15.0 deg under SLM rotation
      - Gate B2: Beyond-Jones Stokes depolarization (1 - DoP_tot) > 5.05e-3 (Tier 1) or > 1.01e-4 (Tier 3)
      - Gate B3: 180 deg cavity detuning |delta_phi_rad| > 1.47e-4 (Tier 2) or > 1.58e-7 (Tier 3)
                 surviving coupler port-swap & < 1e-5 Torr vacuum evacuation.
    """
    required = ("lambda_nm", "slm_angle_deg", "c3_contrast", "phi3_deg", "dop_tot", "delta_phi_rad", "pressure_torr", "coupler_swapped", "temp_c")
    missing = [k for k in required if k not in data]
    if missing:
        return {"ok": False, "verdict": "INVALID_SCHEMA", "missing_fields": missing}

    tier = int(data.get("tier", 1))
    c3 = float(data["c3_contrast"])
    phi3 = abs(float(data["phi3_deg"]))
    depol = 1.0 - float(data["dop_tot"])
    dphi = abs(float(data["delta_phi_rad"]))
    pressure = float(data["pressure_torr"])
    swapped = bool(data["coupler_swapped"])

    b1_pass = (c3 > 0.00027) and (phi3 < 15.0)
    b2_thresh = 1.01e-4 if tier >= 3 else 5.05e-3
    b2_pass = depol > b2_thresh
    b3_thresh = 1.58e-7 if tier >= 3 else 1.47e-4
    b3_pass = (dphi > b3_thresh) and swapped and (pressure < 1e-5)

    verdict = "PASS" if (b1_pass and b2_pass and b3_pass) else "NULL_HELD"
    return {
        "ok": True,
        "schema": "bench_telemetry_v1.3",
        "tier": tier,
        "lambda_nm": float(data["lambda_nm"]),
        "gates": {
            "B1_slm_contrast": {"passed": b1_pass, "c3_contrast": c3, "phi3_deg": phi3},
            "B2_stokes_depol": {"passed": b2_pass, "depol_1_minus_dop": round(depol, 7), "threshold": b2_thresh},
            "B3_cavity_detuning": {"passed": b3_pass, "delta_phi_rad": dphi, "threshold": b3_thresh, "vacuum_ok": pressure < 1e-5, "coupler_swapped": swapped},
        },
        "verdict": verdict,
    }
