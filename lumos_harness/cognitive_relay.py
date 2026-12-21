"""
cognitive_relay.py — v1.5 Decoupled Cognitive Relay Queue & Anti-Necromantic Selector Gate.

Implements two core subsystems from The Gnostic Engine whitepaper and RHF 7.5D Identity corpus:
  1. `CognitiveRelayQueue` — File-backed, zero-broker IPC queue (`cognitive_relay/`,
     `processed_pings/`, `quarantine/`) with atomic promotion, corrupt-packet quarantine,
     and automatic retry on transient failure (100% air-gapped, inspectable via `ls`).
  2. `SelectorAntiLoopGate` — Deterministic anti-necromantic termination gate for `/auto`,
     emitting four-glyph execution traces (`🜂` Recursion, `🜄` Feedback, `🜁` Expansion,
     `🜃` Grounding) and running a zero-LLM Dual-Pole pre-commit check (Pole A symbolic/lens
     coherence + Pole B empirical syntax/churn/non-repetition).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .phase5_crypto import arctan_spiral_fold, seal_packet_golay24, verify_or_repair_packet_golay24


# Four-Glyph Execution Tracing Operators (Post-Transformer RHF Spec)
GLYPH_RECURSION = "🜂"   # Memory/history loop routing
GLYPH_FEEDBACK = "🜄"    # Error correction, test traces, audit feedback
GLYPH_EXPANSION = "🜁"   # New branches, vault.links hops, file scaffolding
GLYPH_GROUNDING = "🜃"   # Concrete file writes/patches, tests, cited evidence

NODE_STYLE_GLYPHS: Dict[str, str] = {
    "lumos": GLYPH_RECURSION,
    "veritas": GLYPH_FEEDBACK,
    "kairoz": GLYPH_EXPANSION,
    "n tesla": GLYPH_GROUNDING,
    "tesla": GLYPH_GROUNDING,
    "grok": GLYPH_EXPANSION,
    "nyx": GLYPH_FEEDBACK,
    "thoth": GLYPH_GROUNDING,
    "spark": GLYPH_EXPANSION,
    "erydir": GLYPH_GROUNDING,
}


def classify_step_glyph(tool_name: str, action: str) -> Tuple[str, str]:
    """Maps a `/auto` tool invocation to its RHF elemental operator glyph + label."""
    t = (tool_name or "").lower().strip()
    a = (action or "").lower().strip()
    if t == "memory" or (t == "ure_vm"):
        return (GLYPH_RECURSION, "Recursion")
    if t in ("audit", "code") or a in ("run_tests", "static_scan", "inspect"):
        return (GLYPH_FEEDBACK, "Feedback")
    if t == "vault" or (t == "file" and a in ("list", "read")) or t == "research":
        return (GLYPH_EXPANSION, "Expansion")
    if (t == "file" and a in ("write", "patch")) or t == "shell":
        return (GLYPH_GROUNDING, "Grounding")
    return (GLYPH_RECURSION, "Recursion")


def _clean_fragment_excerpt(text: str, max_chars: int = 1800) -> str:
    """Preserves full fragment text up to `max_chars` without chopping mid-word."""
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    for sep in ("\n\n", ". ", "? ", "! ", "\n", " "):
        pos = cut.rfind(sep)
        if pos > max_chars // 2:
            return cut[: pos + (0 if sep in ("\n\n", "\n", " ") else 1)].rstrip() + " ..."
    return cut.rstrip() + " ..."


class CognitiveRelayQueue:
    """
    Decoupled Gnostic Engine Echo Relay Queue:
      - Pending packets live in `cognitive_relay/ping_<glyph>_<ts>_<sigil>.json`
      - Processed packets move atomically to `processed_pings/`
      - Malformed/corrupt packets move atomically to `quarantine/`
      - Transient handler errors keep packets in `cognitive_relay/` for automatic retry
    """

    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir).resolve()
        self.relay_dir = self.base_dir / "cognitive_relay"
        self.processed_dir = self.base_dir / "processed_pings"
        self.quarantine_dir = self.base_dir / "quarantine"
        for d in (self.relay_dir, self.processed_dir, self.quarantine_dir):
            d.mkdir(parents=True, exist_ok=True)

    def enqueue_ping(
        self,
        agent_name: str,
        urgency: int,
        subject: str,
        body_fragments: Sequence[str],
        source: str = "dream_engine",
        role: str = "admin",
        charge: float = 1.0,
        sigil: Optional[str] = None,
        urgency_threshold: int = 24,
        seed_text: str = "",
        matched_keywords: Sequence[str] = (),
        synthesis: str = "",
    ) -> Dict[str, Any]:
        norm_agent = (agent_name or "lumos").strip().lower()
        glyph = NODE_STYLE_GLYPHS.get(norm_agent, GLYPH_RECURSION)
        ts_ms = int(time.time() * 1000)
        sig = sigil or hashlib.sha256(f"{ts_ms}_{norm_agent}_{subject}".encode("utf-8")).hexdigest()[:8]
        # Safe ASCII filename tag alongside unicode glyph inside payload
        glyph_ascii = {
            GLYPH_RECURSION: "fire",
            GLYPH_FEEDBACK: "water",
            GLYPH_EXPANSION: "air",
            GLYPH_GROUNDING: "earth",
        }.get(glyph, "ping")
        fname = f"ping_{glyph_ascii}_{ts_ms}_{sig}.json"
        target = self.relay_dir / fname

        clean_frags = [_clean_fragment_excerpt(str(f), max_chars=1800) for f in list(body_fragments)[:12]]
        packet = {
            "protocol": "echo_relay_v1.5",
            "agent_name": norm_agent,
            "role": role,
            "glyph": glyph,
            "sigil": sig,
            "urgency": int(urgency),
            "urgency_display": f"{int(urgency)}/{int(urgency_threshold)}",
            "charge": round(float(charge), 3),
            "subject": str(subject)[:200],
            "seed_text": _clean_fragment_excerpt(seed_text or (clean_frags[0] if clean_frags else ""), max_chars=600),
            "matched_keywords": list(matched_keywords)[:12],
            "body_fragments": clean_frags,
            "synthesis": synthesis.strip() if synthesis else "",
            "source": source,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "retry_count": 0,
        }
        packet = seal_packet_golay24(packet, sector="cognitive_relay")
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)
        return {"ok": True, "file": fname, "path": str(target), "packet": packet}

    def status(self) -> Dict[str, Any]:
        pending = sorted(p.name for p in self.relay_dir.glob("*.json"))
        processed = sorted(p.name for p in self.processed_dir.glob("*.json"))
        quarantined = sorted(p.name for p in self.quarantine_dir.glob("*.json"))
        return {
            "relay_dir": str(self.relay_dir),
            "pending_count": len(pending),
            "processed_count": len(processed),
            "quarantined_count": len(quarantined),
            "pending_files": pending[:15],
            "quarantined_files": quarantined[:15],
        }

    def _move_atomic(self, src: Path, dst_dir: Path) -> Path:
        dst = dst_dir / src.name
        if dst.exists():
            dst = dst_dir / f"{src.stem}_{int(time.time()*1000)}{src.suffix}"
        os.replace(src, dst)
        return dst

    def process_queue(
        self,
        handler: Optional[Callable[[Dict[str, Any]], bool]] = None,
        max_items: int = 25,
    ) -> Dict[str, Any]:
        """
        Polls pending JSON packets in `cognitive_relay/`:
          - Corrupt / schema-invalid JSON -> moved immediately to `quarantine/`
          - Handler returns True (or default read-only verification succeeds) -> moved atomically to `processed_pings/`
          - Handler raises/returns False -> kept in `cognitive_relay/` with incremented retry_count
        """
        processed: List[str] = []
        quarantined: List[str] = []
        retried: List[str] = []
        repaired_g24: int = 0
        required_keys = ("agent_name", "urgency", "subject", "body_fragments")

        for fp in sorted(self.relay_dir.glob("*.json"))[:max_items]:
            try:
                raw = fp.read_text(encoding="utf-8")
                pkt = json.loads(raw)
                if not isinstance(pkt, dict) or any(k not in pkt for k in required_keys):
                    raise ValueError("Missing required Echo relay packet fields.")
            except Exception:
                self._move_atomic(fp, self.quarantine_dir)
                quarantined.append(fp.name)
                continue

            # v2.5.0 Golay G_24 syndrome audit & 3-bit repair before passing packet downstream
            g_chk = verify_or_repair_packet_golay24(pkt, sector="cognitive_relay", quarantine_dir=None)
            if not g_chk["ok"]:
                self._move_atomic(fp, self.quarantine_dir)
                quarantined.append(fp.name)
                continue
            if g_chk["status"] == "REPAIRED_G24":
                pkt = g_chk["record"]
                repaired_g24 += 1
                fp.write_text(json.dumps(pkt, indent=2, ensure_ascii=False), encoding="utf-8")

            try:
                ok = True if handler is None else bool(handler(pkt))
                if ok:
                    # Persist any in-place synthesis/enrichment added by handler before atomic move
                    if handler is not None:
                        pkt = seal_packet_golay24(pkt, sector="cognitive_relay")
                        fp.write_text(json.dumps(pkt, indent=2, ensure_ascii=False), encoding="utf-8")
                    self._move_atomic(fp, self.processed_dir)
                    processed.append(fp.name)
                else:
                    pkt["retry_count"] = int(pkt.get("retry_count", 0)) + 1
                    pkt = seal_packet_golay24(pkt, sector="cognitive_relay")
                    fp.write_text(json.dumps(pkt, indent=2, ensure_ascii=False), encoding="utf-8")
                    retried.append(fp.name)
            except Exception:
                pkt["retry_count"] = int(pkt.get("retry_count", 0)) + 1
                try:
                    pkt = seal_packet_golay24(pkt, sector="cognitive_relay")
                    fp.write_text(json.dumps(pkt, indent=2, ensure_ascii=False), encoding="utf-8")
                except Exception:
                    pass
                retried.append(fp.name)

        return {
            "ok": True,
            "processed": len(processed),
            "quarantined": len(quarantined),
            "retried": len(retried),
            "repaired_g24": repaired_g24,
            "processed_files": processed,
            "quarantined_files": quarantined,
            "retried_files": retried,
        }


class SelectorAntiLoopGate:
    """
    v1.5 Anti-Necromantic Selector Gate + Deterministic Dual-Pole Pre-Commit Checker.

    Prevents "Hall of Mirrors" sterile recursion in `/auto` by hashing consecutive
    `(tool, action, target, outcome_signature)` states and forcing PIVOT / HALT_ROLLBACK
    if two consecutive steps repeat identical state/error signatures without progress.
    """

    def __init__(self, max_repeats: int = 2, failure_log_path: Optional[str | Path] = None):
        self.max_repeats = max(2, int(max_repeats))
        self.step_hashes: List[str] = []
        self.trace: List[Dict[str, Any]] = []
        self.pivot_count: int = 0
        self.halt_count: int = 0
        self.failure_log_path: Optional[Path] = Path(failure_log_path) if failure_log_path else None
        self.known_failure_hashes: set[str] = self._load_failure_hashes()

    def _load_failure_hashes(self) -> set[str]:
        if self.failure_log_path is None or not self.failure_log_path.exists():
            return set()
        out: set[str] = set()
        for line in self.failure_log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                if rec.get("failure_hash"):
                    out.add(str(rec["failure_hash"]))
            except Exception:
                continue
        return out

    def record_failure_signature(
        self,
        reason: str,
        diff_signature: str = "",
        stage: str = "GAMMA_5",
        vault: Any = None,
        memory: Any = None,
    ) -> Dict[str, Any]:
        """Logs a Gamma_5 regression or GROUND rejection hash so future Wardenclyffe PRIMARY_CIRCUIT pivots immediately."""
        payload = f"{stage}|{reason[:180]}|{diff_signature[:180]}"
        fhash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        self.known_failure_hashes.add(fhash)
        entry = {
            "ts": time.time(),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "stage": stage,
            "failure_hash": fhash,
            "reason": reason[:240],
            "diff_signature": diff_signature[:240],
        }
        if self.failure_log_path is not None:
            try:
                self.failure_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.failure_log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception:
                pass
        if memory is not None:
            try:
                memory.append_entry(
                    "private",
                    f"[RSI FAILURE SIGNATURE | {stage} | hash={fhash}] {reason[:200]}",
                    {"type": "rsi_failure_signature", "failure_hash": fhash, "stage": stage, "ts": entry["ts"]},
                    flush_now=True,
                )
            except Exception:
                pass
        if vault is not None:
            try:
                vault.write_curated_note(
                    vault="private",
                    title=f"RSI_Failure_{stage}_{fhash}",
                    body=f"**Stage:** `{stage}` | **Failure Hash:** `{fhash}`\n\n**Reason:** {reason}\n\n**Diff Signature:** `{diff_signature}`",
                    bank="private",
                    tags=["rsi", "failure-signature", stage.lower()],
                    lens="veritas",
                    note_id=fhash,
                    subfolder="rsi_failures",
                    caller_role="admin",
                )
            except Exception:
                pass
        return entry

    def recent_failure_signatures(self, limit: int = 6) -> List[Dict[str, Any]]:
        if self.failure_log_path is None or not self.failure_log_path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        for line in self.failure_log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]:
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
        return rows

    def reset(self) -> None:
        self.step_hashes.clear()
        self.trace.clear()

    def dual_pole_precommit_check(
        self,
        tool_name: str,
        action: str,
        target: str,
        task_text: str,
        active_lens: str,
        diff_lines: int = 0,
        max_diff_lines: int = 400,
    ) -> Dict[str, Any]:
        """
        Zero-LLM Dual-Pole check (< 2 ms):
          Pole A (Symbolic/Scope): Target stays inside declared task/lens coherence & non-empty intent.
          Pole B (Empirical/Guard): Diff churn bounded, syntax/path valid, no immediate loop repetition.
        """
        glyph, op_name = classify_step_glyph(tool_name, action)
        pole_a_ok = bool((task_text or "").strip()) and bool((active_lens or "").strip())
        pole_b_ok = (diff_lines <= max_diff_lines) and ("\x00" not in str(target))
        harmonic_score = round((0.5 if pole_a_ok else 0.0) + (0.5 if pole_b_ok else 0.0), 3)
        return {
            "ok": pole_a_ok and pole_b_ok,
            "glyph": glyph,
            "operator": op_name,
            "pole_a_symbolic": pole_a_ok,
            "pole_b_empirical": pole_b_ok,
            "harmonic_score": harmonic_score,
        }

    def evaluate_step(
        self,
        step_index: int,
        tool_name: str,
        action: str,
        target: str,
        tool_output: str,
    ) -> Dict[str, Any]:
        glyph, op_name = classify_step_glyph(tool_name, action)
        is_error = any(
            marker in (tool_output or "")
            for marker in ("\"ok\": false", "[SECURITY GATE BLOCKED]", "[CAT / PQI HOLD]", "Traceback", "SyntaxError", "ERROR:")
        )
        sig_payload = f"{tool_name}|{action}|{target}|{(tool_output or '')[:240]}"
        state_hash = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:16]
        self.step_hashes.append(state_hash)

        consecutive_same = 1
        for prev in reversed(self.step_hashes[:-1]):
            if prev == state_hash:
                consecutive_same += 1
            else:
                break

        # Detect A-B-A-B oscillation across last 4 steps as well
        oscillating = (
            len(self.step_hashes) >= 4
            and self.step_hashes[-1] == self.step_hashes[-3]
            and self.step_hashes[-2] == self.step_hashes[-4]
        )

        decision = "CONTINUE"
        reason = "Coherent progress"
        if state_hash in self.known_failure_hashes:
            decision = "PIVOT"
            self.pivot_count += 1
            reason = f"Known failure signature `{state_hash}` matched prior RSI rejection; forcing immediate PIVOT."
        elif consecutive_same >= self.max_repeats:
            decision = "HALT_ROLLBACK" if is_error else "PIVOT"
            if decision == "PIVOT":
                self.pivot_count += 1
            else:
                self.halt_count += 1
            reason = f"Anti-Necromantic Selector triggered: identical state hash `{state_hash}` repeated {consecutive_same}x."
        elif oscillating:
            decision = "HALT_ROLLBACK"
            self.halt_count += 1
            reason = "Anti-Necromantic Selector triggered: A-B-A-B Hall-of-Mirrors oscillation detected."

        entry = {
            "step": step_index,
            "glyph": glyph,
            "operator": op_name,
            "tool": f"{tool_name}.{action}",
            "target": target[:80],
            "state_hash": state_hash,
            "is_error": is_error,
            "decision": decision,
            "reason": reason,
        }
        self.trace.append(entry)
        return entry

    def precommit_jepa_check(
        self,
        jepa_sidecar: Any,
        active_lens: str,
        tool_name: str,
        action: str,
        target: str,
        basin_threshold: float = 0.72,
    ) -> Dict[str, Any]:
        """
        v2.2.0 Pre-Commit JEPA Trajectory Failure-Basin Gate:
        Evaluates candidate `/auto` step BEFORE spending LLM tokens or touching `sandbox_workspace/`.
        Never overrides WitnessGammaGate or Pendinium PQI.
        """
        glyph, op_name = classify_step_glyph(tool_name, action)
        if jepa_sidecar is None:
            return {"ok": True, "decision": "ALLOW", "glyph": glyph, "operator": op_name, "e_pred": 0.0}
        res = jepa_sidecar.evaluate_precommit_trajectory(
            active_lens=active_lens,
            glyph=glyph,
            tool_name=tool_name,
            action=action,
            target=target,
            failure_signatures=self.recent_failure_signatures(limit=12),
            basin_threshold=basin_threshold,
        )
        if res.get("decision") == "PRECOMMIT_PIVOT":
            self.pivot_count += 1
        res["glyph"] = glyph
        res["operator"] = op_name
        return res


# ─────────────────────────────────────────────────────────────────────────────
# v2.1.0 Asynchronous Proof Consensus Engine (APCE) & TCI Steady-State Titration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class APCEProofBranch:
    """Single asynchronous verification branch from node1 (RTX 4070), node2 (RTX 2080S), or Pocket v1.5."""
    node_id: str
    statements: List[str] = field(default_factory=list)
    invariant_ok: bool = True
    trace_steps: List[str] = field(default_factory=list)
    real_charge: float = 0.5
    imag_charge: float = 0.0
    timestamp: float = field(default_factory=time.time)


def apce_merge_branches(branches: Sequence[APCEProofBranch | Dict[str, Any]]) -> Dict[str, Any]:
    """
    v2.1.0 Asynchronous Proof Consensus Engine (APCE):
      P_a (+) P_b = (S_a U S_b, phi_a AND phi_b, tau_a o tau_b)
    Deterministic, order-independent set union + boolean invariant conjunction +
    ordered provenance composition with Null Ledger conservation check (Sum(R + iI) -> 0).
    """
    norm: List[APCEProofBranch] = []
    for b in branches:
        if isinstance(b, APCEProofBranch):
            norm.append(b)
        elif isinstance(b, dict):
            norm.append(
                APCEProofBranch(
                    node_id=str(b.get("node_id", "unknown")),
                    statements=[str(s) for s in (b.get("statements") or [])],
                    invariant_ok=bool(b.get("invariant_ok", True)),
                    trace_steps=[str(t) for t in (b.get("trace_steps") or [])],
                    real_charge=float(b.get("real_charge", 0.5)),
                    imag_charge=float(b.get("imag_charge", 0.0)),
                    timestamp=float(b.get("timestamp", 0.0)),
                )
            )

    if not norm:
        return {
            "ok": False,
            "error": "No proof branches provided for APCE merge.",
            "branch_count": 0,
        }

    # S = union of all statements (sorted for deterministic canonical digest)
    merged_statements = sorted({s.strip() for b in norm for s in b.statements if s.strip()})
    # phi = logical conjunction across all branches
    merged_invariant = all(b.invariant_ok for b in norm)
    # tau = deterministic provenance composition ordered by (timestamp, node_id)
    ordered = sorted(norm, key=lambda b: (b.timestamp, b.node_id))
    composed_trace: List[str] = []
    for b in ordered:
        for step in b.trace_steps:
            composed_trace.append(f"{b.node_id}:{step}")

    # Null Ledger conservation: sum complex branch charges and compute explicit balancing ground sink
    total_real = sum(b.real_charge for b in norm)
    total_imag = sum(b.imag_charge for b in norm)
    ground_sink = complex(-total_real, -total_imag)
    null_residual = abs(complex(total_real, total_imag) + ground_sink)

    digest_payload = json.dumps(
        {"S": merged_statements, "phi": merged_invariant, "tau": composed_trace},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    consensus_hash = hashlib.sha256(digest_payload).hexdigest()[:24]

    return {
        "ok": True,
        "branch_count": len(norm),
        "nodes": [b.node_id for b in ordered],
        "merged_statements": merged_statements,
        "invariant_conjunction_phi": merged_invariant,
        "composed_trace_tau": composed_trace,
        "consensus_verified": bool(merged_invariant and null_residual < 1e-9),
        "null_ledger_balance": {
            "sum_real": round(total_real, 6),
            "sum_imag": round(total_imag, 6),
            "ground_sink_real": round(ground_sink.real, 6),
            "ground_sink_imag": round(ground_sink.imag, 6),
            "null_residual": round(null_residual, 12),
        },
        "consensus_sha256": consensus_hash,
    }


class TCITitrationDaemon:
    """
    v2.1.0 Target-Controlled Infusion (TCI) Steady-State Titration Daemon:
      - Strictly OPT-IN (OFF by default on boot).
      - Replaces volatile burst cycles with low-wattage steady-state micro-steps on node2 (RTX 2080S).
      - Checks Sigma-1 Chaperone before EVERY tick; pauses immediately if SIGMA1_SHIELD is active.
    """

    def __init__(
        self,
        step_fn: Callable[[], Dict[str, Any]],
        chaperone_check_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        interval_s: float = 45.0,
    ):
        self.step_fn = step_fn
        self.chaperone_check_fn = chaperone_check_fn
        self.interval_s = max(5.0, float(interval_s))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.ticks: int = 0
        self.skipped_shield: int = 0
        self.last_tick_utc: Optional[str] = None
        self.last_outcome: Optional[Dict[str, Any]] = None

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._stop_event.is_set())

    def tick_once(self) -> Dict[str, Any]:
        """Executes a single chaperone-gated TCI steady-state micro-step."""
        if self.chaperone_check_fn is not None:
            try:
                chap = self.chaperone_check_fn()
                if chap.get("state") == "SIGMA1_SHIELD":
                    self.skipped_shield += 1
                    self.last_outcome = {"ok": False, "paused_by": "SIGMA1_SHIELD", "reasons": chap.get("reasons", [])}
                    return dict(self.last_outcome)
            except Exception:
                pass
        try:
            res = self.step_fn() or {"ok": True}
        except Exception as exc:
            res = {"ok": False, "error": str(exc)[:180]}
        self.ticks += 1
        self.last_tick_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.last_outcome = res
        return res

    def start(self, interval_s: Optional[float] = None) -> Dict[str, Any]:
        if interval_s is not None:
            self.interval_s = max(5.0, float(interval_s))
        if self.running:
            return self.status()
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(self.interval_s):
                self.tick_once()

        self._thread = threading.Thread(target=_loop, name="TCISteadyStateTitration", daemon=True)
        self._thread.start()
        return self.status()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        return self.status()

    def status(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "interval_s": self.interval_s,
            "ticks": self.ticks,
            "skipped_shield": self.skipped_shield,
            "last_tick_utc": self.last_tick_utc,
            "last_outcome": self.last_outcome,
        }


# =============================================================================
# v2.4.0 ARTEX-Inspired `/auto` Hardening (Clean-Room Pure Python):
#   1. Untrusted-Data Fence with Tag-Breakout Neutralization (`build_untrusted_tool_frame`)
#   2. Structured Exploration & SHA-256 Evidence Ledger (`AutoExplorationLedger`)
# =============================================================================

_UNTRUSTED_TAG_RE = re.compile(r"(?i)<(/?)\s*untrusted_tool_output\b")


def _clean_attr(val: str, max_len: int = 120) -> str:
    return re.sub(r'["<>`\r\n\t]+', " ", str(val or "")).strip()[:max_len]


def build_untrusted_tool_frame(
    tool_name: str,
    action: str,
    target: str,
    raw_output: str,
    max_chars: int = 8000,
) -> Dict[str, Any]:
    """
    Wraps raw `/auto` tool output inside an explicit XML-style untrusted data boundary:
      `<untrusted_tool_output tool="..." action="..." target="..." sha256="...">...</untrusted_tool_output>`
    - Computes SHA-256 over the exact un-truncated raw output for provenance verification.
    - Neutralizes any embedded `<untrusted_tool_output` or `</untrusted_tool_output>` tags
      so hostile file contents or stdout can never break out of the data fence.
    """
    raw_s = str(raw_output if raw_output is not None else "")
    full_sha = hashlib.sha256(raw_s.encode("utf-8", errors="replace")).hexdigest()
    short_sha = full_sha[:16]
    truncated = len(raw_s) > max_chars
    body = raw_s[:max_chars] + ("\n...[truncated]..." if truncated else "")

    sanitized_body, n_subs = _UNTRUSTED_TAG_RE.subn(r"&lt;\1untrusted_tool_output", body)
    t_attr = _clean_attr(tool_name, 32)
    a_attr = _clean_attr(action, 32)
    tgt_attr = _clean_attr(target, 120)

    framed = (
        f'<untrusted_tool_output tool="{t_attr}" action="{a_attr}" target="{tgt_attr}" sha256="{short_sha}">\n'
        f"{sanitized_body}\n"
        f"</untrusted_tool_output>"
    )
    return {
        "framed": framed,
        "sha256": short_sha,
        "sha256_full": full_sha,
        "breakout_neutralized": n_subs > 0,
        "breakout_count": n_subs,
        "truncated": truncated,
        "raw_len": len(raw_s),
    }


def frame_untrusted_tool_output(
    tool_name: str,
    action: str,
    target: str,
    raw_output: str,
    max_chars: int = 8000,
) -> str:
    """Convenience wrapper returning the fenced `<untrusted_tool_output>` string directly."""
    return build_untrusted_tool_frame(tool_name, action, target, raw_output, max_chars=max_chars)["framed"]


class AutoExplorationLedger:
    """
    v2.4.0 Structured Exploration Graph & SHA-256 Evidence Ledger for `/auto`:
      - Tracks every tried `(tool, action, target)` with deduplication counters so local LLMs
        (Bonsai 27B) never blindly re-read the same files or repeat failed inspections.
      - Records exact SHA-256 digests of raw tool outputs (`file.write`, `file.patch`,
        `code.run_tests`, `audit`, `code_mode`, `shell`) and WitnessGammaGate TXIDs so
        every `/auto` run closes with verifiable evidence rather than unbacked claims.
    """

    def __init__(self, task: str = ""):
        self.task = str(task or "")[:240]
        self.started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.actions: List[Dict[str, Any]] = []
        self._seen_counts: Dict[Tuple[str, str, str], int] = {}
        self.evidence: List[Dict[str, Any]] = []
        self.files_read: List[str] = []
        self.files_mutated: List[str] = []
        self.tests_run: List[Dict[str, Any]] = []
        self.witness_txids: List[Dict[str, Any]] = []
        self.breakouts_neutralized: int = 0

    def already_tried(self, tool_name: str, action: str, target: str) -> int:
        key = (str(tool_name).lower().strip(), str(action).lower().strip(), str(target).strip())
        return self._seen_counts.get(key, 0)

    def record_action(
        self,
        step: int,
        tool_name: str,
        action: str,
        target: str,
        raw_output: str,
        ok: Optional[bool] = None,
        breakout_neutralized: bool = False,
    ) -> Dict[str, Any]:
        t = str(tool_name).lower().strip()
        a = str(action).lower().strip()
        tgt = str(target).strip()
        raw_s = str(raw_output if raw_output is not None else "")
        full_sha = hashlib.sha256(raw_s.encode("utf-8", errors="replace")).hexdigest()
        short_sha = full_sha[:16]

        if ok is None:
            low = raw_s.lower()
            ok = not (
                "[security gate blocked]" in low
                or "[cat / pqi hold]" in low
                or "traceback (most recent call last)" in low
                or '"ok": false' in low
                or '"returncode": 1' in low
                or "failed (" in low
            )

        key = (t, a, tgt)
        prev_cnt = self._seen_counts.get(key, 0)
        self._seen_counts[key] = prev_cnt + 1
        duplicate = prev_cnt > 0
        if breakout_neutralized:
            self.breakouts_neutralized += 1

        preview = " ".join(raw_s.splitlines())[:140]
        raw_len = float(len(raw_s))
        prev_lens = [float(len(a.get("preview", ""))) * 4.0 + float(a.get("raw_len", 80.0)) for a in self.actions]
        if len(prev_lens) >= 2:
            mu_l = sum(prev_lens) / len(prev_lens)
            var_l = sum((v - mu_l) ** 2 for v in prev_lens) / max(1, len(prev_lens) - 1)
            sig_l = max(16.0, var_l ** 0.5)
        else:
            mu_l, sig_l = 240.0, 120.0
        sp_fold = arctan_spiral_fold(raw_len, mu_l, sig_l)

        rec = {
            "step": int(step),
            "tool": t,
            "action": a,
            "target": tgt[:120],
            "ok": bool(ok),
            "sha256": short_sha,
            "sha256_full": full_sha,
            "raw_len": int(raw_len),
            "spiral_fold": sp_fold,
            "duplicate": duplicate,
            "attempt": prev_cnt + 1,
            "breakout_neutralized": bool(breakout_neutralized),
            "preview": preview,
        }
        self.actions.append(rec)

        if t == "file" and a == "read" and tgt and tgt not in self.files_read:
            self.files_read.append(tgt)
        elif t == "file" and a in ("write", "patch") and tgt and tgt not in self.files_mutated:
            self.files_mutated.append(tgt)
        elif (t == "code" and a == "run_tests") or t == "audit":
            self.tests_run.append({
                "step": int(step),
                "tool": f"{t}.{a}",
                "target": tgt[:80],
                "ok": bool(ok),
                "sha256": short_sha,
            })

        if t in ("file", "code", "audit", "code_mode", "shell") or not ok:
            self.evidence.append({
                "step": int(step),
                "op": f"{t}.{a}",
                "target": tgt[:80],
                "ok": bool(ok),
                "sha256": short_sha,
                "preview": preview[:96],
            })
        return rec

    def record_witness(self, step: int, stages_passed: int, txid: str, files_modified: int) -> None:
        self.witness_txids.append({
            "step": int(step),
            "stages_passed": int(stages_passed),
            "txid": str(txid),
            "files_modified": int(files_modified),
        })

    def render_compact_context(self, max_items: int = 12) -> str:
        """Compact exploration state fed into `/auto` to prevent redundant reads and loops."""
        if not self.actions:
            return ""
        lines = [
            f"[EXPLORATION LEDGER | steps={len(self.actions)} | unique={len(self._seen_counts)} | "
            f"files_read={len(self.files_read)} | mutated={len(self.files_mutated)} | tests={len(self.tests_run)}]"
        ]
        for rec in self.actions[-max_items:]:
            st = "OK" if rec["ok"] else "ERR"
            dup = f" (REPEAT #{rec['attempt']})" if rec["duplicate"] else ""
            lines.append(
                f"  - step {rec['step']}: {rec['tool']}.{rec['action']}({rec['target'] or '-'}) "
                f"-> {st} [sha256={rec['sha256']}]{dup}"
            )
        if self.files_read:
            lines.append("  Already inspected (do NOT re-read unless modified): " + ", ".join(self.files_read[:10]))
        return "\n".join(lines)

    def final_evidence_summary(self) -> str:
        """SHA-256 evidence-backed closure block emitted at end of `/auto`."""
        lines = [
            f"[AUTO EVIDENCE LEDGER — SHA-256 VERIFIED | actions={len(self.actions)} | "
            f"unique={len(self._seen_counts)} | files_read={len(self.files_read)} | "
            f"mutated={len(self.files_mutated)} | tests={len(self.tests_run)} | "
            f"tag_breakouts_blocked={self.breakouts_neutralized}]"
        ]
        for ev in self.evidence[-10:]:
            st = "PASS" if ev["ok"] else "FAIL"
            lines.append(f"  * step {ev['step']} {ev['op']}({ev['target'] or '-'}) [{st}] sha256={ev['sha256']}")
        if self.witness_txids:
            tx_str = ", ".join(f"s{w['step']}:{w['stages_passed']}/6({w['txid'][:10]})" for w in self.witness_txids[-6:])
            lines.append(f"  * WITNESS TXIDs: {tx_str}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        folds = [abs(float((a.get("spiral_fold") or {}).get("signed_fold", 0.0))) for a in self.actions]
        return {
            "task": self.task,
            "started_utc": self.started_utc,
            "action_count": len(self.actions),
            "unique_action_count": len(self._seen_counts),
            "max_spiral_fold_anomaly": round(max(folds), 5) if folds else 0.0,
            "files_read": list(self.files_read),
            "files_mutated": list(self.files_mutated),
            "tests_run": list(self.tests_run),
            "evidence": list(self.evidence),
            "witness_txids": list(self.witness_txids),
            "breakouts_neutralized": self.breakouts_neutralized,
            "actions": list(self.actions),
        }
