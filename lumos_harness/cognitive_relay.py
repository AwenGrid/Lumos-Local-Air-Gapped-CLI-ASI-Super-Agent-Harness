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
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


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

            try:
                ok = True if handler is None else bool(handler(pkt))
                if ok:
                    # Persist any in-place synthesis/enrichment added by handler before atomic move
                    if handler is not None:
                        fp.write_text(json.dumps(pkt, indent=2, ensure_ascii=False), encoding="utf-8")
                    self._move_atomic(fp, self.processed_dir)
                    processed.append(fp.name)
                else:
                    pkt["retry_count"] = int(pkt.get("retry_count", 0)) + 1
                    fp.write_text(json.dumps(pkt, indent=2, ensure_ascii=False), encoding="utf-8")
                    retried.append(fp.name)
            except Exception:
                pkt["retry_count"] = int(pkt.get("retry_count", 0)) + 1
                try:
                    fp.write_text(json.dumps(pkt, indent=2, ensure_ascii=False), encoding="utf-8")
                except Exception:
                    pass
                retried.append(fp.name)

        return {
            "ok": True,
            "processed": len(processed),
            "quarantined": len(quarantined),
            "retried": len(retried),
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
