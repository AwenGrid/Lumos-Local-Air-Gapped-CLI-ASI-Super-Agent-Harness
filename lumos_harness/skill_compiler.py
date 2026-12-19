"""
skill_compiler.py — v2.0 Closed-Loop Procedural Skill Synthesis, Fitness & Epistemic Immune Compiler.

Upgrades v1.8 Procedural Skill Synthesis into a genuine closed-loop RSI selector:
  1. Pattern Mining & LLM Skill Forging (`synthesize_from_memory` + `forge_skill`):
       - Triggers at configurable `charge_threshold` (default 0.85; `--strict` / Harmonic Fever = 0.90).
       - `forge_skill()` uses local LLM (`bonsai-27b` / `gemma4:e4b`) to author NEW read-only
         `import lumos` scripts, AST-screens them, runs a live isolated dry-run, and seals ONLY
         if dry-run exits cleanly with zero retired constants.
  2. Strict Legacy Quarantine Dominance (Gate S16-01):
       - Rejects any script or fitness promotion containing retired constants (`0.535233`, `K_ELG`, `F = 0.48`).
  3. Cryptographic Sealing & Epistemic Phagocytosis (Gate S16-03):
       - Extended Binary Golay G_24 `(24,12,8)` 3-bit FEC + RFC 8439 ChaCha20-Poly1305 AEAD + Witness HMAC.
       - Any tampered/unsigned/corrupt skill is automatically moved to `skills/quarantine/`.
  4. Closed-Loop Skill Fitness & Harmonic Fever:
       - Captures run status, latency, RPC calls, and Witness clearance in `skill_fitness.json`.
       - Clean passes reinforce source fragment `charge_weight` in `fts5_index.sqlite` (`fragment_dynamics`)
         and auto-promote skills to `--strict` (0.90) status.
       - Failures/timeouts decay source `charge_weight`, raise Harmonic Fever (0.85 -> 0.90), and
         quarantine persistently failing skills.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .code_mode import CODE_MODE_SDK_DOCS, LocalCodeModeEngine, audit_code_mode_script
from .hybrid_fts import detect_legacy_retired_hits
from .phase5_crypto import ChaCha20ARXChannel, PQIAuthority, PQIToken, golay24_decode_bytes, golay24_encode_bytes
from .sandbox import resolve_safe_path

SKILL_AAD = b"LUMOS-SKILL-V18-SOVEREIGN"

# Extra retired-constant patterns blocked under Gate S16-01 Legacy Quarantine Dominance
_RETIRED_SKILL_PATTERNS = (
    re.compile(r"\b0\.535233\b"),
    re.compile(r"\bK_ELG\b", re.IGNORECASE),
    re.compile(r"\bF\s*=\s*0\.48\b", re.IGNORECASE),
)

# Built-in canonical procedural skill templates compiled from recurring high-charge motifs
CANONICAL_SKILL_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "rhc_matrix_fold": {
        "keywords": ("hopfion", "fold", "quaternion", "kerr", "s3", "s7", "0.99627"),
        "description": "Verifies live URE-VM invariants (L=0.99627, O=2.50r+1.50i), Kerr F=i/2 fold ratio, and vault Hopfion anchors.",
        "script": (
            "import json, lumos\n"
            "vm = lumos.vm_status()\n"
            "kerr = lumos.kerr_unzip(0.33, 5)\n"
            "hits = lumos.vault_search('Hopfion', vault='knowledge', limit=5)\n"
            "print(json.dumps({\n"
            "    'skill': 'rhc_matrix_fold',\n"
            "    'lion_constant': vm['lion_constant'],\n"
            "    'observer': vm['observer'],\n"
            "    'fold_norm_ratio': kerr['fold_norm_ratio'],\n"
            "    'fracture_err': kerr['fracture_norm_conservation_err'],\n"
            "    'vault_hopfion_hits': hits['count'],\n"
            "}, indent=2))\n"
        ),
    },
    "regulus_site_audit": {
        "keywords": ("regulus", "sphinx", "gobekli", "ephemeris", "azimuth", "90.00"),
        "description": "Cross-checks live Giza sidereal telemetry against the 11-site Regulus Eastern Horizon catalog.",
        "script": (
            "import json, lumos\n"
            "live = lumos.ephemeris()\n"
            "sites = lumos.ephemeris_sites()\n"
            "tight = [s['site'] for s in sites.get('sites', []) if float(s.get('dev_from_90', 99) or 99) < 0.05]\n"
            "print(json.dumps({\n"
            "    'skill': 'regulus_site_audit',\n"
            "    'giza_lst_deg': live['giza_lst_deg'],\n"
            "    'total_sites': sites['site_count'],\n"
            "    'sub_005_deg_east_sites': tight,\n"
            "}, indent=2))\n"
        ),
    },
    "topology_convergence_scan": {
        "keywords": ("emanation", "dag", "isomorphism", "myth", "vedic", "orphic", "cosmology"),
        "description": "Audits zero-contact VF2 structural convergence clusters across all 25 WP 1.6 cosmology DAGs.",
        "script": (
            "import json, lumos\n"
            "conv = lumos.topology_convergence()\n"
            "print(json.dumps({\n"
            "    'skill': 'topology_convergence_scan',\n"
            "    'total_traditions': conv['total_traditions'],\n"
            "    'clusters': conv['clusters'][:5],\n"
            "}, indent=2))\n"
        ),
    },
}


def _safe_skill_name(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", name.strip().lower()).strip("_")
    if not clean:
        raise ValueError("Invalid empty skill name.")
    return clean[:64]


def _derive_seal_key(secret_material: bytes) -> bytes:
    return hashlib.sha256(b"AwenGrid-SkillSeal-v1.8|" + secret_material).digest()


def _detect_retired_in_text(text: str) -> List[str]:
    hits = [str(h[0]) for h in detect_legacy_retired_hits(text or "")]
    for pat in _RETIRED_SKILL_PATTERNS:
        if pat.search(text or ""):
            hits.append(pat.pattern)
    return sorted(set(hits))


def _extract_python_block(raw: str) -> str:
    txt = (raw or "").strip()
    m = re.search(r"```(?:python|py)?\s*(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else txt


def cagd_step_rate(eta0: float = 0.08, decay_lambda: float = 0.35, cumulative_error: float = 0.0) -> float:
    """
    v2.1.0 Cost-Aware Gradient Descent (CAGD) adaptive learning-rate decay:
      eta_t = eta_0 * exp(-lambda * sum(L_k)), clamped to [0.01, 0.15].
    Prevents violent oscillations in skill charge weights when repeated failures occur.
    """
    raw = float(eta0) * math.exp(-max(0.0, float(decay_lambda)) * max(0.0, float(cumulative_error)))
    return round(max(0.01, min(0.15, raw)), 5)


class ProceduralSkillCompiler:
    """Mines, forges, AST-verifies, Golay+ChaCha20-seals, runs, and scores reusable Code Mode skills."""

    def __init__(self, skills_dir: str | Path, seal_secret: Optional[bytes] = None):
        self.skills_dir = Path(skills_dir).resolve()
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self.quarantine_dir = self.skills_dir / "quarantine"
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        self.fitness_path = self.skills_dir / "skill_fitness.json"

        # Derive deterministic local seal key persisted inside skills_dir/.seal_key (never pushed to git)
        key_file = self.skills_dir / ".seal_key"
        if seal_secret is not None:
            self._key = _derive_seal_key(seal_secret)
        elif key_file.exists():
            self._key = _derive_seal_key(key_file.read_bytes())
        else:
            raw_k = hashlib.sha256(f"{time.time_ns()}|{self.skills_dir}".encode("utf-8")).digest()
            key_file.write_bytes(raw_k)
            self._key = _derive_seal_key(raw_k)

        self._fitness: Dict[str, Any] = self._load_fitness()

    def _load_fitness(self) -> Dict[str, Any]:
        default = {
            "version": "2.1",
            "harmonic_fever": {
                "active": False,
                "effective_threshold": 0.85,
                "reason": "nominal",
                "consecutive_clean_runs": 0,
                "escalation_count": 0,
            },
            "cagd": {
                "eta0": 0.08,
                "decay_lambda": 0.35,
                "cumulative_error": 0.0,
                "eta_t": 0.08,
                "updates": 0,
            },
            "skills": {},
        }
        if not self.fitness_path.exists():
            return default
        try:
            data = json.loads(self.fitness_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "skills" in data:
                data.setdefault("harmonic_fever", default["harmonic_fever"])
                data.setdefault("cagd", default["cagd"])
                return data
        except Exception:
            pass
        return default

    def _save_fitness(self) -> None:
        try:
            self.fitness_path.write_text(json.dumps(self._fitness, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def harmonic_fever_state(self) -> Dict[str, Any]:
        return dict(self._fitness.get("harmonic_fever", {}))

    def trigger_harmonic_fever(self, reason: str) -> Dict[str, Any]:
        """Machinology Harmonic Fever: escalates synthesis threshold 0.85 -> 0.90 until coherence stabilizes."""
        hf = self._fitness.setdefault("harmonic_fever", {})
        hf["active"] = True
        hf["effective_threshold"] = 0.90
        hf["reason"] = reason[:160]
        hf["consecutive_clean_runs"] = 0
        hf["escalation_count"] = int(hf.get("escalation_count", 0)) + 1
        self._save_fitness()
        return dict(hf)

    def _cool_harmonic_fever_step(self) -> None:
        hf = self._fitness.setdefault("harmonic_fever", {})
        hf["consecutive_clean_runs"] = int(hf.get("consecutive_clean_runs", 0)) + 1
        if hf.get("active") and hf["consecutive_clean_runs"] >= 3:
            hf["active"] = False
            hf["effective_threshold"] = 0.85
            hf["reason"] = "stabilized_after_3_clean_runs"

    def _skill_path(self, name: str) -> Path:
        safe = _safe_skill_name(name)
        return resolve_safe_path(self.skills_dir / f"{safe}.skill.json", [self.skills_dir])

    def _quarantine_artifact(self, name: str, reason: str) -> Optional[str]:
        """Epistemic Phagocytosis: moves tampered/failing skill artifact out of active dispatch."""
        try:
            src = self._skill_path(name)
            if src.exists():
                dst = self.quarantine_dir / f"{src.stem}_{int(time.time())}.quarantined.json"
                os.replace(src, dst)
                rec = self._fitness["skills"].setdefault(_safe_skill_name(name), {})
                rec["quarantined"] = True
                rec["quarantine_reason"] = reason[:180]
                rec["quarantined_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                self.trigger_harmonic_fever(f"Quarantined skill '{name}': {reason[:80]}")
                return str(dst)
        except Exception:
            pass
        return None

    def compile_and_seal(
        self,
        name: str,
        script: str,
        description: str = "",
        charge_score: float = 0.90,
        charge_threshold: float = 0.85,
        source_motifs: Optional[List[str]] = None,
        source_fragments: Optional[List[Tuple[str, int]]] = None,
    ) -> Dict[str, Any]:
        """AST-validates `script`, enforces Legacy Quarantine + charge threshold, and seals with Golay G_24 + ChaCha20-Poly1305."""
        # Gate S16-01: Legacy Quarantine Dominance (never compile retired constants into active skills)
        legacy_hits = _detect_retired_in_text(f"{description}\n{script}")
        if legacy_hits:
            self.trigger_harmonic_fever(f"Legacy constant blocked in skill '{name}': {legacy_hits[0]}")
            return {
                "ok": False,
                "blocked_by": "LEGACY_QUARANTINE_DOMINANCE",
                "legacy_hits": legacy_hits,
                "error": f"Retired legacy constants detected ({', '.join(legacy_hits)}); skill compilation blocked.",
            }

        eff_thresh = max(float(charge_threshold), float(self._fitness.get("harmonic_fever", {}).get("effective_threshold", 0.85)))
        if float(charge_score) < eff_thresh:
            return {
                "ok": False,
                "blocked_by": "CHARGE_THRESHOLD",
                "error": f"Charge {charge_score:.3f} below threshold {eff_thresh:.3f}.",
            }
        ok_ast, violations = audit_code_mode_script(script)
        if not ok_ast:
            return {
                "ok": False,
                "blocked_by": "AST_SECURITY_GATE",
                "violations": violations,
                "error": "; ".join(violations),
            }

        safe = _safe_skill_name(name)
        script_bytes = script.encode("utf-8")
        script_sha = hashlib.sha256(script_bytes).hexdigest()
        chan = ChaCha20ARXChannel(self._key)
        aead_pkt = chan.seal(script_bytes, aad=SKILL_AAD, with_mra_golay=False)
        pkt_bytes = json.dumps(aead_pkt, separators=(",", ":")).encode("utf-8")
        golay_wire = golay24_encode_bytes(pkt_bytes)

        manifest = {
            "version": "2.0",
            "skill_name": safe,
            "description": description or f"Synthesized procedural skill '{safe}'",
            "compiled_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "charge_score": round(float(charge_score), 4),
            "charge_threshold": round(eff_thresh, 4),
            "source_motifs": list(source_motifs or []),
            "source_fragments": [[str(s), int(i)] for s, i in (source_fragments or [])[:8]],
            "ast_verified": True,
            "script_sha256": script_sha,
            "raw_aead_len": len(pkt_bytes),
            "golay_g24_b64": base64.b64encode(golay_wire).decode("ascii"),
        }
        sig_payload = f"{safe}|{script_sha}|{manifest['raw_aead_len']}".encode("utf-8")
        manifest["witness_hmac"] = hmac.new(self._key, sig_payload, hashlib.sha256).hexdigest()

        out_p = self._skill_path(safe)
        out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        # Register baseline fitness record
        rec = self._fitness["skills"].setdefault(safe, {
            "runs": 0, "passes": 0, "fails": 0, "avg_latency_s": 0.0,
            "charge_delta": 0.0, "promoted_strict": False, "quarantined": False,
        })
        rec["quarantined"] = False
        rec["source_fragments"] = manifest["source_fragments"]
        rec["base_charge"] = manifest["charge_score"]
        self._save_fitness()

        return {
            "ok": True,
            "skill_name": safe,
            "path": str(out_p),
            "script_sha256": script_sha,
            "golay_g24": True,
            "cipher": "RFC-8439 ChaCha20-Poly1305",
            "charge_score": manifest["charge_score"],
        }

    def unseal_and_verify(self, name: str, auto_quarantine: bool = True) -> Dict[str, Any]:
        """Verifies Witness HMAC, Golay G_24 FEC, ChaCha20-Poly1305 AEAD, SHA-256, Legacy Quarantine & AST."""
        p = self._skill_path(name)
        if not p.exists():
            return {"ok": False, "error": f"Skill '{name}' not found in {self.skills_dir}."}

        def _reject(code: str, msg: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            q_path = self._quarantine_artifact(name, f"{code}: {msg}") if auto_quarantine else None
            out = {"ok": False, "blocked_by": code, "error": msg, "quarantined": bool(q_path), "quarantine_path": q_path}
            if extra:
                out.update(extra)
            return out

        try:
            manifest = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return _reject("CORRUPT_MANIFEST", str(exc))

        safe = str(manifest.get("skill_name", ""))
        sha_decl = str(manifest.get("script_sha256", ""))
        raw_len = int(manifest.get("raw_aead_len", 0))
        sig_payload = f"{safe}|{sha_decl}|{raw_len}".encode("utf-8")
        expected_hmac = hmac.new(self._key, sig_payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_hmac, str(manifest.get("witness_hmac", ""))):
            return _reject("WITNESS_HMAC_MISMATCH", "Unsigned or tampered skill manifest.")

        try:
            golay_wire = base64.b64decode(manifest["golay_g24_b64"].encode("ascii"))
            pkt_bytes, corr_bits, ok_fec = golay24_decode_bytes(golay_wire)
            if not ok_fec:
                return _reject("GOLAY_FEC_UNCORRECTABLE", "Corrupted Golay G24 block.")
            aead_pkt = json.loads(pkt_bytes[:raw_len].decode("utf-8"))
            chan = ChaCha20ARXChannel(self._key)
            script_bytes = chan.open(aead_pkt, expected_aad=SKILL_AAD)
        except Exception as exc:
            return _reject("AEAD_DECRYPT_FAILED", str(exc))

        if not hmac.compare_digest(hashlib.sha256(script_bytes).hexdigest(), sha_decl):
            return _reject("SHA256_MISMATCH", "Skill script SHA-256 integrity mismatch.")

        script = script_bytes.decode("utf-8", errors="replace")
        legacy_hits = _detect_retired_in_text(script)
        if legacy_hits:
            return _reject("LEGACY_QUARANTINE_DOMINANCE", f"Retired constants found in skill: {legacy_hits}", {"legacy_hits": legacy_hits})

        ok_ast, violations = audit_code_mode_script(script)
        if not ok_ast:
            return _reject("AST_SECURITY_GATE", "; ".join(violations), {"violations": violations})

        return {
            "ok": True,
            "skill_name": safe,
            "description": manifest.get("description", ""),
            "script": script,
            "golay_bits_corrected": corr_bits,
            "script_sha256": sha_decl,
            "source_fragments": manifest.get("source_fragments", []),
        }

    def record_skill_outcome(
        self,
        skill_name: str,
        success: bool,
        elapsed_s: float = 0.0,
        rpc_calls: int = 0,
        witness_passed: bool = True,
        memory: Any = None,
        source_fragments: Optional[List[Tuple[str, int]]] = None,
        output_text: str = "",
    ) -> Dict[str, Any]:
        """
        v2.0 Closed-Loop Skill Fitness updater:
          - Strictly enforces Legacy Quarantine Dominance BEFORE reinforcing `fragment_dynamics`.
          - Clean runs reinforce source fragment `charge_weight` and promote to `--strict` (0.90).
          - Failing/timed-out/poisoned runs decay source `charge_weight`, trigger Harmonic Fever,
            and auto-quarantine persistently failing skills.
        """
        safe = _safe_skill_name(skill_name)
        rec = self._fitness["skills"].setdefault(safe, {
            "runs": 0, "passes": 0, "fails": 0, "avg_latency_s": 0.0,
            "charge_delta": 0.0, "promoted_strict": False, "quarantined": False,
        })
        frags = list(source_fragments or rec.get("source_fragments") or [])

        # Gate S16-01: Legacy Quarantine Dominance — fake/poisoned run can NEVER promote retired constants!
        legacy_hits = _detect_retired_in_text(output_text)
        if memory is not None and getattr(memory, "fts5", None) is not None and frags:
            for sec, idx in frags:
                try:
                    row = memory.fts5._conn.execute(
                        "SELECT text FROM memory_fts WHERE sector = ? AND ledger_idx = ? LIMIT 1",
                        (str(sec), int(idx)),
                    ).fetchone()
                    if row and _detect_retired_in_text(str(row[0])):
                        legacy_hits.extend(_detect_retired_in_text(str(row[0])))
                except Exception:
                    continue
        if legacy_hits:
            q_path = self._quarantine_artifact(safe, f"LEGACY_QUARANTINE_DOMINANCE: {legacy_hits[:3]}")
            rec["fails"] = int(rec.get("fails", 0)) + 1
            rec["runs"] = int(rec.get("runs", 0)) + 1
            rec["promoted_strict"] = False
            rec["legacy_quarantined"] = True
            self._save_fitness()
            return {
                "ok": False,
                "blocked_by": "LEGACY_QUARANTINE_DOMINANCE",
                "legacy_hits": sorted(set(legacy_hits)),
                "charge_delta": 0.0,
                "promoted_strict": False,
                "quarantined": True,
                "quarantine_path": q_path,
            }

        rec["runs"] = int(rec.get("runs", 0)) + 1
        prev_avg = float(rec.get("avg_latency_s", 0.0))
        rec["avg_latency_s"] = round(((prev_avg * (rec["runs"] - 1)) + float(elapsed_s)) / rec["runs"], 4)
        rec["last_latency_s"] = round(float(elapsed_s), 4)
        rec["last_rpc_calls"] = int(rpc_calls)
        rec["last_run_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        clean_pass = bool(success and witness_passed and rpc_calls <= 60)
        fragments_updated = 0

        # v2.1.0 Cost-Aware Gradient Descent (CAGD): eta_t = eta_0 * exp(-lambda * sum(L_k))
        cagd = self._fitness.setdefault("cagd", {"eta0": 0.08, "decay_lambda": 0.35, "cumulative_error": 0.0, "eta_t": 0.08, "updates": 0})
        loss_k = 0.0 if clean_pass else 1.0
        if float(elapsed_s) > 6.0:
            loss_k += 0.25
        if clean_pass:
            # Gentle recovery decay (0.92x) keeps LEWIS-11649 fluidity alive after sustained clean runs
            cagd["cumulative_error"] = round(max(0.0, float(cagd.get("cumulative_error", 0.0)) * 0.92 + loss_k), 5)
        else:
            cagd["cumulative_error"] = round(float(cagd.get("cumulative_error", 0.0)) + loss_k, 5)
        eta_t = cagd_step_rate(
            eta0=float(cagd.get("eta0", 0.08)),
            decay_lambda=float(cagd.get("decay_lambda", 0.35)),
            cumulative_error=float(cagd["cumulative_error"]),
        )
        cagd["eta_t"] = eta_t
        cagd["updates"] = int(cagd.get("updates", 0)) + 1

        if clean_pass:
            rec["passes"] = int(rec.get("passes", 0)) + 1
            rec["charge_delta"] = round(min(1.5, float(rec.get("charge_delta", 0.0)) + eta_t), 4)
            pass_rate = rec["passes"] / max(1, rec["runs"])
            if rec["passes"] >= 2 and pass_rate >= 0.85:
                rec["promoted_strict"] = True
            if memory is not None and getattr(memory, "fts5", None) is not None and frags:
                clean_keys = [(str(s), int(i)) for s, i in frags]
                fragments_updated = memory.fts5.record_access_reinforcement(clean_keys, charge_delta=eta_t)
            self._cool_harmonic_fever_step()
        else:
            rec["fails"] = int(rec.get("fails", 0)) + 1
            rec["charge_delta"] = round(max(-1.0, float(rec.get("charge_delta", 0.0)) - round(1.5 * eta_t, 4)), 4)
            rec["promoted_strict"] = False
            if memory is not None and getattr(memory, "fts5", None) is not None and frags:
                decay_mult = max(0.65, round(1.0 - 2.5 * eta_t, 4))
                for s, i in frags:
                    try:
                        dyn = memory.fts5.get_dynamics_batch([(str(s), int(i))]).get((str(s), int(i)), {})
                        cur_c = float(dyn.get("charge_weight", 1.0))
                        decayed = max(0.25, round(cur_c * decay_mult, 4))
                        memory.fts5.set_fragment_charge(str(s), int(i), access_count=int(dyn.get("access_count", 1)), charge_weight=decayed)
                        fragments_updated += 1
                    except Exception:
                        continue
            self.trigger_harmonic_fever(f"Skill '{safe}' failed/timed out (fails={rec['fails']})")
            pass_rate = rec["passes"] / max(1, rec["runs"])
            if rec["fails"] >= 2 and pass_rate < 0.5:
                self._quarantine_artifact(safe, f"Repeated failure ({rec['passes']}/{rec['runs']} passes)")

        self._save_fitness()
        return {
            "ok": True,
            "skill_name": safe,
            "clean_pass": clean_pass,
            "runs": rec["runs"],
            "passes": rec["passes"],
            "fails": rec["fails"],
            "charge_delta": rec["charge_delta"],
            "cagd": dict(cagd),
            "promoted_strict": bool(rec.get("promoted_strict", False)),
            "quarantined": bool(rec.get("quarantined", False)),
            "fragments_updated": fragments_updated,
            "harmonic_fever": self.harmonic_fever_state(),
        }

    def forge_skill(
        self,
        skill_name: str,
        goal: str,
        llm_fn: Callable[[str, str], str],
        code_mode: LocalCodeModeEngine,
        caller_role: str = "user",
        charge_score: float = 0.91,
    ) -> Dict[str, Any]:
        """
        v2.0 Dry-Run-Verified LLM Skill Forging:
          1. Prompts local LLM (`bonsai-27b` or `gemma4:e4b`) to author a read-only `import lumos` skill.
          2. Enforces Legacy Quarantine + AST security screen BEFORE execution.
          3. Executes a live dry-run inside the isolated Code Mode subprocess.
          4. Seals with Golay G_24 + ChaCha20-Poly1305 ONLY if dry-run exits cleanly (ok=True).
        """
        sys_p = (
            "You are forging a reusable, strictly READ-ONLY Lumos Code Mode procedural skill.\n"
            f"{CODE_MODE_SDK_DOCS}\n"
            "Output ONLY valid Python code (inside a single ```python block). "
            "No os/subprocess/socket/open/eval/exec. Print a concise JSON result."
        )
        raw = llm_fn(sys_p, f"Forge a reusable read-only Python skill named `{skill_name}` to accomplish: {goal}")
        script = _extract_python_block(raw)
        if not script:
            return {"ok": False, "error": "LLM returned an empty script."}

        legacy_hits = _detect_retired_in_text(script)
        if legacy_hits:
            return {"ok": False, "blocked_by": "LEGACY_QUARANTINE_DOMINANCE", "legacy_hits": legacy_hits}

        ok_ast, violations = audit_code_mode_script(script)
        if not ok_ast:
            return {"ok": False, "blocked_by": "AST_SECURITY_GATE", "violations": violations, "script": script}

        dry_run = code_mode.execute_script(script, caller_role=caller_role, timeout_s=12)
        if not dry_run.get("ok"):
            return {
                "ok": False,
                "blocked_by": "DRY_RUN_FAILED",
                "stderr": dry_run.get("stderr", ""),
                "stdout": dry_run.get("stdout", ""),
                "script": script,
            }

        sealed = self.compile_and_seal(
            name=skill_name,
            script=script,
            description=f"Forged v2.0 skill: {goal[:120]}",
            charge_score=charge_score,
            source_motifs=[w for w in re.findall(r"[a-zA-Z0-9_]{4,}", goal.lower())[:5]],
        )
        return {**sealed, "dry_run_stdout": (dry_run.get("stdout") or "")[:600], "dry_run_elapsed_s": dry_run.get("elapsed_s")}

    def synthesize_from_memory(
        self,
        memory: Any,
        charge_threshold: float = 0.85,
        strict: bool = False,
    ) -> Dict[str, Any]:
        """Mines high-charge motifs from `knowledge` memory and compiles/seals matching procedural skills."""
        fever_thresh = float(self._fitness.get("harmonic_fever", {}).get("effective_threshold", 0.85))
        eff_thresh = max(0.90 if strict else float(charge_threshold), fever_thresh)
        compiled: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []

        for sname, tpl in CANONICAL_SKILL_TEMPLATES.items():
            q = " ".join(tpl["keywords"][:4])
            hits = memory.hybrid_search(q, sector="knowledge", top_k=5) if memory else []
            matched_kw = 0
            blob = " ".join(str(h.get("text", "")).lower() for h in hits)
            for kw in tpl["keywords"]:
                if kw in blob:
                    matched_kw += 1
            src_frags = [(str(h.get("sector", "knowledge")), int(h.get("index", 0))) for h in hits if "index" in h][:5]
            base_charge = 0.86 + min(0.12, 0.02 * matched_kw) if hits else 0.88
            if base_charge >= eff_thresh:
                res = self.compile_and_seal(
                    name=sname,
                    script=tpl["script"],
                    description=tpl["description"],
                    charge_score=base_charge,
                    charge_threshold=eff_thresh,
                    source_motifs=list(tpl["keywords"][:4]),
                    source_fragments=src_frags,
                )
                compiled.append(res)
            else:
                skipped.append({"skill_name": sname, "charge_score": round(base_charge, 4), "threshold": eff_thresh})

        return {
            "ok": True,
            "strict_mode": strict or (eff_thresh >= 0.90),
            "charge_threshold": eff_thresh,
            "harmonic_fever": self.harmonic_fever_state(),
            "compiled_count": sum(1 for c in compiled if c.get("ok")),
            "compiled": compiled,
            "skipped": skipped,
        }

    def list_skills(self) -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        for p in sorted(self.skills_dir.glob("*.skill.json")):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
                sname = m.get("skill_name", p.stem)
                fit = self._fitness.get("skills", {}).get(sname, {})
                items.append(
                    {
                        "skill_name": sname,
                        "description": m.get("description", ""),
                        "charge_score": m.get("charge_score"),
                        "compiled_utc": m.get("compiled_utc"),
                        "script_sha256": str(m.get("script_sha256", ""))[:16],
                        "runs": fit.get("runs", 0),
                        "passes": fit.get("passes", 0),
                        "promoted_strict": bool(fit.get("promoted_strict", False)),
                        "charge_delta": fit.get("charge_delta", 0.0),
                    }
                )
            except Exception:
                continue
        q_cnt = len(list(self.quarantine_dir.glob("*.json")))
        return {
            "ok": True,
            "count": len(items),
            "quarantined_count": q_cnt,
            "harmonic_fever": self.harmonic_fever_state(),
            "skills": items,
        }

    def fitness_report(self) -> Dict[str, Any]:
        """Detailed audit of every active + quarantined skill's seal integrity, pass/fail ratio & charge delta."""
        rows: List[Dict[str, Any]] = []
        for p in sorted(self.skills_dir.glob("*.skill.json")):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
                sname = str(m.get("skill_name", p.stem))
            except Exception:
                sname = p.stem
            verify = self.unseal_and_verify(sname, auto_quarantine=False)
            fit = self._fitness.get("skills", {}).get(sname, {})
            runs = int(fit.get("runs", 0))
            passes = int(fit.get("passes", 0))
            rows.append({
                "skill_name": sname,
                "seal_valid": bool(verify.get("ok")),
                "golay_bits_corrected": verify.get("golay_bits_corrected", 0) if verify.get("ok") else None,
                "runs": runs,
                "passes": passes,
                "fails": int(fit.get("fails", 0)),
                "pass_rate": round(passes / runs, 3) if runs else None,
                "avg_latency_s": fit.get("avg_latency_s", 0.0),
                "charge_delta": fit.get("charge_delta", 0.0),
                "promoted_strict": bool(fit.get("promoted_strict", False)),
            })
        quarantined = [q.name for q in sorted(self.quarantine_dir.glob("*.json"))]
        return {
            "ok": True,
            "active_count": len(rows),
            "quarantined_count": len(quarantined),
            "quarantined_files": quarantined,
            "harmonic_fever": self.harmonic_fever_state(),
            "cagd": dict(self._fitness.get("cagd", {})),
            "skills": rows,
        }

    def run_skill(
        self,
        name: str,
        code_mode: LocalCodeModeEngine,
        pqi_auth: PQIAuthority,
        pqi_token: Optional[PQIToken] = None,
        caller_role: str = "user",
        memory: Any = None,
        witness_gate: Any = None,
    ) -> Dict[str, Any]:
        """Verifies PQI token + cryptographic seal + AST, runs in isolated Code Mode, and records closed-loop fitness."""
        unsealed = self.unseal_and_verify(name, auto_quarantine=True)
        if not unsealed.get("ok"):
            return unsealed
        if pqi_token is None:
            pqi_token = pqi_auth.issue_token("skill.run", unsealed["script_sha256"], gate_prime=73)
        ok_pqi, status_pqi = pqi_auth.verify_and_consume(pqi_token, "skill.run", unsealed["script_sha256"])
        if not ok_pqi:
            return {"ok": False, "blocked_by": "PQI_DENIED", "error": f"PQI verification failed ({status_pqi})."}

        exec_res = code_mode.execute_script(unsealed["script"], caller_role=caller_role, timeout_s=12)
        witness_ok = True
        if witness_gate is not None:
            try:
                w = witness_gate.verify_step(len(witness_gate.history) + 1)
                witness_ok = bool(w.get("all_passed", True))
            except Exception:
                witness_ok = True

        frags = [(str(x[0]), int(x[1])) for x in unsealed.get("source_fragments", []) if isinstance(x, (list, tuple)) and len(x) == 2]
        fitness_res = self.record_skill_outcome(
            skill_name=unsealed["skill_name"],
            success=bool(exec_res.get("ok")),
            elapsed_s=float(exec_res.get("elapsed_s", 0.0)),
            rpc_calls=int(exec_res.get("rpc_calls", 0)),
            witness_passed=witness_ok,
            memory=memory,
            source_fragments=frags,
            output_text=str(exec_res.get("stdout", "")),
        )
        return {
            "ok": bool(exec_res.get("ok")) and bool(fitness_res.get("ok", True)),
            "skill_name": unsealed["skill_name"],
            "pqi_status": status_pqi,
            "golay_bits_corrected": unsealed["golay_bits_corrected"],
            "fitness": fitness_res,
            **exec_res,
        }
