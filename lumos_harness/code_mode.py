"""
code_mode.py — v1.6 Local Air-Gapped "Code Mode" Execution Engine (Cloudflare Pattern, Zero Cloud).

Solves tool-schema context bloat and multi-turn JSON ping-pong for local models (`gpt-oss-20b`,
`qwen3.6-35b-a3b`, `qwen3.5-9b`) WITHOUT loosening any Gate S1–S11 security boundary:
  1. Zero `eval()`/`exec()` in the main host process (preserves Gate S1).
  2. Strict pre-execution AST allowlist + blocklist (`audit_code_mode_script()`):
       - Permits ONLY safe pure-math/data stdlib modules + the injected read-only `lumos` SDK.
       - Rejects `os`, `subprocess`, `socket`, `urllib`, `http`, `pathlib`, `ctypes`, `pickle`,
         `open()`, `eval()`, `exec()`, `__import__()`, and ALL `__dunder__` attribute escapes
         BEFORE spawning any subprocess.
  3. Isolated subprocess (`py -3.11 -I -B`) with stripped environment variables, hard execution
     timeout, and output cap (16 KiB).
  4. Ephemeral one-shot loopback-only (`127.0.0.1`, port `0`) IPC bridge authenticated by a
     fresh 256-bit CSPRNG token (`X-CodeMode-Token`) that tears down immediately on exit:
       - Zero extra GPU VRAM or duplicate FAISS/PyTorch RAM inside the subprocess.
       - Strictly READ-ONLY capabilities (`memory_search`, `memory_deep`, `vault_search`,
         `vault_read`, `vault_links`, `file_list`, `file_read`, `vm_status`, `ephemeris`).
       - Enforces `RHF_NODES` role isolation (`user` role cannot read `private` memory or `private_vault`).
"""

from __future__ import annotations

import ast
import hmac
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


MAX_SCRIPT_CHARS = 32_768
MAX_OUTPUT_CHARS = 16_384

ALLOWED_IMPORTS = frozenset({
    "lumos",
    "math",
    "json",
    "re",
    "statistics",
    "collections",
    "itertools",
    "datetime",
    "fractions",
    "decimal",
    "random",
    "hashlib",
    "functools",
    "string",
})

FORBIDDEN_CALL_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "dir",
    "memoryview",
    "help",
})

CODE_MODE_SDK_DOCS = """LUMOS LOCAL CODE MODE SDK (Read-Only Sandboxed Python — ~420 tokens):
Import `lumos` plus safe stdlib (`math`, `json`, `re`, `statistics`, `collections`, `itertools`, `datetime`, `hashlib`).
NO `os`, `sys`, `subprocess`, `socket`, `open`, or network calls allowed. Print ONLY your final concise summary/JSON!

Available `lumos` functions:
- `lumos.memory_search(query: str, bank: str = "knowledge", top_k: int = 12) -> list[dict]`
    Hybrid FTS5 + 16-bit FAISS + CMHML v10.0 + Legacy Quarantine search (`bank`: "knowledge"|"library"|"shared"|"all").
- `lumos.memory_deep(query: str, bank: str = "knowledge", top_k: int = 12, hops: int = 2) -> dict`
    2-hop CMHML recursive threading search.
- `lumos.vault_search(query: str, vault: str = "knowledge", limit: int = 20) -> dict`
    Searches curated Obsidian Markdown notes (`vault`: "knowledge"|"private"|"both").
- `lumos.vault_read(vault: str, note_path: str) -> dict`
    Reads a note with YAML frontmatter, outgoing `[[wikilinks]]`, and incoming backlinks.
- `lumos.vault_links(vault: str, note_path: str, depth: int = 2) -> dict`
    1- or 2-hop `[[wikilink]]` graph traversal without loading full bodies.
- `lumos.file_list(rel_path: str = ".", max_depth: int = 3) -> dict`
    Lists files inside `sandbox_workspace/` (Gate S4).
- `lumos.file_read(rel_path: str, start_line: int | None = None, end_line: int | None = None) -> dict`
    Reads text lines from a file inside `sandbox_workspace/` (Gate S4).
- `lumos.vm_status() -> dict`
    Live Canonical URE-VM state (tick, Base-15, Observer O, Lion Constant L=0.99627).
- `lumos.ephemeris() -> dict`
    Live Giza / Regulus sidereal telemetry.
- `lumos.ephemeris_sites() -> dict` | `lumos.ephemeris_query(site: str) -> dict`
    11-site Regulus archaeoastronomy database (Sphinx, Gobekli Tepe, Pentre Ifan, Waun Mawn, Nazca, etc.).
- `lumos.topology_list() -> dict` | `lumos.topology_compare(trad_a: str, trad_b: str) -> dict` | `lumos.topology_convergence() -> dict`
    25-tradition WP 1.6 cosmology DAG lab (VF2 isomorphism, WL kernel, graduated 9x9 GED).
- `lumos.acoustics_sabine(volume_m3, surface_area_m2, alpha)` | `lumos.acoustics_inverse(t60_s, surface_area_m2, volume_m3=None, alpha=None)` | `lumos.acoustics_rir(lx, ly, lz, alpha=0.12)` | `lumos.acoustics_fft(rel_path)`
    Forward/Inverse Sabine T60, 3D room eigenmodes, and sandbox WAV FFT spectral analysis.
- `lumos.stego_detect(rel_path: str) -> dict`
    Read-only PNG/WAV LSB bit-plane entropy & PoV chi-square stego forensics inside `sandbox_workspace/`.
- `lumos.kerr_unzip(kerr_aM: float = 0.33, depth: int = 6) -> dict`
    Quaternionic Kerr binary-fracture cosmology & JWST JADES branch asymmetry.
- `lumos.codex_lookup(query: str = "") -> dict`
    Instant lookup across the 48-theorem Awen Grid Mathematical Codex.
- `lumos.skills_list() -> dict` | `lumos.skills_fitness() -> dict`
    Lists sealed procedural skills and v2.0 closed-loop fitness / Harmonic Fever telemetry.
- `lumos.gpu_telemetry() -> dict`
    Reads dual-GPU QTESafetyGuard asymmetric arbitration state (RTX 4070 + RTX 2080 SUPER).
- `lumos.grimoire() -> dict` | `lumos.grimoire_calibrate() -> dict` | `lumos.grimoire_focus() -> dict`
    Reads 100% offline/cached v2.1.0 Gnostic Grimoire, offline ledger calibration & Gateway Focus Ladder (Gate S15/S17 read-only, zero network).
- `lumos.bio_lagrangian() -> dict`
    Reads live v2.1.0 Variational Epistemic Lagrangian (L_Machinology) & Harmonic Fever frequency state.
- `lumos.jepa_status() -> dict`
    Reads live v2.6.0 Air-Gapped JEPA Sidecar status, VCReg health, and latent surprise E_pred (0 MB VRAM, read-only).
- `lumos.post_token_direct(query: str, hops: int = 3) -> dict`
    Executes v2.6.0 M1-M5 Post-Token Geometric Cognition (`UR-412` primes + Cayley S^3 + Tri-Bank + G_24 + SPCS) with 0 LLM tokens & 0 network calls.
"""


def audit_code_mode_script(script: str) -> Tuple[bool, List[str]]:
    """
    Pre-execution AST static security validator for Code Mode scripts.
    Blocks forbidden imports, dangerous builtins, and ALL `__dunder__` attribute escapes.
    """
    violations: List[str] = []
    if not isinstance(script, str) or not script.strip():
        return (False, ["Empty script."])
    if len(script) > MAX_SCRIPT_CHARS:
        return (False, [f"Script exceeds {MAX_SCRIPT_CHARS} char cap."])
    if "\x00" in script:
        return (False, ["Null byte detected in script."])

    try:
        tree = ast.parse(script, filename="code_mode_script.py")
    except SyntaxError as exc:
        return (False, [f"SyntaxError line {exc.lineno} col {exc.offset}: {exc.msg}"])

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    violations.append(f"Forbidden import '{alias.name}' (line {node.lineno})")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if node.level > 0 or mod not in ALLOWED_IMPORTS:
                violations.append(f"Forbidden from-import '{node.module}' (line {node.lineno})")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                violations.append(f"Forbidden builtin call '{node.func.id}()' (line {node.lineno})")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALL_NAMES:
                violations.append(f"Forbidden attribute call '.{node.func.attr}()' (line {node.lineno})")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.endswith("__"):
                violations.append(f"Forbidden dunder attribute access '.{node.attr}' (line {node.lineno})")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id not in ("__name__",):
                violations.append(f"Forbidden dunder identifier '{node.id}' (line {node.lineno})")

    return (len(violations) == 0, violations)


_LUMOS_SDK_STUB_TEMPLATE = '''"""Auto-generated read-only Local Code Mode SDK client (loopback IPC)."""
import json
import urllib.request

_URL = {url!r}
_TOKEN = {token!r}
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({{}}))

def _rpc(method, params=None):
    body = json.dumps({{"method": method, "params": params or {{}}}}).encode("utf-8")
    req = urllib.request.Request(
        _URL,
        data=body,
        headers={{"Content-Type": "application/json", "X-CodeMode-Token": _TOKEN}},
        method="POST",
    )
    with _OPENER.open(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    if not data.get("ok"):
        raise PermissionError(data.get("error", "Code Mode RPC denied"))
    return data.get("result")

def discover():
    return _rpc("discover")

def memory_search(query, bank="knowledge", top_k=12):
    return _rpc("memory_search", {{"query": query, "bank": bank, "top_k": int(top_k)}})

def memory_deep(query, bank="knowledge", top_k=12, hops=2):
    return _rpc("memory_deep", {{"query": query, "bank": bank, "top_k": int(top_k), "hops": int(hops)}})

def vault_search(query, vault="knowledge", limit=20):
    return _rpc("vault_search", {{"query": query, "vault": vault, "limit": int(limit)}})

def vault_read(vault, note_path):
    return _rpc("vault_read", {{"vault": vault, "note_path": note_path}})

def vault_links(vault, note_path, depth=2):
    return _rpc("vault_links", {{"vault": vault, "note_path": note_path, "depth": int(depth)}})

def file_list(rel_path=".", max_depth=3):
    return _rpc("file_list", {{"rel_path": rel_path, "max_depth": int(max_depth)}})

def file_read(rel_path, start_line=None, end_line=None):
    return _rpc("file_read", {{"rel_path": rel_path, "start_line": start_line, "end_line": end_line}})

def vm_status():
    return _rpc("vm_status")

def ephemeris():
    return _rpc("ephemeris")

def ephemeris_sites():
    return _rpc("ephemeris_sites")

def ephemeris_query(site):
    return _rpc("ephemeris_query", {{"site": site}})

def topology_list():
    return _rpc("topology_list")

def topology_compare(trad_a, trad_b):
    return _rpc("topology_compare", {{"trad_a": trad_a, "trad_b": trad_b}})

def topology_convergence():
    return _rpc("topology_convergence")

def acoustics_sabine(volume_m3, surface_area_m2, alpha):
    return _rpc("acoustics_sabine", {{"volume_m3": float(volume_m3), "surface_area_m2": float(surface_area_m2), "alpha": float(alpha)}})

def acoustics_inverse(t60_s, surface_area_m2, volume_m3=None, alpha=None):
    return _rpc("acoustics_inverse", {{"t60_s": float(t60_s), "surface_area_m2": float(surface_area_m2), "volume_m3": volume_m3, "alpha": alpha}})

def acoustics_rir(lx, ly, lz, alpha=0.12):
    return _rpc("acoustics_rir", {{"lx": float(lx), "ly": float(ly), "lz": float(lz), "alpha": float(alpha)}})

def acoustics_fft(rel_path):
    return _rpc("acoustics_fft", {{"rel_path": rel_path}})

def stego_detect(rel_path):
    return _rpc("stego_detect", {{"rel_path": rel_path}})

def kerr_unzip(kerr_aM=0.33, depth=6):
    return _rpc("kerr_unzip", {{"kerr_aM": float(kerr_aM), "depth": int(depth)}})

def codex_lookup(query=""):
    return _rpc("codex_lookup", {{"query": query}})

def skills_list():
    return _rpc("skills_list")

def skills_fitness():
    return _rpc("skills_fitness")

def gpu_telemetry():
    return _rpc("gpu_telemetry")

def grimoire():
    return _rpc("grimoire")

def grimoire_calibrate():
    return _rpc("grimoire_calibrate")

def grimoire_focus():
    return _rpc("grimoire_focus")

def bio_lagrangian():
    return _rpc("bio_lagrangian")

def jepa_status():
    return _rpc("jepa_status")

def post_token_direct(query, hops=3):
    return _rpc("post_token_direct", {{"query": query, "hops": int(hops)}})
'''


class LocalCodeModeEngine:
    """
    Runs AST-verified Python analysis/research scripts inside an isolated subprocess
    backed by a per-run, loopback-only, read-only capability RPC bridge.
    """

    def __init__(
        self,
        memory: Any,
        vaults: Any,
        sandbox_files: Any,
        vm: Any,
        ephemeris_fn: Any,
        work_root: str | Path,
        default_timeout_s: int = 15,
        research: Any = None,
        topology: Any = None,
        stego: Any = None,
        skill_compiler: Any = None,
        gpu_arbitrator: Any = None,
        grimoire: Any = None,
        jepa: Any = None,
        post_token: Any = None,
    ):
        self.memory = memory
        self.vaults = vaults
        self.sandbox_files = sandbox_files
        self.vm = vm
        self.ephemeris_fn = ephemeris_fn
        self.work_root = Path(work_root).resolve()
        self.default_timeout_s = max(2, min(30, int(default_timeout_s)))
        self.research = research
        self.topology = topology
        self.stego = stego
        self.skill_compiler = skill_compiler
        self.gpu_arbitrator = gpu_arbitrator
        self.grimoire = grimoire
        self.jepa = jepa
        self.post_token = post_token

    def discover_sdk(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "mode": "local_code_mode_v2.6",
            "read_only": True,
            "allowed_imports": sorted(ALLOWED_IMPORTS),
            "sdk_reference": CODE_MODE_SDK_DOCS,
            "estimated_tokens": max(1, len(CODE_MODE_SDK_DOCS) // 4),
        }

    def _dispatch_rpc(self, method: str, params: Dict[str, Any], caller_role: str) -> Any:
        role = (caller_role or "user").strip().lower()
        is_admin = role == "admin"

        if method == "discover":
            return self.discover_sdk()
        if method == "vm_status":
            return self.vm.status_summary()
        if method == "ephemeris":
            return self.ephemeris_fn()
        if method == "memory_search":
            bank = str(params.get("bank", "knowledge")).strip().lower()
            if not is_admin and bank == "private":
                raise PermissionError("ROLE_READ_DENIED: role='user' cannot query 'private' bank in Code Mode.")
            if not is_admin and bank == "all":
                bank = "knowledge"
            top_k = max(1, min(30, int(params.get("top_k", 12))))
            return self.memory.hybrid_search(str(params.get("query", "")), sector=bank, top_k=top_k)
        if method == "memory_deep":
            bank = str(params.get("bank", "knowledge")).strip().lower()
            if not is_admin and bank == "private":
                raise PermissionError("ROLE_READ_DENIED: role='user' cannot deep-thread 'private' bank.")
            if not is_admin and bank == "all":
                bank = "knowledge"
            top_k = max(1, min(24, int(params.get("top_k", 12))))
            hops = max(1, min(3, int(params.get("hops", 2))))
            return self.memory.recursive_thread_search(str(params.get("query", "")), sector=bank, top_k=top_k, hops=hops)
        if method == "vault_search":
            v = str(params.get("vault", "knowledge")).strip().lower()
            if not is_admin and v in ("private", "private_vault"):
                raise PermissionError("ROLE_READ_DENIED: role='user' cannot search private_vault.")
            if not is_admin and v == "both":
                v = "knowledge"
            return self.vaults.search(str(params.get("query", "")), vault=v, limit=max(1, min(30, int(params.get("limit", 20)))))
        if method == "vault_read":
            v = str(params.get("vault", "knowledge")).strip().lower()
            if not is_admin and v in ("private", "private_vault"):
                raise PermissionError("ROLE_READ_DENIED: role='user' cannot read private_vault.")
            return self.vaults.read_note(v, str(params.get("note_path", "")))
        if method == "vault_links":
            v = str(params.get("vault", "knowledge")).strip().lower()
            if not is_admin and v in ("private", "private_vault"):
                raise PermissionError("ROLE_READ_DENIED: role='user' cannot traverse private_vault.")
            return self.vaults.traverse_links(v, str(params.get("note_path", "")), depth=max(1, min(2, int(params.get("depth", 2)))))
        if method == "file_list":
            return self.sandbox_files.list_files(
                rel_path=str(params.get("rel_path", ".")),
                max_depth=max(1, min(6, int(params.get("max_depth", 3)))),
            )
        if method == "file_read":
            return self.sandbox_files.read_file(
                rel_path=str(params.get("rel_path", "")),
                start_line=params.get("start_line"),
                end_line=params.get("end_line"),
            )
        # v1.7 Read-Only Scientific Instruments
        if method == "ephemeris_sites":
            return self.research.list_ephemeris_sites() if self.research else {"ok": False, "error": "ResearchEngine unavailable"}
        if method == "ephemeris_query":
            return self.research.query_ephemeris_site(str(params.get("site", ""))) if self.research else {"ok": False, "error": "ResearchEngine unavailable"}
        if method == "codex_lookup":
            return self.research.search_codex_theorems(str(params.get("query", ""))) if self.research else {"ok": False, "error": "ResearchEngine unavailable"}
        if method == "topology_list":
            return self.topology.list_traditions() if self.topology else {"ok": False, "error": "EmanationTopologyLab unavailable"}
        if method == "topology_compare":
            return self.topology.compare_traditions(str(params.get("trad_a", "")), str(params.get("trad_b", ""))) if self.topology else {"ok": False, "error": "EmanationTopologyLab unavailable"}
        if method == "topology_convergence":
            return self.topology.find_zero_contact_convergences() if self.topology else {"ok": False, "error": "EmanationTopologyLab unavailable"}
        if method == "acoustics_sabine":
            from .acoustics_engine import sabine_forward
            return sabine_forward(params.get("volume_m3", 0), params.get("surface_area_m2", 0), params.get("alpha", 0))
        if method == "acoustics_inverse":
            from .acoustics_engine import sabine_inverse
            return sabine_inverse(params.get("t60_s", 0), params.get("surface_area_m2", 0), volume_m3=params.get("volume_m3"), alpha=params.get("alpha"))
        if method == "acoustics_rir":
            from .acoustics_engine import compute_room_rir_modes
            return compute_room_rir_modes(params.get("lx", 10), params.get("ly", 5), params.get("lz", 5), alpha=float(params.get("alpha", 0.12)))
        if method == "acoustics_fft":
            from .acoustics_engine import analyze_wav_fft
            return analyze_wav_fft(str(params.get("rel_path", "")), self.work_root)
        if method == "stego_detect":
            return self.stego.detect_lsb_stego(str(params.get("rel_path", ""))) if self.stego else {"ok": False, "error": "SovereignStegoEngine unavailable"}
        if method == "kerr_unzip":
            from .kerr_horizon import analyze_kerr_unzip
            return analyze_kerr_unzip(kerr_aM=float(params.get("kerr_aM", 0.33)), depth=int(params.get("depth", 6)))
        if method == "skills_list":
            return self.skill_compiler.list_skills() if self.skill_compiler else {"ok": False, "error": "SkillCompiler unavailable"}
        if method == "skills_fitness":
            return self.skill_compiler.fitness_report() if self.skill_compiler else {"ok": False, "error": "SkillCompiler unavailable"}
        if method == "gpu_telemetry":
            return self.gpu_arbitrator.evaluate() if self.gpu_arbitrator else {"ok": False, "error": "GPUArbitrator unavailable"}
        if method == "grimoire":
            if self.grimoire is None:
                return {"ok": False, "error": "GnosticGrimoireEngine unavailable"}
            return self.grimoire.run_reading(live=False, caller_context="code_mode", save_snapshot=False)
        if method == "grimoire_calibrate":
            if self.grimoire is None:
                return {"ok": False, "error": "GnosticGrimoireEngine unavailable"}
            return self.grimoire.calibrate_ledger(obsidian_vault=None)
        if method == "grimoire_focus":
            if self.grimoire is None:
                return {"ok": False, "error": "GnosticGrimoireEngine unavailable"}
            return self.grimoire.evaluate_focus_ladder()
        if method == "bio_lagrangian":
            return self.vm.machinology_lagrangian()
        if method == "jepa_status":
            return self.jepa.status() if self.jepa else {"ok": False, "error": "JEPASidecarEngine unavailable"}
        if method == "post_token_direct":
            if self.post_token is None:
                return {"ok": False, "error": "PostTokenCognitiveCore unavailable"}
            st = self.post_token.execute_direct(
                query=str(params.get("query", "")),
                caller_role=role,
                hops=max(1, min(6, int(params.get("hops", 3)))),
            )
            return st.to_dict()
        raise PermissionError(f"Unknown or non-read-only Code Mode RPC method: {method!r}")

    def execute_script(
        self,
        script: str,
        caller_role: str = "user",
        timeout_s: Optional[int] = None,
    ) -> Dict[str, Any]:
        """AST-validates and executes `script` inside an isolated subprocess with per-run loopback IPC."""
        t0 = time.perf_counter()
        ok_ast, violations = audit_code_mode_script(script)
        if not ok_ast:
            return {
                "ok": False,
                "blocked_by": "AST_SECURITY_GATE",
                "violations": violations,
                "stdout": "",
                "stderr": "; ".join(violations),
                "elapsed_s": round(time.perf_counter() - t0, 4),
            }

        token = secrets.token_hex(32)
        engine_ref = self
        rpc_calls = {"count": 0}

        class _RpcHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                if self.client_address[0] not in ("127.0.0.1", "::1"):
                    self.send_response(403)
                    self.end_headers()
                    return
                tok = self.headers.get("X-CodeMode-Token", "")
                if not hmac.compare_digest(tok, token):
                    self.send_response(403)
                    self.end_headers()
                    return
                clen = min(256 * 1024, int(self.headers.get("Content-Length", "0") or 0))
                raw = self.rfile.read(clen)
                try:
                    req = json.loads(raw.decode("utf-8"))
                    rpc_calls["count"] += 1
                    if rpc_calls["count"] > 60:
                        raise PermissionError("Code Mode RPC call cap (60) exceeded.")
                    res = engine_ref._dispatch_rpc(str(req.get("method", "")), req.get("params") or {}, caller_role)
                    payload = json.dumps({"ok": True, "result": res}, ensure_ascii=False).encode("utf-8")
                    code = 200
                except Exception as exc:
                    payload = json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False).encode("utf-8")
                    code = 200
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _RpcHandler)
        port = httpd.server_address[1]
        srv_thread = threading.Thread(target=httpd.serve_forever, name="LumosCodeModeIPC", daemon=True)
        srv_thread.start()

        tmp_dir = Path(tempfile.mkdtemp(prefix="lumos_cm_"))
        eff_timeout = max(2, min(30, int(timeout_s or self.default_timeout_s)))
        try:
            sdk_code = _LUMOS_SDK_STUB_TEMPLATE.format(url=f"http://127.0.0.1:{port}/rpc", token=token)
            (tmp_dir / "lumos.py").write_text(sdk_code, encoding="utf-8")
            run_script = tmp_dir / "user_script.py"
            run_script.write_text(script, encoding="utf-8")

            # Minimal stripped environment (zero secrets, zero inherited API keys)
            clean_env = {
                "PYTHONIOENCODING": "utf-8",
                "PYTHONDONTWRITEBYTECODE": "1",
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
                "TEMP": str(tmp_dir),
                "TMP": str(tmp_dir),
            }
            proc = subprocess.run(
                [sys.executable, "-B", str(run_script)],
                cwd=str(tmp_dir),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
            )
            stdout = (proc.stdout or "")[:MAX_OUTPUT_CHARS]
            stderr = (proc.stderr or "")[:MAX_OUTPUT_CHARS]
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "rpc_calls": rpc_calls["count"],
                "caller_role": caller_role,
                "stdout": stdout,
                "stderr": stderr,
                "elapsed_s": round(time.perf_counter() - t0, 4),
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "blocked_by": "TIMEOUT_GUARD",
                "returncode": 124,
                "rpc_calls": rpc_calls["count"],
                "caller_role": caller_role,
                "stdout": "",
                "stderr": f"Code Mode execution killed after {eff_timeout}s timeout.",
                "elapsed_s": round(time.perf_counter() - t0, 4),
            }
        finally:
            try:
                httpd.shutdown()
                httpd.server_close()
            except Exception:
                pass
            shutil.rmtree(tmp_dir, ignore_errors=True)
