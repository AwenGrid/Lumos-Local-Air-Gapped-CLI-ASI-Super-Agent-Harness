"""
Authorized Local Static & Binary Security Auditing Suite.

Performs read-only, non-destructive inspection of local binaries and source files:
  - Cryptographic digests (SHA-256, SHA-1, MD5)
  - Magic-byte identification & PE / ELF header decoding
  - Shannon byte entropy profiling (detects packed/encrypted payloads)
  - Printable ASCII string extraction
  - Static source security pattern checks (unsafe eval/exec, shell=True, secret patterns)
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
from pathlib import Path
from typing import Any, Dict, List

from .phase5_crypto import (
    ChaCha20ARXChannel,
    PQIAuthority,
    PQIToken,
    chacha20_block_arx,
    compute_rhpc_parity,
    dyadic_mra_decode,
    dyadic_mra_encode,
    golay24_decode_bytes,
    golay24_encode_bytes,
    six_prime_quaternion_gate,
    verify_rfc8439_arx_test_vector,
)


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    n = len(data)
    ent = 0.0
    for c in counts:
        if c:
            p = c / n
            ent -= p * math.log2(p)
    return round(ent, 4)


def _inspect_pe_header(data: bytes) -> Dict[str, Any]:
    info: Dict[str, Any] = {"format": "PE (Windows Executable/DLL)"}
    if len(data) < 64:
        return info
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    if e_lfanew + 24 <= len(data) and data[e_lfanew : e_lfanew + 4] == b"PE\x00\x00":
        machine, num_sections, timestamp = struct.unpack_from("<HHI", data, e_lfanew + 4)
        machine_map = {0x14C: "x86 (32-bit)", 0x8664: "AMD64 (64-bit)", 0xAA64: "ARM64"}
        info["machine"] = machine_map.get(machine, hex(machine))
        info["sections"] = num_sections
        info["coff_timestamp"] = timestamp
    return info


def _inspect_elf_header(data: bytes) -> Dict[str, Any]:
    info: Dict[str, Any] = {"format": "ELF (Linux/POSIX Binary)"}
    if len(data) >= 20:
        ei_class = {1: "32-bit", 2: "64-bit"}.get(data[4], "unknown")
        ei_data = {1: "little-endian", 2: "big-endian"}.get(data[5], "unknown")
        endian = "<" if data[5] == 1 else ">"
        e_type, e_machine = struct.unpack_from(f"{endian}HH", data, 16)
        type_map = {1: "REL", 2: "EXEC", 3: "DYN/PIE", 4: "CORE"}
        mach_map = {3: "x86", 62: "x86_64", 183: "AArch64", 243: "RISC-V"}
        info["class"] = ei_class
        info["endianness"] = ei_data
        info["elf_type"] = type_map.get(e_type, hex(e_type))
        info["arch"] = mach_map.get(e_machine, hex(e_machine))
    return info


def extract_ascii_strings(data: bytes, min_len: int = 6, max_strings: int = 40) -> List[str]:
    matches = re.findall(rb"[ -~]{" + str(min_len).encode() + rb",}", data)
    return [m.decode("ascii", errors="ignore") for m in matches[:max_strings]]


def inspect_binary_file(target_path: str | Path, max_read_bytes: int = 16 * 1024 * 1024) -> Dict[str, Any]:
    """Performs full static inspection on a local file or binary."""
    p = Path(target_path)
    if not p.exists() or not p.is_file():
        return {"ok": False, "error": f"File not found: {p}"}

    size = p.stat().st_size
    with open(p, "rb") as f:
        data = f.read(max_read_bytes)

    if data.startswith(b"MZ"):
        header_info = _inspect_pe_header(data)
    elif data.startswith(b"\x7fELF"):
        header_info = _inspect_elf_header(data)
    elif data.startswith(b"PK\x03\x04"):
        header_info = {"format": "ZIP / Archive"}
    elif data.startswith(b"%PDF"):
        header_info = {"format": "PDF Document"}
    else:
        header_info = {"format": "Raw / Text / Unknown", "magic_hex": data[:8].hex()}

    ent = shannon_entropy(data)
    entropy_flag = (
        "HIGH_ENTROPY (likely compressed/packed/encrypted)"
        if ent >= 7.2
        else ("MODERATE_ENTROPY" if ent >= 5.5 else "LOW_ENTROPY (plain/structured)")
    )

    return {
        "ok": True,
        "path": str(p.resolve()),
        "size_bytes": size,
        "truncated_read": size > max_read_bytes,
        "sha256": hashlib.sha256(data).hexdigest(),
        "md5": hashlib.md5(data).hexdigest(),
        "entropy_bits_per_byte": ent,
        "entropy_assessment": entropy_flag,
        "header": header_info,
        "sample_strings": extract_ascii_strings(data, min_len=6, max_strings=25),
    }


STATIC_RULES = [
    ("unsafe_eval", re.compile(r"(?<!\.)\beval\s*\("), "Use of eval() can execute arbitrary input."),
    ("unsafe_exec", re.compile(r"(?<!\.)\bexec\s*\("), "Use of exec() executes dynamic code."),
    ("shell_true", re.compile(r"shell\s*=\s*True"), "subprocess with shell=True risks command injection."),
    ("pickle_load", re.compile(r"\bpickle\.loads?\s*\("), "Untrusted pickle deserialization enables code execution."),
    ("yaml_unsafe", re.compile(r"\byaml\.load\s*\((?![^)]*SafeLoader)"), "yaml.load without SafeLoader is unsafe."),
    ("hardcoded_key", re.compile(r"(?i)(api_key|secret|password)\s*=\s*['\"][A-Za-z0-9_\-]{12,}['\"]"), "Possible hardcoded secret."),
]


def _scan_python_ast_security(fpath: Path, src: str) -> List[Dict[str, Any]]:
    """AST-accurate Python security scanner (zero comment/docstring false positives)."""
    import ast
    findings: List[Dict[str, Any]] = []
    lines = src.splitlines()
    try:
        tree = ast.parse(src, filename=str(fpath))
    except SyntaxError:
        return findings

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            lineno = getattr(node, "lineno", 1)
            code_line = lines[lineno - 1].strip()[:120] if 1 <= lineno <= len(lines) else ""
            # Direct builtin eval() / exec()
            if isinstance(fn, ast.Name) and fn.id in ("eval", "exec"):
                findings.append({
                    "file": str(fpath),
                    "line": lineno,
                    "rule": f"unsafe_{fn.id}",
                    "detail": f"Use of builtin {fn.id}() executes arbitrary dynamic input.",
                    "code": code_line,
                })
            # pickle.load / pickle.loads / yaml.load without SafeLoader
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                if fn.value.id == "pickle" and fn.attr in ("load", "loads"):
                    findings.append({
                        "file": str(fpath),
                        "line": lineno,
                        "rule": "pickle_load",
                        "detail": "Untrusted pickle deserialization enables arbitrary code execution.",
                        "code": code_line,
                    })
                elif fn.value.id == "yaml" and fn.attr == "load":
                    has_safe = any(
                        kw.arg == "Loader" and "Safe" in ast.dump(kw.value)
                        for kw in node.keywords
                    )
                    if not has_safe:
                        findings.append({
                            "file": str(fpath),
                            "line": lineno,
                            "rule": "yaml_unsafe",
                            "detail": "yaml.load without SafeLoader is unsafe.",
                            "code": code_line,
                        })
            # subprocess(..., shell=True)
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    findings.append({
                        "file": str(fpath),
                        "line": lineno,
                        "rule": "shell_true",
                        "detail": "subprocess call with shell=True risks command injection.",
                        "code": code_line,
                    })
        elif isinstance(node, ast.Assign):
            lineno = getattr(node, "lineno", 1)
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and len(node.value.value) >= 12:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and any(k in tgt.id.lower() for k in ("api_key", "secret_key", "password")):
                        findings.append({
                            "file": str(fpath),
                            "line": lineno,
                            "rule": "hardcoded_key",
                            "detail": f"Possible hardcoded secret assigned to '{tgt.id}'.",
                            "code": lines[lineno - 1].strip()[:120] if 1 <= lineno <= len(lines) else "",
                        })
    return findings


def static_code_security_scan(target_path: str | Path) -> Dict[str, Any]:
    """Scans a local file or directory of source files for security anti-patterns (AST-accurate for Python)."""
    p = Path(target_path)
    if not p.exists():
        return {"ok": False, "error": f"Path not found: {p}"}

    files = [p] if p.is_file() else [
        f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in {".py", ".sh", ".ps1", ".js", ".ts", ".cu", ".c", ".cpp"}
    ]
    findings: List[Dict[str, Any]] = []
    for fpath in files[:200]:
        try:
            src = fpath.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if fpath.suffix.lower() == ".py":
            findings.extend(_scan_python_ast_security(fpath, src))
        else:
            for lineno, line in enumerate(src.splitlines(), 1):
                for rule_id, pat, msg in STATIC_RULES:
                    if pat.search(line):
                        findings.append({
                            "file": str(fpath),
                            "line": lineno,
                            "rule": rule_id,
                            "detail": msg,
                            "code": line.strip()[:120],
                        })
    return {
        "ok": True,
        "scanned_files": len(files),
        "findings_count": len(findings),
        "findings": findings[:100],
    }
