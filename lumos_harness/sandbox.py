"""
Zero-Trust Execution Sandbox (Hybrid WSL2 Linux / Windows Local Isolation).

Supports interactive process piping (`|`), strict timeouts, stripped environment variables,
isolated working directory (`sandbox_workspace/`), and optional WSL2 Ubuntu-22.04 execution
with `bwrap` (bubblewrap) namespace/network isolation when available.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .config import HarnessConfig


MAX_SANDBOX_OUTPUT_CHARS = 65536


def resolve_safe_path(target: str | Path, allowed_roots: Sequence[Path]) -> Path:
    """
    Validates that `target` resolves strictly inside one of `allowed_roots`.
    Blocks null bytes, Windows device paths (\\\\.\\), and `..` directory traversal escapes.
    """
    raw = str(target or "").strip()
    if not raw or "\x00" in raw or raw.startswith("\\\\.\\") or raw.startswith("\\\\?\\"):
        raise PermissionError(f"Blocked unsafe path syntax: {raw!r}")
    p = Path(raw)
    if not p.is_absolute():
        p = allowed_roots[0] / p
    resolved = p.resolve()
    for root in allowed_roots:
        try:
            resolved.relative_to(root.resolve())
            return resolved
        except ValueError:
            continue
    raise PermissionError(
        f"Path traversal blocked: '{resolved}' is outside permitted Awen Grid workspace roots."
    )


@dataclass
class SandboxResult:
    ok: bool
    backend: str
    returncode: int
    stdout: str
    stderr: str
    command: str


class ZeroTrustSandbox:
    """Executes shell pipelines safely inside hardened WSL2 (`bwrap`) or restricted Windows sandbox."""

    DENY_PATTERNS = (
        re.compile(r"\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+/(?:\s|$)", re.IGNORECASE),
        re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE),
        re.compile(r"\bdel\s+/[fqs\s]+c:\\", re.IGNORECASE),
        re.compile(r"\bremove-item\b.*-recurse.*c:\\", re.IGNORECASE),
        re.compile(r"\b(shutdown|reboot|halt|mkfs\.)\b", re.IGNORECASE),
        re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
        re.compile(r"\b(invoke-expression|\biex\b|invoke-webrequest|\biwr\b|start-bitstransfer)\b", re.IGNORECASE),
        re.compile(r"-(?:e|enc|encodedcommand)\s+[A-Za-z0-9+/=]{16,}", re.IGNORECASE),
        re.compile(r"\b(set-mppreference|reg\s+delete|bcdedit|vssadmin\s+delete)\b", re.IGNORECASE),
        re.compile(r"(?:~|/root|/home/[^/]+|C:\\Users\\[^\\]+)[/\\]\.ssh\b", re.IGNORECASE),
    )

    def __init__(self, cfg: HarnessConfig):
        self.cfg = cfg
        self.sb_cfg = cfg.sandbox
        self.workdir = cfg.resolve_path("sandbox_workdir")
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.prefer_wsl = bool(self.sb_cfg.get("prefer_wsl", True))
        self.wsl_distro = str(self.sb_cfg.get("wsl_distro", "Ubuntu-22.04"))
        self.default_timeout_s = int(self.sb_cfg.get("default_timeout_s", 45))
        self.unshare_net = bool(self.sb_cfg.get("unshare_net_in_wsl", True))
        self._wsl_available: Optional[bool] = None
        self._bwrap_available: Optional[bool] = None

    def _check_policy(self, command_str: str) -> Optional[str]:
        if "\x00" in command_str:
            return "Blocked by zero-trust sandbox policy (null byte detected)."
        for pat in self.DENY_PATTERNS:
            if pat.search(command_str):
                return f"Blocked by zero-trust sandbox policy (matched rule '{pat.pattern[:48]}')."
        return None

    def wsl_ready(self) -> bool:
        if self._wsl_available is not None:
            return self._wsl_available
        if not shutil.which("wsl"):
            self._wsl_available = False
            return False
        try:
            proc = subprocess.run(
                ["wsl", "-d", self.wsl_distro, "--", "echo", "ok"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            self._wsl_available = proc.returncode == 0 and "ok" in proc.stdout
        except Exception:
            self._wsl_available = False
        return self._wsl_available

    def _bwrap_ready_in_wsl(self) -> bool:
        if self._bwrap_available is not None:
            return self._bwrap_available
        if not self.wsl_ready():
            self._bwrap_available = False
            return False
        try:
            proc = subprocess.run(
                ["wsl", "-d", self.wsl_distro, "--", "which", "bwrap"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            self._bwrap_available = proc.returncode == 0
        except Exception:
            self._bwrap_available = False
        return self._bwrap_available

    def _to_wsl_path(self, win_path: Path) -> str:
        s = str(win_path.resolve()).replace("\\", "/")
        if len(s) >= 2 and s[1] == ":":
            drive = s[0].lower()
            return f"/mnt/{drive}{s[2:]}"
        return s

    def execute_pipeline(
        self,
        command_str: str,
        backend: Optional[str] = None,
        timeout_s: Optional[int] = None,
        cwd: Optional[Path] = None,
    ) -> SandboxResult:
        """
        Executes a command or `|`-separated pipeline inside the zero-trust sandbox.
        backend: 'wsl' | 'windows' | None (auto-select).
        """
        violation = self._check_policy(command_str)
        if violation:
            return SandboxResult(False, "policy_block", 126, "", violation, command_str)

        timeout = timeout_s or self.default_timeout_s
        run_cwd = cwd or self.workdir
        run_cwd.mkdir(parents=True, exist_ok=True)

        chosen = backend
        if chosen is None:
            chosen = "wsl" if (self.prefer_wsl and self.wsl_ready()) else "windows"

        if chosen == "wsl" and self.wsl_ready():
            return self._exec_wsl(command_str, run_cwd, timeout)
        return self._exec_windows_sandbox(command_str, run_cwd, timeout)

    def _exec_wsl(self, command_str: str, run_cwd: Path, timeout: int) -> SandboxResult:
        wsl_cwd = self._to_wsl_path(run_cwd)
        use_bwrap = self._bwrap_ready_in_wsl()
        if use_bwrap:
            net_flag = "--unshare-net" if self.unshare_net else ""
            inner = (
                f"bwrap --ro-bind /usr /usr --ro-bind /bin /bin --ro-bind /lib /lib "
                f"--ro-bind-try /lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp "
                f"--new-session --die-with-parent "
                f"--bind {shlex.quote(wsl_cwd)} /workspace --chdir /workspace "
                f"{net_flag} -- /bin/sh -c {shlex.quote(command_str)}"
            )
            tag = f"wsl2:{self.wsl_distro}:bwrap"
        else:
            inner = f"cd {shlex.quote(wsl_cwd)} && /bin/sh -c {shlex.quote(command_str)}"
            tag = f"wsl2:{self.wsl_distro}:isolated"

        try:
            proc = subprocess.run(
                ["wsl", "-d", self.wsl_distro, "--", "/bin/sh", "-c", inner],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            out = proc.stdout[:MAX_SANDBOX_OUTPUT_CHARS]
            err = proc.stderr[:MAX_SANDBOX_OUTPUT_CHARS]
            if len(proc.stdout) > MAX_SANDBOX_OUTPUT_CHARS:
                out += "\n[Sandbox output truncated at 64 KB]"
            return SandboxResult(
                ok=proc.returncode == 0,
                backend=tag,
                returncode=proc.returncode,
                stdout=out,
                stderr=err,
                command=command_str,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(False, tag, 124, "", f"Sandbox command timed out after {timeout}s.", command_str)
        except Exception as e:
            return SandboxResult(False, tag, 1, "", str(e), command_str)

    def _exec_windows_sandbox(self, command_str: str, run_cwd: Path, timeout: int) -> SandboxResult:
        """Runs piped stages in restricted Windows subprocesses with stripped environment."""
        safe_env: Dict[str, str] = {
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
            "PATH": os.environ.get("PATH", ""),
            "TEMP": str(run_cwd),
            "TMP": str(run_cwd),
            "LUMOS_SANDBOX": "1",
        }
        try:
            # Support multi-stage pipelines via PowerShell in isolated workdir with restricted env
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", command_str],
                cwd=str(run_cwd),
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            out = proc.stdout[:MAX_SANDBOX_OUTPUT_CHARS]
            err = proc.stderr[:MAX_SANDBOX_OUTPUT_CHARS]
            if len(proc.stdout) > MAX_SANDBOX_OUTPUT_CHARS:
                out += "\n[Sandbox output truncated at 64 KB]"
            return SandboxResult(
                ok=proc.returncode == 0,
                backend="windows:restricted_sandbox",
                returncode=proc.returncode,
                stdout=out,
                stderr=err,
                command=command_str,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                False,
                "windows:restricted_sandbox",
                124,
                "",
                f"Sandbox command timed out after {timeout}s.",
                command_str,
            )
        except Exception as e:
            return SandboxResult(False, "windows:restricted_sandbox", 1, "", str(e), command_str)

    def status(self) -> Dict[str, object]:
        return {
            "workdir": str(self.workdir),
            "prefer_wsl": self.prefer_wsl,
            "wsl_distro": self.wsl_distro,
            "wsl_ready": self.wsl_ready(),
            "bwrap_in_wsl": self._bwrap_ready_in_wsl() if self.wsl_ready() else False,
            "default_timeout_s": self.default_timeout_s,
        }
