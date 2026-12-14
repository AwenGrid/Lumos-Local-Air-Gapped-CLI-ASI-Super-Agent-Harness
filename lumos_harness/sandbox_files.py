"""
sandbox_files.py — v1.4 Sandboxed Multi-File Coding & Project Tools (`sandbox_workspace/` only).

Security & WITNESS Invariants:
  - Strictly confined to `sandbox_workspace/` via `resolve_safe_path()` (Gate S4 + Gamma_1),
    explicitly rejecting `..` traversals, null bytes, Windows device paths, and symlinks
    escaping `sandbox_workspace/`.
  - Mutating calls (`write_file`, `patch_file`) are gated by CAT / PQI veto in `cli_repl.py`
    (Gate S2 & Gate S10), capped at 512 KiB, block binary/executable payloads, and enforce
    pre-commit syntax validation (`ast.parse` for `.py`, `json.loads` for `.json`, Gamma_4).
  - Read-only calls (`list_files`, `read_file`) never mutate disk and return line counts so
    outputs > 200 lines can be parked cleanly in the `@out_N` scratchpad.
"""

from __future__ import annotations

import ast
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .sandbox import resolve_safe_path


MAX_SANDBOX_FILE_BYTES = 512 * 1024  # 512 KiB max per write/patch
BLOCKED_WRITE_EXTENSIONS = frozenset({
    ".exe", ".dll", ".sys", ".com", ".msi", ".scr", ".lnk", ".pif", ".cpl", ".ocx", ".drv", ".bat", ".cmd", ".vbs",
})


class SandboxFileTools:
    """Zero-trust multi-file workspace tools locked exclusively to `sandbox_workspace/`."""

    def __init__(self, sandbox_root: str | Path):
        self.root = Path(sandbox_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _safe_target(self, rel_path: str, allow_root: bool = False) -> Path:
        raw = str(rel_path if rel_path is not None else "").strip()
        if not raw:
            if allow_root:
                return self.root
            raise PermissionError("Empty path is not allowed.")
        if raw in (".", "./", ".\\") and allow_root:
            return self.root
        if "\x00" in raw or raw.startswith("\\\\.\\") or raw.startswith("\\\\?\\"):
            raise PermissionError(f"Blocked unsafe path syntax: {raw!r}")

        # Reject any explicit absolute path pointing outside sandbox_workspace
        cand = Path(raw)
        if not cand.is_absolute():
            cand = self.root / cand

        # Check every existing ancestor / link component to prevent symlink escape attacks
        cur = cand
        while True:
            if cur.is_symlink():
                target_resolved = cur.resolve()
                try:
                    target_resolved.relative_to(self.root)
                except ValueError as exc:
                    raise PermissionError(
                        f"Symlink escape blocked: '{cur}' resolves outside sandbox_workspace/."
                    ) from exc
            if cur == cur.parent or cur == self.root:
                break
            cur = cur.parent

        return resolve_safe_path(cand, [self.root])

    def _rel_display(self, p: Path) -> str:
        try:
            rel = p.resolve().relative_to(self.root)
            return "." if str(rel) == "." else rel.as_posix()
        except ValueError:
            return p.name

    def list_files(
        self,
        rel_path: str = ".",
        max_depth: int = 3,
        include_hidden: bool = False,
    ) -> Dict[str, Any]:
        target_dir = self._safe_target(rel_path or ".", allow_root=True)
        if not target_dir.exists():
            return {"ok": False, "error": f"Directory not found: {rel_path}"}
        if not target_dir.is_dir():
            return {"ok": False, "error": f"Not a directory: {rel_path}"}

        depth_cap = max(1, min(6, int(max_depth)))
        entries: List[Dict[str, Any]] = []
        base_parts = len(target_dir.parts)

        for cur_root, dirs, files in os.walk(target_dir, followlinks=False):
            cur_p = Path(cur_root)
            depth = len(cur_p.parts) - base_parts
            if not include_hidden:
                dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
                files = [f for f in files if not f.startswith(".")]
            if depth >= depth_cap:
                dirs[:] = []

            for d in sorted(dirs):
                dp = cur_p / d
                entries.append({"path": self._rel_display(dp), "type": "dir"})
            for f in sorted(files):
                fp = cur_p / f
                if fp.is_symlink():
                    try:
                        fp.resolve().relative_to(self.root)
                    except ValueError:
                        continue
                try:
                    sz = fp.stat().st_size
                except OSError:
                    sz = 0
                entries.append({"path": self._rel_display(fp), "type": "file", "bytes": sz})
                if len(entries) >= 300:
                    break
            if len(entries) >= 300:
                break

        return {
            "ok": True,
            "root": "sandbox_workspace",
            "rel_path": self._rel_display(target_dir),
            "count": len(entries),
            "entries": entries,
        }

    def read_file(
        self,
        rel_path: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
    ) -> Dict[str, Any]:
        target = self._safe_target(rel_path, allow_root=False)
        if not target.exists() or not target.is_file():
            return {"ok": False, "error": f"File not found: {rel_path}"}
        if target.stat().st_size > MAX_SANDBOX_FILE_BYTES * 4:
            return {"ok": False, "error": f"File exceeds safe text read cap ({MAX_SANDBOX_FILE_BYTES * 4} bytes)."}

        raw_bytes = target.read_bytes()
        if b"\x00" in raw_bytes[:4096]:
            return {"ok": False, "error": f"Binary file cannot be read as text: {rel_path}"}

        text = raw_bytes.decode("utf-8", errors="replace")
        all_lines = text.splitlines()
        total_lines = len(all_lines)
        s = max(1, int(start_line)) if start_line is not None else 1
        e = min(total_lines, int(end_line)) if end_line is not None else total_lines
        if s > e and total_lines > 0:
            return {"ok": False, "error": f"Invalid line range {s}..{e} (file has {total_lines} lines)."}

        sliced = all_lines[s - 1 : e] if total_lines > 0 else []
        numbered = "\n".join(f"{i}: {ln}" for i, ln in enumerate(sliced, start=s))
        return {
            "ok": True,
            "path": self._rel_display(target),
            "start_line": s,
            "end_line": e,
            "total_lines": total_lines,
            "returned_lines": len(sliced),
            "content": numbered,
        }

    def _validate_content_before_commit(self, target: Path, content: str) -> Optional[str]:
        if "\x00" in content:
            return "Blocked binary null-byte payload in sandbox text write."
        encoded = content.encode("utf-8")
        if len(encoded) > MAX_SANDBOX_FILE_BYTES:
            return f"Blocked write exceeding {MAX_SANDBOX_FILE_BYTES} bytes ({len(encoded)} bytes)."
        ext = target.suffix.lower()
        if ext in BLOCKED_WRITE_EXTENSIONS:
            return f"Blocked executable/binary extension '{ext}' in sandbox_workspace/."
        if ext == ".py":
            try:
                ast.parse(content, filename=str(target.name))
            except SyntaxError as exc:
                return f"Python syntax error (Gamma_4 rejected write): line {exc.lineno}, col {exc.offset}: {exc.msg}"
        elif ext == ".json":
            try:
                json.loads(content)
            except Exception as exc:
                return f"JSON syntax error (Gamma_4 rejected write): {exc}"
        return None

    def _atomic_write_text(self, target: Path, content: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".lumos_tmp_", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(content)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def write_file(
        self,
        rel_path: str,
        content: str,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        target = self._safe_target(rel_path, allow_root=False)
        if target.exists() and not overwrite:
            return {
                "ok": False,
                "error": f"File already exists: {self._rel_display(target)} (set overwrite=true or use file.patch).",
            }
        err = self._validate_content_before_commit(target, content)
        if err:
            return {"ok": False, "error": err}

        old_lines = target.read_text(encoding="utf-8", errors="replace").splitlines() if target.exists() else []
        new_lines = content.splitlines()
        self._atomic_write_text(target, content)
        return {
            "ok": True,
            "action": "write",
            "path": self._rel_display(target),
            "abs_path": str(target),
            "bytes": len(content.encode("utf-8")),
            "lines": len(new_lines),
            "diff_lines_delta": abs(len(new_lines) - len(old_lines)),
        }

    def patch_file(
        self,
        rel_path: str,
        old_block: str,
        new_block: str,
    ) -> Dict[str, Any]:
        target = self._safe_target(rel_path, allow_root=False)
        if not target.exists() or not target.is_file():
            return {"ok": False, "error": f"File not found for patch: {rel_path}"}
        if not old_block:
            return {"ok": False, "error": "old_block must be non-empty for surgical file.patch."}

        original = target.read_text(encoding="utf-8", errors="replace")
        # Normalize CRLF -> LF for reliable matching
        norm_orig = original.replace("\r\n", "\n")
        norm_old = old_block.replace("\r\n", "\n")
        norm_new = new_block.replace("\r\n", "\n")

        occurrences = norm_orig.count(norm_old)
        if occurrences == 0:
            return {"ok": False, "error": f"old_block not found in {self._rel_display(target)}."}
        if occurrences > 1:
            return {
                "ok": False,
                "error": f"old_block matched {occurrences} locations in {self._rel_display(target)}; provide more surrounding lines for a unique match.",
            }

        updated = norm_orig.replace(norm_old, norm_new, 1)
        err = self._validate_content_before_commit(target, updated)
        if err:
            return {"ok": False, "error": err}

        self._atomic_write_text(target, updated)
        return {
            "ok": True,
            "action": "patch",
            "path": self._rel_display(target),
            "abs_path": str(target),
            "old_lines": len(norm_old.splitlines()),
            "new_lines": len(norm_new.splitlines()),
            "diff_lines_delta": abs(len(norm_new.splitlines()) - len(norm_old.splitlines())),
        }
