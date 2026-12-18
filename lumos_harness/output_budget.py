"""
output_budget.py — v1.8 Context Window Budgeter, Smart-Summary & `@out_N` Auto-Exporter.

Protects terminal scrollback and the active LLM's 35k/65k context window by:
  1. Estimating live token usage across system prompt, chat history, RAG chunks, and tool outputs.
  2. Flagging when live usage crosses `auto_summary_trigger` (default 0.85 of `max_context_tokens`).
  3. Intercepting oversized CLI/tool payloads (> max_lines or > max_chars), writing the 100%
     complete untruncated artifact to `sandbox_workspace/exports/`, parking it under `@out_N`,
     and returning a clean head+tail summary preview.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class ContextBudgetConfig:
    max_context_tokens: int = 35_000
    auto_summary_trigger: float = 0.85
    terminal_max_lines: int = 120
    terminal_max_chars: int = 8_500


class OutputBudgetSupervisor:
    """Tracks live context token budget and manages `@out_N` exports to `sandbox_workspace/exports/`."""

    def __init__(
        self,
        sandbox_root: str | Path,
        repo_root: str | Path,
        max_context_tokens: int = 35_000,
        auto_summary_trigger: float = 0.85,
    ):
        self.sandbox_root = Path(sandbox_root).resolve()
        self.repo_root = Path(repo_root).resolve()
        self.exports_dir = (self.sandbox_root / "exports").resolve()
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = ContextBudgetConfig(
            max_context_tokens=max(4_096, min(262_144, int(max_context_tokens))),
            auto_summary_trigger=max(0.50, min(0.98, float(auto_summary_trigger))),
        )
        self.exported_files: List[Dict[str, Any]] = []

    def configure(
        self,
        max_context_tokens: Optional[int] = None,
        auto_summary_trigger: Optional[float] = None,
    ) -> Dict[str, Any]:
        if max_context_tokens is not None:
            self.cfg.max_context_tokens = max(4_096, min(262_144, int(max_context_tokens)))
        if auto_summary_trigger is not None:
            self.cfg.auto_summary_trigger = max(0.50, min(0.98, float(auto_summary_trigger)))
        return self.status()

    def evaluate_context_usage(
        self,
        system_prompt: str,
        chat_history: List[Dict[str, str]],
        extra_tokens: int = 0,
    ) -> Dict[str, Any]:
        sys_toks = estimate_tokens(system_prompt)
        hist_toks = sum(estimate_tokens(str(m.get("content", ""))) for m in chat_history)
        total = sys_toks + hist_toks + max(0, int(extra_tokens))
        ratio = total / max(1, self.cfg.max_context_tokens)
        return {
            "max_context_tokens": self.cfg.max_context_tokens,
            "auto_summary_trigger": self.cfg.auto_summary_trigger,
            "system_tokens_est": sys_toks,
            "history_tokens_est": hist_toks,
            "extra_tokens_est": max(0, int(extra_tokens)),
            "total_tokens_est": total,
            "utilization_ratio": round(ratio, 4),
            "trigger_compaction": ratio >= self.cfg.auto_summary_trigger,
            "headroom_tokens_est": max(0, self.cfg.max_context_tokens - total),
        }

    def format_or_export(
        self,
        label: str,
        output: str,
        scratchpad: Dict[str, str],
        next_seq_fn: Any,
        max_lines: Optional[int] = None,
        max_chars: Optional[int] = None,
    ) -> str:
        """
        If `output` exceeds terminal limits, exports the full untruncated payload to
        `sandbox_workspace/exports/`, binds `@out_N`, and returns a concise head+tail preview.
        """
        lim_lines = max_lines if max_lines is not None else self.cfg.terminal_max_lines
        lim_chars = max_chars if max_chars is not None else self.cfg.terminal_max_chars
        lines = output.splitlines()
        if len(lines) <= lim_lines and len(output) <= lim_chars:
            return output

        slug = re.sub(r"[^a-zA-Z0-9]+", "_", label.strip().lower()).strip("_")[:40] or "output"
        ext = ".json" if output.lstrip().startswith(("{", "[")) else ".txt"
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = self.exports_dir / f"{slug}_{ts}{ext}"
        out_path.write_text(output, encoding="utf-8")

        seq = int(next_seq_fn())
        key = f"@out_{seq}"
        scratchpad[key] = output

        try:
            rel = str(out_path.relative_to(self.repo_root)).replace("\\", "/")
        except ValueError:
            rel = str(out_path)

        self.exported_files.append(
            {
                "handle": key,
                "path": rel,
                "lines": len(lines),
                "chars": len(output),
                "tokens_est": estimate_tokens(output),
            }
        )
        head = "\n".join(lines[:55])
        tail = "\n".join(lines[-12:])
        omitted = max(0, len(lines) - 67)
        return (
            f"{head}\n"
            f"\n... [{omitted:,} lines omitted from terminal to protect scrollback] ...\n\n"
            f"{tail}\n\n"
            f"[Budget Export ({len(lines):,} lines / ~{estimate_tokens(output):,} tok) -> {rel} | parked in {key} (use `/scratch {key} 1 80`)]"
        )

    def status(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "max_context_tokens": self.cfg.max_context_tokens,
            "auto_summary_trigger": self.cfg.auto_summary_trigger,
            "terminal_max_lines": self.cfg.terminal_max_lines,
            "terminal_max_chars": self.cfg.terminal_max_chars,
            "exports_dir": str(self.exports_dir),
            "exports_this_session": len(self.exported_files),
            "recent_exports": self.exported_files[-5:],
        }
