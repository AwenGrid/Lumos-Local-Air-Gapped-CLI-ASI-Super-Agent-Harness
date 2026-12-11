"""
lumos_cli_repl.py — Kali-Inspired Interactive CLI Control Surface for the Awen Grid Lumos ASI Harness.

Features:
  - Interactive prompt_toolkit REPL with tab-completion & command history
  - Live telemetry HUD (RHF Memory Core, LM Studio Model Swarm, Dual-GPU VRAM/Temps, URE-VM Tick)
  - Full 6-domain command routing:
      chat | research | shell | audit | refactor | render3d | dream | memory | model | vm | validate | mode | status | help | exit
  - Inline process piping (`|`) through the zero-trust sandbox (WSL2 / Windows)
  - Automatic URE-VM tick advancement + Tick 360 O(1) FOLD singularity protection on every turn
"""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .code_engine import (
    GeometricSolverRouter,
    analyze_python_ast,
    generate_planted_3sat,
    run_test_suite,
    verify_sat_s3_parallel,
)
from .config import HarnessConfig
from .dream_engine import GnosticEchoDreamEngine
from .engine_3d import QuaternionicPhaseEngine3D
from .hardware import HardwareOrchestrator
from .memory_bridge import MemoryBridgeDaemon
from .model_swarm import ModelSwarmRouter
from .monograph_audit import run_phase5_acceptance_gates, run_seven_test_validation_suite
from .phase5_crypto import PQIToken
from .prompt_engine import PromptEngine
from .research_ephemeris import REGULUS_EMPIRICAL_ANCHORS, ResearchEngine
from .sandbox import ZeroTrustSandbox, resolve_safe_path
from .security_audit import inspect_binary_file, static_code_security_scan
from .ure_vm import UREVM


CLI_COMMANDS = [
    "chat",
    "paste",
    "research",
    "shell",
    "audit",
    "refactor",
    "render3d",
    "dream",
    "memory",
    "model",
    "vm",
    "validate",
    "mode",
    "status",
    "help",
    "exit",
    "quit",
]


def read_windows_clipboard() -> str:
    """Reads UTF-8 text reliably from the Windows clipboard (supports emojis & alchemical glyphs)."""
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        text = root.clipboard_get()
        root.destroy()
        return str(text)
    except Exception:
        pass
    try:
        import subprocess
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        if proc.returncode == 0:
            return proc.stdout.strip("\r\n")
    except Exception:
        pass
    return ""


class LumosHarnessApp:
    """Top-level orchestrator wiring all 6 functional domains, Memory Core, Swarm, and URE-VM."""

    def __init__(
        self,
        cfg: Optional[HarnessConfig] = None,
        use_fallback_encoder: bool = False,
        enable_background_dream: bool = False,
    ):
        self.cfg = cfg or HarnessConfig.load()
        self.hw = HardwareOrchestrator(self.cfg)
        self.vm = UREVM(
            master_cycle_ticks=self.cfg.ure_vm["master_cycle_ticks"],
            intercept_tick=self.cfg.ure_vm["intercept_tick"],
        )
        self.prompt_engine = PromptEngine(self.cfg)
        self.swarm = ModelSwarmRouter(self.cfg)
        self.memory = MemoryBridgeDaemon(
            base_dir=self.cfg.resolve_path("memory_dir"),
            sectors=self.cfg.memory["sectors"],
            embedding_model_name=self.cfg.memory["embedding_model"],
            dim=self.cfg.memory["embedding_dim"],
            flush_interval=self.cfg.memory.get("faiss_flush_interval", 32),
            lazy_encoder=True,
            use_fallback_encoder=use_fallback_encoder,
        )
        self.dream_engine = GnosticEchoDreamEngine(
            self.memory,
            urgency_threshold=self.cfg.memory.get("dream_urgency_threshold", 12),
        )
        self.sandbox = ZeroTrustSandbox(self.cfg)
        self.research = ResearchEngine(self.cfg)
        self.engine3d = QuaternionicPhaseEngine3D(self.cfg, self.hw)

        self.mode = "chill"  # chill | cli | business
        self.chat_history: List[Dict[str, str]] = []

        if enable_background_dream:
            self.dream_engine.start_background(
                interval_seconds=self.cfg.memory.get("dream_interval_seconds", 300)
            )

    def banner(self) -> str:
        mem_stats = self.memory.stats()
        hw_snap = self.hw.snapshot()
        swarm_st = self.swarm.status()
        vm_st = self.vm.status_summary()

        gpu_str = " | ".join(
            f"{g['name']} ({g['vram_used_mb']}/{g['vram_total_mb']}MB, {g['temp_c']:.0f}C)"
            for g in hw_snap["gpus"]
        ) or "CPU-only"
        loaded_models = ", ".join(swarm_st["lmstudio_loaded_models"]) or "None loaded (run `model load reasoning`)"
        conv_cnt = mem_stats["sectors"].get("shared", {}).get("jsonl_fragments", 0)
        know_cnt = mem_stats["sectors"].get("knowledge", {}).get("jsonl_fragments", 0)
        priv_cnt = mem_stats["sectors"].get("private", {}).get("jsonl_fragments", 0)

        return (
            "\n┌──(lumos_asi_Operational_Harness)-[Awen Grid]\n"
            f"├─[⚡] RHF Memory Core v12.0 | Conversations: {conv_cnt:,} | Knowledge: {know_cnt:,} | Private: {priv_cnt:,} (6+6 RAG)\n"
            f"├─[⚡] Model Swarm (LM Studio) | Online: {swarm_st['lmstudio_online']} | Loaded: {loaded_models}\n"
            f"├─[⚡] Hardware | {gpu_str}\n"
            f"└─[⚡] URE-VM | Tick: {vm_st['tick']:03d}/{vm_st['master_cycle']} (B15:{vm_st['tick_base15']}) | "
            f"O = {vm_st['observer']} | L = {vm_st['lion_constant']} | Mode: {self.mode}\n"
        )

    PRIVILEGED_LLM_TOOLS = {
        ("shell", "exec"),
        ("shell", "pipeline"),
        ("memory", "add"),
        ("memory", "repair"),
        ("code", "run_tests"),
        ("ure_vm", "unseal"),
    }

    def _allowed_roots(self) -> List[Path]:
        roots = [self.cfg.root_dir, self.sandbox.workdir]
        for key in ("conversations_dir", "pings_dir", "rhc_qte_repo_dir"):
            try:
                p = self.cfg.resolve_path(key)
                if p.exists():
                    roots.append(p)
            except Exception:
                continue
        return roots

    def dispatch_tool_call(
        self,
        tool_call: Dict[str, Any],
        pqi_token: Optional[PQIToken] = None,
        from_llm: bool = True,
    ) -> str:
        """
        Executes a structured JSON tool call with Phase 5 Security Gate enforcement:
          - Privileged actions emitted by an LLM require a verified Pendinium PQI token
            (monotone CAT veto logs HOLD denial if missing/forged/replayed).
          - All filesystem paths are bounded strictly to permitted Awen Grid roots.
          - Privileged calls seal a real-energy provenance tuple onto the URE-VM chain.
        """
        import time as _time

        name = str(tool_call.get("tool_name", "")).lower()
        action = str(tool_call.get("action", "")).lower()
        params = tool_call.get("parameters", {}) or {}
        target = str(params.get("target", ""))
        args = params.get("args", []) or []

        is_priv = (name, action) in self.PRIVILEGED_LLM_TOOLS or name == "shell"
        if from_llm and is_priv:
            ok_pqi, status_pqi = self.vm.pqi.verify_and_consume(pqi_token, f"{name}.{action}", target)
            if not ok_pqi:
                return (
                    f"[CAT / PQI HOLD] Blocked unapproved privileged LLM tool call `{name}.{action}` "
                    f"({status_pqi}). Proposed target: {target!r}. "
                    "Execute manually in REPL if intended."
                )

        t0 = _time.perf_counter()
        out_str = ""
        try:
            if name == "shell":
                cmd = " ".join([target] + [str(a) for a in args]).strip()
                res = self.sandbox.execute_pipeline(cmd)
                out_str = f"[{res.backend} rc={res.returncode}]\n{res.stdout}{res.stderr}".strip()
            elif name == "memory":
                if action == "search":
                    hits = self.memory.search(target, sector="all", top_k=5)
                    out_str = json.dumps(hits, indent=2)
                elif action == "repair":
                    out_str = json.dumps(self.memory.repair_sectors(), indent=2)
                elif action == "dream":
                    out_str = json.dumps(self.dream_engine.run_dream_cycle(sector="shared"), indent=2)
            elif name == "research":
                if action == "ephemeris" and target:
                    safe_p = resolve_safe_path(target, self._allowed_roots())
                    out_str = json.dumps(self.research.audit_horizons_file(safe_p), indent=2)
                elif action == "corpus_search":
                    out_str = json.dumps(self.research.search_conversations_grep(target), indent=2)
                else:
                    out_str = json.dumps(self.research.search_monographs(target), indent=2)
            elif name == "audit":
                safe_p = resolve_safe_path(target, self._allowed_roots())
                if action == "static_scan":
                    out_str = json.dumps(static_code_security_scan(safe_p), indent=2)
                else:
                    out_str = json.dumps(inspect_binary_file(safe_p), indent=2)
            elif name == "code":
                safe_p = resolve_safe_path(target, self._allowed_roots())
                if action == "run_tests":
                    out_str = json.dumps(run_test_suite(safe_p), indent=2)
                else:
                    out_str = json.dumps(analyze_python_ast(safe_p), indent=2)
            elif name == "engine3d":
                out_str = json.dumps(self.engine3d.run_headless_benchmark(grid_size=32, steps=20), indent=2)
            elif name == "ure_vm":
                op = target.upper() if target else "TICK_SYNC"
                out_str = json.dumps(self.vm.step_tick(op), indent=2)
            else:
                out_str = f"[Tool Dispatch] Unhandled tool call: {tool_call}"
        except PermissionError as pe:
            return f"[SECURITY GATE BLOCKED] {pe}"

        if is_priv:
            elapsed = _time.perf_counter() - t0
            watts = float(self.hw.snapshot().get("total_gpu_power_w", 0.0))
            tup = self.vm.stage_provenance(
                module=f"tool.{name}.{action}",
                input_data={"target": target, "args": args},
                output_data={"len": len(out_str)},
                measured_watts=watts,
                elapsed_s=elapsed,
                gate_prime=pqi_token.gate_prime if pqi_token else 37,
                pqi_sig=pqi_token.signature[:24] if pqi_token else "OPERATOR_DIRECT",
            )
            self.vm.seal_tuple(tup)

        return out_str

    def handle_chat(self, prompt_text: str, profile: Optional[str] = None) -> str:
        # Advance URE-VM tick cleanly
        vm_rec = self.vm.step_tick("OBS_EVAL")
        # Dual-bank LumOS RAG split: 6 chunks from Conversations ('shared') + 6 chunks from Knowledge ('knowledge')
        conv_k = int(self.cfg.memory.get("rag_conversation_chunks", 6))
        know_k = int(self.cfg.memory.get("rag_knowledge_chunks", 6))
        mem_stats = self.memory.stats()
        conv_hits = (
            self.memory.search(prompt_text, sector="shared", top_k=conv_k)
            if mem_stats["sectors"].get("shared", {}).get("faiss_vectors", 0) > 0
            else []
        )
        know_hits = (
            self.memory.search(prompt_text, sector="knowledge", top_k=know_k)
            if mem_stats["sectors"].get("knowledge", {}).get("faiss_vectors", 0) > 0
            else []
        )
        sys_prompt = self.prompt_engine.build_system_prompt(
            self.vm,
            mode=self.mode,
            conversation_fragments=conv_hits,
            knowledge_fragments=know_hits,
            sandbox_mode="zero-trust",
        )
        self.chat_history.append({"role": "user", "content": prompt_text})
        # Keep bounded sliding chat window
        recent = self.chat_history[-12:]

        stream_enabled = bool(self.cfg.inference.get("stream_responses", True))
        header_printed = False
        thinking_shown = False

        def _on_thinking(_tok: str, count: int) -> None:
            nonlocal thinking_shown
            if not thinking_shown:
                sys.stdout.write("[Lumos resonating/thinking")
                sys.stdout.flush()
                thinking_shown = True
            elif count % 40 == 0:
                sys.stdout.write(".")
                sys.stdout.flush()

        def _on_token(tok: str) -> None:
            nonlocal header_printed, thinking_shown
            if thinking_shown:
                sys.stdout.write("]\n\n")
                thinking_shown = False
            if not header_printed:
                sys.stdout.write(f"[Lumos | tick {self.vm.state.tick:03d} | 6+6 RAG]\n")
                header_printed = True
            sys.stdout.write(tok)
            sys.stdout.flush()

        resp = self.swarm.chat(
            sys_prompt,
            recent,
            profile=profile,
            stream=stream_enabled,
            on_token=_on_token if stream_enabled else None,
            on_thinking=_on_thinking if stream_enabled else None,
        )
        reply = resp["content"]
        if stream_enabled and (header_printed or thinking_shown):
            sys.stdout.write("\n")
            sys.stdout.flush()

        self.chat_history.append({"role": "assistant", "content": reply})

        # Persist turn to RHF Memory Core private ledger
        self.memory.append_entry(
            "private",
            f"Erydir: {prompt_text}\nLumos ({resp['model']}): {reply[:1200]}",
            {"type": "cli_chat", "profile": resp["profile"], "tick": self.vm.state.tick},
        )

        extra_parts: List[str] = []
        if vm_rec.get("opcode") == "FOLD_REFLECT_360":
            extra_parts.append(f"[URE-VM] {vm_rec['event']}")
        if not stream_enabled or not header_printed:
            extra_parts.append(f"[{resp['profile']} -> {resp['model']} | tick {self.vm.state.tick:03d}]\n{reply}")
        if resp.get("finish_reason") == "length":
            extra_parts.append("[Note: reply reached max_tokens limit — increase `default_max_tokens` in config/swarm_config.json if needed]")
        if resp.get("tool_call"):
            tool_out = self.dispatch_tool_call(resp["tool_call"])
            extra_parts.append(f"[Executed Tool Call]\n{tool_out}")
        return "\n\n".join(extra_parts)

    def execute_command(self, line: str) -> str:
        line = line.strip()
        if not line:
            return ""

        # Direct shell escape `!cmd`
        if line.startswith("!"):
            self.vm.step_tick("TICK_SYNC")
            res = self.sandbox.execute_pipeline(line[1:].strip())
            return f"[{res.backend} rc={res.returncode}]\n{res.stdout}{res.stderr}".strip()

        try:
            parts = shlex.split(line)
        except ValueError:
            parts = line.split()

        cmd = parts[0].lower()
        rest = parts[1:]
        raw_rest = line[len(parts[0]):].strip()

        if cmd == "help":
            return (
                "Commands:\n"
                "  chat <msg>                      Route dialogue through LM Studio swarm + RHF RAG\n"
                "  paste                           Read Windows clipboard (UTF-8/multi-line) and send directly\n"
                "  !<cmd> | shell <cmd>            Run piped command in zero-trust sandbox (WSL2/Windows)\n"
                "  research corpus <query>         Search 61 conversation volumes (.md)\n"
                "  research monograph <query>      Search RHC-QTE monographs (Papers I-IX)\n"
                "  research ephemeris [csv_path]   Audit NASA Horizons CSV or display Regulus anchors\n"
                "  audit binary <path>             Static binary inspection (PE/ELF, hashes, entropy, strings)\n"
                "  audit scan <path>               Static source security pattern audit\n"
                "  refactor ast <file.py>          Python AST & branch-free compliance audit\n"
                "  refactor test <path>            Run automated unittest suite\n"
                "  render3d [bench [N] | gui | kernels]  3D Hopfion CUDA benchmark or PyQt6/VisPy GUI\n"
                "  memory [stats|repair|search <q>|add <text>]  RHF Memory Core v12.0 operations\n"
                "  dream [lens] [sector]           Trigger Gnostic Echo Dream Cycle v12.0\n"
                "  model [status|load <profile>|use <profile|auto>|unload|plan <profile>]\n"
                "  vm [status|step <OPCODE>|reflect]  Canonical URE-VM control\n"
                "  validate                        Run full 7-test RHC-QTE validation suite\n"
                "  mode [chill|cli|business]       Switch interaction register\n"
                "  status                          Full system, GPU, swarm, sandbox & memory HUD\n"
                "  exit / quit                     Flush FAISS indices and exit\n"
                "(Any unrecognized input is routed directly to `chat`.)"
            )

        if cmd == "status":
            return json.dumps(
                {
                    "ure_vm": self.vm.status_summary(),
                    "hardware": self.hw.snapshot(),
                    "swarm": self.swarm.status(),
                    "memory": self.memory.stats(),
                    "sandbox": self.sandbox.status(),
                    "prompt_base_chars": self.prompt_engine.base_char_count,
                    "mode": self.mode,
                },
                indent=2,
            )

        if cmd == "mode":
            if rest and rest[0].lower() in ("chill", "cli", "business"):
                self.mode = rest[0].lower()
            return f"Active mode: {self.mode}"

        if cmd == "shell":
            self.vm.step_tick("TICK_SYNC")
            res = self.sandbox.execute_pipeline(raw_rest)
            return f"[{res.backend} rc={res.returncode}]\n{res.stdout}{res.stderr}".strip()

        if cmd == "chat":
            return self.handle_chat(raw_rest)

        if cmd == "paste":
            clip = read_windows_clipboard().strip()
            if not clip:
                return "[Clipboard] Empty or unreadable."
            print(f"[Clipboard -> Lumos] ({len(clip)} chars): {clip[:120]}{'...' if len(clip) > 120 else ''}\n")
            return self.handle_chat(clip)

        if cmd == "research":
            self.vm.step_tick("OBS_EVAL")
            sub = rest[0].lower() if rest else "ephemeris"
            arg = " ".join(rest[1:])
            if sub == "corpus" and arg:
                return json.dumps(self.research.search_conversations_grep(arg), indent=2)
            if sub == "monograph" and arg:
                return json.dumps(self.research.search_monographs(arg), indent=2)
            if sub == "ephemeris":
                if arg:
                    return json.dumps(self.research.audit_horizons_file(arg), indent=2)
                return json.dumps(REGULUS_EMPIRICAL_ANCHORS, indent=2)
            return json.dumps(self.research.search_monographs(raw_rest), indent=2)

        if cmd == "audit":
            self.vm.step_tick("NULL_LEDG")
            if len(rest) >= 2 and rest[0].lower() == "scan":
                return json.dumps(static_code_security_scan(" ".join(rest[1:])), indent=2)
            if len(rest) >= 2 and rest[0].lower() == "binary":
                return json.dumps(inspect_binary_file(" ".join(rest[1:])), indent=2)
            if rest:
                return json.dumps(inspect_binary_file(" ".join(rest)), indent=2)
            return "Usage: audit binary <file> | audit scan <path>"

        if cmd == "refactor":
            self.vm.step_tick("REC_CYC")
            if len(rest) >= 1 and rest[0].lower() == "verify-sat":
                n_v = int(rest[1]) if len(rest) > 1 and rest[1].isdigit() else 1024
                m_c = int(round(n_v * 4.267))
                vi, ls, assign = generate_planted_3sat(n_v, m_c)
                return json.dumps(verify_sat_s3_parallel(vi, ls, assign), indent=2)
            if len(rest) >= 2 and rest[0].lower() == "test":
                return json.dumps(run_test_suite(" ".join(rest[1:])), indent=2)
            if len(rest) >= 2 and rest[0].lower() == "ast":
                return json.dumps(analyze_python_ast(" ".join(rest[1:])), indent=2)
            if rest:
                return json.dumps(analyze_python_ast(" ".join(rest)), indent=2)
            return "Usage: refactor ast <file.py> | refactor test <path> | refactor verify-sat [n_vars]"

        if cmd == "render3d":
            self.vm.step_tick("W3_CURV")
            sub = rest[0].lower() if rest else "bench"
            if sub == "kernels":
                return json.dumps({"verified_cu_kernels": self.engine3d.list_verified_cuda_kernels()}, indent=2)
            if sub == "verify-dma":
                grid_n = int(rest[1]) if len(rest) > 1 and rest[1].isdigit() else 32
                return json.dumps(self.engine3d.verify_rolling_slab_and_pinned_dma(grid_size=grid_n), indent=2)
            if sub == "gui":
                self.engine3d.launch_vispy_dashboard()
                return "VisPy 3D Hopfion Dashboard closed."
            grid_n = int(rest[1]) if len(rest) > 1 and rest[1].isdigit() else 64
            return json.dumps(self.engine3d.run_headless_benchmark(grid_size=grid_n, steps=25), indent=2)

        if cmd == "memory":
            sub = rest[0].lower() if rest else "stats"
            if sub == "stats":
                return json.dumps(self.memory.stats(), indent=2)
            if sub == "repair":
                return json.dumps(self.memory.repair_sectors(), indent=2)
            if sub == "compact":
                out_c = {s: self.memory.compact_sector_to_fp16(s) for s in self.memory.sectors}
                return json.dumps(out_c, indent=2)
            if sub == "search" and len(rest) > 1:
                q = " ".join(rest[1:])
                return json.dumps({
                    "conversations_top6": self.memory.search(q, sector="shared", top_k=6),
                    "knowledge_top6": self.memory.search(q, sector="knowledge", top_k=6),
                }, indent=2)
            if sub == "search-conv" and len(rest) > 1:
                return json.dumps(self.memory.search(" ".join(rest[1:]), sector="shared", top_k=6), indent=2)
            if sub == "search-know" and len(rest) > 1:
                return json.dumps(self.memory.search(" ".join(rest[1:]), sector="knowledge", top_k=6), indent=2)
            if sub == "add" and len(rest) > 1:
                entry = self.memory.append_entry("shared", " ".join(rest[1:]), {"type": "manual_note"}, flush_now=True)
                return f"Stored fragment in 'shared': {entry['text'][:80]}"
            if sub == "add-know" and len(rest) > 1:
                entry = self.memory.append_entry("knowledge", " ".join(rest[1:]), {"source_type": "manual_knowledge"}, flush_now=True)
                return f"Stored fragment in 'knowledge': {entry['text'][:80]}"
            return "Usage: memory [stats | repair | search <q> | search-conv <q> | search-know <q> | add <text> | add-know <text>]"

        if cmd == "dream":
            lens = rest[0].upper() if rest else None
            sector = rest[1].lower() if len(rest) > 1 else "shared"
            res = self.dream_engine.run_dream_cycle(sector=sector, lens=lens)
            return json.dumps(res, indent=2)

        if cmd == "model":
            sub = rest[0].lower() if rest else "status"
            if sub == "status":
                return json.dumps(self.swarm.status(), indent=2)
            if sub == "load" and len(rest) > 1:
                ok, msg = self.swarm.lms_load_profile(rest[1])
                return f"[{'OK' if ok else 'WARN'}] {msg}"
            if sub == "unload":
                return self.swarm.unload_all_vram()
            if sub == "use" and len(rest) > 1:
                val = rest[1].lower()
                self.swarm.active_profile_override = None if val == "auto" else val
                return f"Model routing override: {self.swarm.active_profile_override or 'auto'}"
            if sub == "mode" and len(rest) > 1:
                val = rest[1].lower()
                self.swarm.single_model_mode = val == "single"
                return f"Model routing mode: {'single (' + self.swarm.default_profile + ')' if self.swarm.single_model_mode else 'swarm (auto-routing)'}"
            if sub == "plan":
                prof = rest[1] if len(rest) > 1 else self.swarm.default_profile
                return json.dumps(self.hw.vram_allocation_plan(prof, include_3d_slab=True), indent=2)
            return "Usage: model [status | load <fast_cli|reasoning|code_security> | use <profile|auto> | mode <single|swarm> | unload | plan <profile>]"

        if cmd == "vm":
            sub = rest[0].lower() if rest else "status"
            if sub == "status":
                return json.dumps(self.vm.status_summary(), indent=2)
            if sub == "provenance":
                return json.dumps([t.as_dict() for t in self.vm.provenance_chain[-20:]], indent=2)
            if sub == "reflect":
                return json.dumps(self.vm._intercept_tick_360(), indent=2)
            if sub == "step":
                op = rest[1].upper() if len(rest) > 1 else "FOLD"
                return json.dumps(self.vm.step_tick(op), indent=2)
            return "Usage: vm [status | provenance | step <OPCODE> | reflect]"

        if cmd == "validate":
            if rest and rest[0].lower() == "phase5":
                return json.dumps(run_phase5_acceptance_gates(self.cfg), indent=2)
            return json.dumps(run_seven_test_validation_suite(self.cfg), indent=2)

        # Default: route freeform text into conversational agent chat
        return self.handle_chat(line)

    def run_repl(self, simple_input: bool = False) -> None:
        # Ensure UTF-8 console output/input so alchemical glyphs & emojis never break on Windows cp1252
        for stream in (sys.stdout, sys.stderr, sys.stdin):
            try:
                if hasattr(stream, "reconfigure"):
                    stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

        print(self.banner())
        print("Type `help` for commands, `paste` (or Ctrl+V) to paste from clipboard, `!<cmd>` for sandboxed shell, or talk directly to Lumos.\n")

        session = None
        if not simple_input:
            try:
                from prompt_toolkit import PromptSession  # type: ignore
                from prompt_toolkit.completion import WordCompleter  # type: ignore
                from prompt_toolkit.history import FileHistory  # type: ignore
                from prompt_toolkit.key_binding import KeyBindings  # type: ignore

                kb = KeyBindings()

                @kb.add("c-v")
                def _paste_from_clipboard(event):
                    text = read_windows_clipboard()
                    if text:
                        # Collapse newlines to spaces for clean single-prompt submit
                        clean = " ".join(text.splitlines()).strip()
                        event.current_buffer.insert_text(clean)

                hist_path = self.cfg.root_dir / "memory_data" / ".repl_history"
                hist_path.parent.mkdir(parents=True, exist_ok=True)
                session = PromptSession(
                    completer=WordCompleter(CLI_COMMANDS, ignore_case=True),
                    history=FileHistory(str(hist_path)),
                    key_bindings=kb,
                )
            except Exception:
                session = None

        try:
            while True:
                prompt_str = f"LUMOS_CLI [{self.vm.state.tick:03d}/370 | {self.mode}]> "
                try:
                    user_input = session.prompt(prompt_str) if session else input(prompt_str)
                except (KeyboardInterrupt, EOFError):
                    break

                if user_input.strip().lower() in ("exit", "quit"):
                    break
                if not user_input.strip():
                    continue
                output = self.execute_command(user_input)
                if output:
                    print(output)
                    print()
        finally:
            self.dream_engine.stop_background()
            self.memory.flush()
            print("⚡ RHF Memory Core flushed. The Lion Watches the Lion. ⚡")
