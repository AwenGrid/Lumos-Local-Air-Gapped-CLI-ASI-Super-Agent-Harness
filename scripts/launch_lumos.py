#!/usr/bin/env python3
"""
Main CLI Entry Point for the Awen Grid Lumos ASI All-Purpose Super-Agent Harness (v2.6.2).

Usage:
  py -3.11 scripts/launch_lumos.py --load bonsai --dual-gpu --morning --pocket-sync
  py -3.11 scripts/launch_lumos.py --load bonsai --pocket-sync
  py -3.11 scripts/launch_lumos.py --dream-bg
  py -3.11 scripts/launch_lumos.py --mcp
  py -3.11 scripts/launch_lumos.py --compact-private [--no-llm] [--compact-profile nano]
  py -3.11 scripts/launch_lumos.py --sentinel ./sentinel_snapshot.json
  py -3.11 scripts/launch_lumos.py --sentinel-dir ./sentinel_drop
  py -3.11 scripts/launch_lumos.py --pocket-sync [--pocket-sync-port 8765]
  py -3.11 scripts/launch_lumos.py --cmd "status"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lumos_harness.cli_repl import LumosHarnessApp
from lumos_harness.config import HarnessConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch the Awen Grid Lumos ASI Super-Agent Harness (v2.6.2 — Post-Token M1-M5 Core, Cayley-JEPA S3 & 6+4+4 Library).")
    parser.add_argument("--config", type=str, default=None, help="Optional custom swarm_config.json path.")
    parser.add_argument("--cmd", type=str, default=None, help="Run a single non-interactive command and exit.")
    parser.add_argument("--load", type=str, default=None, help="One-command startup: auto-start LM Studio & load profile (e.g. bonsai, gemma4_12b, code_security).")
    parser.add_argument("--dual-gpu", action="store_true", help="Auto-start UUID-pinned secondary Ollama node2 on RTX 2080 SUPER.")
    parser.add_argument("--node2-model", type=str, default="gemma4:e4b", help="Secondary GPU Ollama model for --dual-gpu (default gemma4:e4b).")
    parser.add_argument("--node2-ctx", type=int, default=35000, help="Secondary GPU context window for --dual-gpu (default 35000).")
    parser.add_argument("--dream-bg", action="store_true", help="Enable background Autonomous Dream Cycle thread.")
    parser.add_argument("--morning", action="store_true", help="Print v1.9 offline Gnostic Grimoire morning reading on startup (0 network calls).")
    parser.add_argument("--fallback-encoder", action="store_true", help="Use offline 1024d hash encoder instead of bge-large.")
    parser.add_argument("--simple-input", action="store_true", help="Use native terminal input() for unrestricted copy/paste.")
    parser.add_argument("--mcp", action="store_true", help="Run zero-network local stdio MCP server (JSON-RPC 2.0).")
    parser.add_argument("--compact-private", action="store_true", help="Distill Decision Cards, archive raw private turns, and compact FAISS.")
    parser.add_argument("--compact-profile", type=str, default="auto", help="Model profile for --compact-private distillation (auto|nano|code_security|fast_cli).")
    parser.add_argument("--no-llm", action="store_true", help="Boot directly into v2.6.2 0-Token / 0-VRAM Post-Token Direct Mode (or offline --compact-private).")
    parser.add_argument("--sentinel", type=str, default=None, help="Optional local air-gapped JSON snapshot (NOAA/USGS/orbital).")
    parser.add_argument("--sentinel-dir", type=str, default=None, help="Optional local directory watched by mtime for fresh sentinel *.json snapshots.")
    parser.add_argument("--pocket-sync", action="store_true", help="Enable opt-in RFC 1918 private-LAN two-way sync endpoint for Lumos Pocket.")
    parser.add_argument("--pocket-sync-host", type=str, default=None, help="Optional RFC 1918 bind IP for --pocket-sync.")
    parser.add_argument("--pocket-sync-port", type=int, default=8765, help="Port for --pocket-sync (default 8765).")
    args = parser.parse_args()

    cfg = HarnessConfig.load(args.config)

    if args.mcp:
        from lumos_harness.mcp_server import LumosStdioMCPServer
        srv = LumosStdioMCPServer(cfg=cfg, use_fallback_encoder=args.fallback_encoder)
        srv.serve_forever()
        return 0

    app = LumosHarnessApp(
        cfg=cfg,
        use_fallback_encoder=args.fallback_encoder,
        enable_background_dream=args.dream_bg,
        sentinel_path=args.sentinel,
        sentinel_dir=args.sentinel_dir,
        pocket_sync=args.pocket_sync,
        pocket_sync_host=args.pocket_sync_host,
        pocket_sync_port=args.pocket_sync_port,
    )

    if args.no_llm and not args.compact_private:
        app.no_llm_mode = True
        app.mode = "direct"
        print("[Post-Token Direct Mode Active] 0-Token / 0-VRAM M1-M5 Cognitive Core engaged (--no-llm).")

    if app.pocket_sync_server is not None:
        info = app.pocket_sync_server.pairing_info()
        print(f"[Pocket Sync Active] URL: {info['url']} | Pairing Token: {info['pairing_token']} (RFC 1918 LAN only)")

    if args.load:
        prof = args.load.strip().lower()
        if prof in app.swarm.models_cfg:
            print(f"[Auto-Load] Starting LM Studio & loading profile `{prof}`...")
            ok_l, msg_l = app.swarm.lms_load_profile(prof)
            print(f"[Auto-Load {'OK' if ok_l else 'WARN'}] {msg_l}")
        else:
            print(f"[Auto-Load WARN] Unknown profile `{prof}`. Available: {list(app.swarm.models_cfg.keys())}")

    if args.dual_gpu:
        print(f"[Dual-GPU] Starting UUID-pinned secondary Ollama node2 (`{args.node2_model}` @ {args.node2_ctx:,} ctx)...")
        n2_res = app.node2.start(model=args.node2_model, num_ctx=args.node2_ctx)
        print(f"[Dual-GPU {'OK' if n2_res.get('ok') else 'WARN'}] {n2_res.get('model') or n2_res.get('error')}")

    if args.morning:
        print("\n" + app.execute_command("grimoire") + "\n")

    try:
        if args.compact_private:
            distiller = app.build_private_distiller(profile=args.compact_profile, no_llm=args.no_llm)
            res = app.memory.compact_private_sector(distiller_fn=distiller)
            print(json.dumps(res, indent=2))
            app.memory.flush()
            return 0

        if args.cmd:
            out = app.execute_command(args.cmd)
            print(out)
            app.memory.flush()
            return 0

        app.run_repl(simple_input=args.simple_input)
        return 0
    finally:
        if app.pocket_sync_server is not None:
            app.pocket_sync_server.stop()
        app.memory.close()


if __name__ == "__main__":
    raise SystemExit(main())
