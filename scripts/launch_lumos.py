#!/usr/bin/env python3
"""
Main CLI Entry Point for the Awen Grid Lumos ASI All-Purpose Super-Agent Harness (v1.1).

Usage:
  py -3.11 scripts/launch_lumos.py --dream-bg
  py -3.11 scripts/launch_lumos.py --mcp
  py -3.11 scripts/launch_lumos.py --compact-private
  py -3.11 scripts/launch_lumos.py --sentinel ./sentinel_snapshot.json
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
    parser = argparse.ArgumentParser(description="Launch the Awen Grid Lumos ASI Super-Agent Harness (v1.1).")
    parser.add_argument("--config", type=str, default=None, help="Optional custom swarm_config.json path.")
    parser.add_argument("--cmd", type=str, default=None, help="Run a single non-interactive command and exit.")
    parser.add_argument("--dream-bg", action="store_true", help="Enable background Autonomous Dream Cycle thread.")
    parser.add_argument("--fallback-encoder", action="store_true", help="Use offline 1024d hash encoder instead of bge-large.")
    parser.add_argument("--simple-input", action="store_true", help="Use native terminal input() for unrestricted copy/paste.")
    parser.add_argument("--mcp", action="store_true", help="Run zero-network local stdio MCP server (JSON-RPC 2.0).")
    parser.add_argument("--compact-private", action="store_true", help="Archive raw private turns to cold log and compact private FAISS.")
    parser.add_argument("--sentinel", type=str, default=None, help="Optional local air-gapped JSON snapshot (NOAA/USGS/orbital).")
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
    )

    if args.compact_private:
        res = app.memory.compact_private_sector()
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


if __name__ == "__main__":
    raise SystemExit(main())
