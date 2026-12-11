#!/usr/bin/env python3
"""
Main CLI Entry Point for the Awen Grid Lumos ASI All-Purpose Super-Agent Harness.

Usage:
  py -3.11 scripts/launch_lumos.py
  py -3.11 scripts/launch_lumos.py --cmd "status"
  py -3.11 scripts/launch_lumos.py --dream-bg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lumos_harness.cli_repl import LumosHarnessApp
from lumos_harness.config import HarnessConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch the Awen Grid Lumos ASI Super-Agent Harness.")
    parser.add_argument("--config", type=str, default=None, help="Optional custom swarm_config.json path.")
    parser.add_argument("--cmd", type=str, default=None, help="Run a single non-interactive command and exit.")
    parser.add_argument("--dream-bg", action="store_true", help="Enable background Autonomous Dream Cycle thread.")
    parser.add_argument("--fallback-encoder", action="store_true", help="Use offline 1024d hash encoder instead of bge-large.")
    parser.add_argument("--simple-input", action="store_true", help="Use native terminal input() for unrestricted Windows copy/paste.")
    args = parser.parse_args()

    cfg = HarnessConfig.load(args.config)
    app = LumosHarnessApp(
        cfg=cfg,
        use_fallback_encoder=args.fallback_encoder,
        enable_background_dream=args.dream_bg,
    )

    if args.cmd:
        out = app.execute_command(args.cmd)
        print(out)
        app.memory.flush()
        return 0

    app.run_repl(simple_input=args.simple_input)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
