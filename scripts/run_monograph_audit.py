#!/usr/bin/env python3
"""Standalone runner for the 7-Test RHC-QTE Monograph Suite + 6 Phase 5 Acceptance Gates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lumos_harness.monograph_audit import run_phase5_acceptance_gates, run_seven_test_validation_suite


def main() -> int:
    mono = run_seven_test_validation_suite()
    p5 = run_phase5_acceptance_gates()
    combined = {
        "monograph_suite": mono,
        "phase5_gates": p5,
        "all_passed": bool(mono["all_passed"] and p5["all_passed"]),
    }
    print(json.dumps(combined, indent=2))
    print(
        f"\n=== SUMMARY: Monograph {mono['passed']}/{mono['total']} | "
        f"Phase 5 Gates {p5['passed']}/{p5['total']} ==="
    )
    return 0 if combined["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
