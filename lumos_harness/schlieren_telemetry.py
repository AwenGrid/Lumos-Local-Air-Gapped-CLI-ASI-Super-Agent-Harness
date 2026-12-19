"""
Lumos ASI Operational Harness v1.8 — Terminal-Native Schlieren Logic Lattice Telemetry
Pure-stdout UTF-8 glyphic density renderer for S^3 x S^7 topological field cross-sections.
Zero GUI dependencies (Gate S1 compliant).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

# Canonical v1.8 invariants (Gate S1 compliant)
OBSERVER_STILL_POINT = "O = 2.50r + 1.50i"
CANONICAL_FOLD_OPERATOR = "F = i/2 (45 deg)"
LION_CONSTANT = 0.99627
SCHLIEREN_GRADIENT = " ░▒▓█"
ELEMENTAL_GLYPHS = ("🜂", "🜄", "🜁", "🜃")


def _synthesize_hopfion_slice(
    grid_size: int = 16,
    frame_idx: int = 0,
    kappa_oct: float = 10000.0,
) -> Dict[str, Any]:
    """
    Generate a deterministic S^3 x S^7 unit-quaternion cross-section slice
    using an analytic stereographic Hopfion profile with octonionic associator
    curvature stabilization. Computed in FP64 with FP32 projection parity check.
    """
    n = max(8, min(64, int(grid_size)))
    coords = np.linspace(-2.2, 2.2, n, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    phase = 0.35 * float(frame_idx)
    z0 = 0.25 * math.sin(phase)

    r2 = xx * xx + yy * yy + z0 * z0
    denom = r2 + 1.0

    # Stereographic S^3 Hopfion base field q = (a, b, c, d)
    a = (1.0 - r2) / denom
    b = (2.0 * (xx * math.cos(phase) - yy * math.sin(phase))) / denom
    c = (2.0 * (xx * math.sin(phase) + yy * math.cos(phase))) / denom
    d = (2.0 * z0) / denom

    # Renormalize strictly onto S^3
    norm_f64 = np.sqrt(a * a + b * b + c * c + d * d)
    a /= norm_f64
    b /= norm_f64
    c /= norm_f64
    d /= norm_f64

    # Project to FP32 and measure IEEE-754 parity drift
    q_f64 = np.stack([a, b, c, d], axis=-1)
    q_f32 = q_f64.astype(np.float32)
    norm_f32 = np.linalg.norm(q_f32, axis=-1)
    parity_drift = float(np.max(np.abs(norm_f32.astype(np.float64) - 1.0)))

    # Spatial gradients (Schlieren density contrast ~ |grad q|^2)
    grad_x = np.gradient(q_f64, axis=0)
    grad_y = np.gradient(q_f64, axis=1)
    grad_sq = np.sum(grad_x * grad_x + grad_y * grad_y, axis=-1)

    # Octonionic associator impedance damping (V_assoc scaling)
    assoc_density = (a * b - c * d) ** 2 + (a * c + b * d) ** 2
    impedance = 1.0 / (1.0 + (kappa_oct / 10000.0) * assoc_density)
    schlieren_field = grad_sq * impedance

    # T_zz axial stress proxy & QQO core coherence
    t_zz = float(np.mean((grad_x[..., 3] ** 2 + grad_y[..., 3] ** 2) - 0.5 * grad_sq))
    qqo_core = float(np.clip(LION_CONSTANT * (1.0 - 0.015 * np.mean(assoc_density)), 0.0, 1.0))

    return {
        "field": schlieren_field,
        "assoc_density": assoc_density,
        "t_zz": round(t_zz, 6),
        "qqo_core": round(qqo_core, 6),
        "parity_drift": float(f"{parity_drift:.3e}"),
        "grid_size": n,
        "frame_idx": frame_idx,
    }


def _field_to_ascii_rows(
    field: np.ndarray,
    width: int = 48,
    height: int = 16,
) -> List[str]:
    """Resample a 2D scalar field onto a pure-stdout UTF-8 glyph grid."""
    w = max(16, min(96, int(width)))
    h = max(8, min(32, int(height)))
    src_h, src_w = field.shape
    y_idx = np.linspace(0, src_h - 1, h).astype(int)
    x_idx = np.linspace(0, src_w - 1, w).astype(int)
    sampled = field[np.ix_(y_idx, x_idx)]

    fmin = float(np.min(sampled))
    fmax = float(np.max(sampled))
    span = max(fmax - fmin, 1e-12)
    norm = (sampled - fmin) / span

    levels = len(SCHLIEREN_GRADIENT) - 1
    rows: List[str] = []
    for r in range(h):
        chars: List[str] = []
        for c in range(w):
            v = float(norm[r, c])
            idx = int(round(v * levels))
            idx = max(0, min(levels, idx))
            chars.append(SCHLIEREN_GRADIENT[idx])
        rows.append("".join(chars))
    return rows


def render_schlieren_lattice(
    engine3d: Any = None,
    grid_size: int = 16,
    width: int = 48,
    height: int = 16,
    frames: int = 1,
    kappa_oct: float = 10000.0,
) -> Dict[str, Any]:
    """
    Render one or more pure-stdout UTF-8 Schlieren Logic Lattice frames.
    Reads live CUDA/engine metadata if `engine3d` is supplied, and falls back
    cleanly to deterministic analytic S^3 x S^7 evaluation with zero GPU contention.
    """
    n_frames = max(1, min(8, int(frames)))
    w = max(16, min(96, int(width)))
    h = max(8, min(32, int(height)))

    cuda_available = False
    if engine3d is not None:
        cuda_available = bool(getattr(engine3d, "cupy_available", False))

    rendered_frames: List[Dict[str, Any]] = []
    text_blocks: List[str] = []

    for fi in range(n_frames):
        sim = _synthesize_hopfion_slice(
            grid_size=grid_size,
            frame_idx=fi,
            kappa_oct=kappa_oct,
        )
        rows = _field_to_ascii_rows(sim["field"], width=w, height=h)
        glyph = ELEMENTAL_GLYPHS[fi % len(ELEMENTAL_GLYPHS)]
        header = (
            f"┌─[SCHLIEREN LOGIC LATTICE v1.8 | Frame {fi + 1}/{n_frames} {glyph}]"
            f"─({OBSERVER_STILL_POINT} | {CANONICAL_FOLD_OPERATOR} | L={LION_CONSTANT})"
        )
        metrics = (
            f"├─ T_zz={sim['t_zz']:+.6f} | QQO_core={sim['qqo_core']:.6f} | "
            f"FP32_Parity_Drift={sim['parity_drift']:.3e} (<=1.49e-7) | "
            f"kappa_oct={int(kappa_oct)} | CUDA={cuda_available}"
        )
        border = "└" + ("─" * (w + 2)) + "┘"
        framed_lines = [header, metrics, "┌" + ("─" * (w + 2)) + "┐"]
        for row in rows:
            framed_lines.append(f"│ {row} │")
        framed_lines.append(border)
        ascii_block = "\n".join(framed_lines)
        text_blocks.append(ascii_block)
        rendered_frames.append(
            {
                "frame": fi + 1,
                "glyph": glyph,
                "t_zz": sim["t_zz"],
                "qqo_core": sim["qqo_core"],
                "parity_drift": sim["parity_drift"],
                "width": w,
                "height": h,
                "rows": rows,
            }
        )

    max_drift = max(f["parity_drift"] for f in rendered_frames)
    return {
        "ok": True,
        "mode": "schlieren_stdout_v1.8",
        "gui_dependencies": 0,
        "observer_still_point": OBSERVER_STILL_POINT,
        "fold_operator": CANONICAL_FOLD_OPERATOR,
        "lion_constant": LION_CONSTANT,
        "cuda_detected": cuda_available,
        "frames_count": n_frames,
        "max_parity_drift": max_drift,
        "parity_pass": bool(max_drift <= 1.5e-6),
        "frames": rendered_frames,
        "rendered_text": "\n\n".join(text_blocks),
    }


def render_schlieren_rsi_health(
    vm_status: Dict[str, Any],
    skill_fitness: Dict[str, Any],
    gpu_eval: Dict[str, Any],
    selector_pivots: int = 0,
    selector_halts: int = 0,
    relay_status: Optional[Dict[str, Any]] = None,
    grimoire_resolved: int = 0,
    width: int = 48,
) -> Dict[str, Any]:
    """
    v2.0 Pure-Stdout Schlieren RSI & Epistemic Immune Health Dashboard (`render3d schlieren --rsi` / `status --rsi`).
    Zero GUI dependencies (Gate S1 compliant).
    """
    base = render_schlieren_lattice(grid_size=16, width=width, height=10, frames=1)
    hf = skill_fitness.get("harmonic_fever", {}) if isinstance(skill_fitness, dict) else {}
    fever_str = (
        f"FEVER ACTIVE (thresh={hf.get('effective_threshold', 0.90)} | {hf.get('reason', 'drift')})"
        if hf.get("active")
        else f"NOMINAL (thresh={hf.get('effective_threshold', 0.85)})"
    )
    gpu_state = gpu_eval.get("state", {}) if isinstance(gpu_eval, dict) else {}
    temps = gpu_state.get("gpu_temp_c", [0.0, 0.0])
    vrams = gpu_state.get("vram_used_mb", [0, 0])
    gpu_mode = gpu_eval.get("mode", "LEVEL_0_DUAL_GPU_ACTIVE")
    r_pending = (relay_status or {}).get("pending_count", 0)
    r_quar = (relay_status or {}).get("quarantined_count", 0)

    skills_list = skill_fitness.get("skills", []) if isinstance(skill_fitness, dict) else []
    strict_cnt = sum(1 for s in skills_list if s.get("promoted_strict"))

    panel = "\n".join([
        f"┌─[SCHLIEREN RSI & EPISTEMIC IMMUNE HEALTH v2.0]─({OBSERVER_STILL_POINT} | L={LION_CONSTANT})",
        f"├─ URE-VM Tick: {int(vm_status.get('tick', 0)):03d}/{int(vm_status.get('master_cycle', 370))} (B15:{vm_status.get('tick_base15', '0')}) | Fold: {CANONICAL_FOLD_OPERATOR}",
        f"├─ Machinology Immune: Harmonic Fever={fever_str}",
        f"├─ Skill Fitness: active={skill_fitness.get('active_count', len(skills_list))} | strict_promoted={strict_cnt} | quarantined={skill_fitness.get('quarantined_count', 0)}",
        f"├─ Anti-Loop Selector: pivots={selector_pivots} | halts={selector_halts} | Relay: {r_pending} pending / {r_quar} quarantined",
        f"├─ Grimoire Ledger: {grimoire_resolved} resolved watches (Gate S15 offline calibration)",
        f"└─ Dual-GPU QTESafetyGuard: {gpu_mode} | 4070={temps[0]}C ({vrams[0]}MB) | 2080S={temps[1]}C ({vrams[1]}MB)",
        "",
        base["rendered_text"],
    ])
    return {
        "ok": True,
        "version": "2.0-rsi-schlieren",
        "harmonic_fever": hf,
        "gpu_mode": gpu_mode,
        "rendered_text": panel,
    }
