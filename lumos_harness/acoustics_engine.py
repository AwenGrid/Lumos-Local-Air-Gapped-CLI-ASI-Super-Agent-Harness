"""
acoustics_engine.py — v1.7 Acoustics, Inverse Sabine & Spectral FFT DSP Workbench.

Pure-Python / NumPy port of the mathematical core from:
  - Audio-Signal-Processing-ANF-Interface (Forward/Inverse Sabine T60 + 3D RIR modes)
  - Acoustic-Neural-Field-Mapping-ANF-M (Spectral FFT peak & harmonic resonance analyzer)

Includes:
  - Forward Sabine & Eyring reverberation time (T60) solver
  - Inverse Sabine solver (recovers room Volume or mean absorption alpha from measured T60)
  - 3D Rectangular Room Eigenmodes (axial, tangential, oblique) + Schroeder frequency
  - Pure-Python WAV FFT peak analyzer checking proximity to Awen & megalithic resonance bands
    (7.83 Hz Schumann, 110 Hz megalithic chamber, 432 / 465 / 528 / 741 / 963 / 1260 Hz)
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .sandbox import resolve_safe_path

SPEED_OF_SOUND_M_S = 343.0
SABINE_CONST = 0.161  # metric SI constant: T60 = 0.161 * V / (S * alpha)

REFERENCE_FREQUENCIES_HZ = {
    "schumann_fundamental": 7.83,
    "megalithic_chamber_110": 110.0,
    "heart_432": 432.0,
    "wardenclyffe_465": 465.0,
    "phi_528": 528.0,
    "blade_741": 741.0,
    "watcher_963": 963.0,
    "grid_1260": 1260.0,
}


def sabine_forward(volume_m3: float, surface_area_m2: float, alpha: float) -> Dict[str, Any]:
    """Computes forward Sabine and Norris-Eyring T60 reverberation times (seconds)."""
    v = float(volume_m3)
    s = float(surface_area_m2)
    a = float(alpha)
    if v <= 0 or s <= 0 or not (0.0 < a <= 1.0):
        return {"ok": False, "error": "Require volume_m3 > 0, surface_area_m2 > 0, and 0 < alpha <= 1."}
    abs_sabins = s * a
    t60_sabine = SABINE_CONST * v / abs_sabins
    t60_eyring = (
        SABINE_CONST * v / (-s * math.log(1.0 - a))
        if a < 0.999999
        else 0.0
    )
    # Critical distance (omnidirectional source Q=1) and Schroeder crossover frequency
    critical_dist_m = 0.057 * math.sqrt(v / max(t60_sabine, 1e-9))
    schroeder_hz = 2000.0 * math.sqrt(t60_sabine / v)
    return {
        "ok": True,
        "mode": "forward_sabine",
        "volume_m3": round(v, 4),
        "surface_area_m2": round(s, 4),
        "mean_absorption_alpha": round(a, 5),
        "total_absorption_sabins_m2": round(abs_sabins, 4),
        "t60_sabine_s": round(t60_sabine, 4),
        "t60_eyring_s": round(t60_eyring, 4),
        "critical_distance_m": round(critical_dist_m, 4),
        "schroeder_frequency_hz": round(schroeder_hz, 2),
    }


def sabine_inverse(
    t60_s: float,
    surface_area_m2: float,
    volume_m3: Optional[float] = None,
    alpha: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Inverse Sabine Solver:
      - Given (t60_s, surface_area_m2, volume_m3) -> recovers mean absorption coefficient alpha.
      - Given (t60_s, surface_area_m2, alpha)     -> recovers room volume_m3.
    """
    t60 = float(t60_s)
    s = float(surface_area_m2)
    if t60 <= 0 or s <= 0:
        return {"ok": False, "error": "Require t60_s > 0 and surface_area_m2 > 0."}
    if volume_m3 is not None and volume_m3 > 0:
        v = float(volume_m3)
        rec_alpha = SABINE_CONST * v / (s * t60)
        return {
            "ok": True,
            "mode": "inverse_sabine_solve_alpha",
            "t60_s": round(t60, 4),
            "surface_area_m2": round(s, 4),
            "volume_m3": round(v, 4),
            "recovered_alpha": round(rec_alpha, 5),
            "physically_valid_alpha": 0.0 < rec_alpha <= 1.0,
            "recovered_sabins_m2": round(s * rec_alpha, 4),
        }
    if alpha is not None and 0.0 < alpha <= 1.0:
        a = float(alpha)
        rec_vol = (t60 * s * a) / SABINE_CONST
        return {
            "ok": True,
            "mode": "inverse_sabine_solve_volume",
            "t60_s": round(t60, 4),
            "surface_area_m2": round(s, 4),
            "mean_absorption_alpha": round(a, 5),
            "recovered_volume_m3": round(rec_vol, 4),
        }
    return {"ok": False, "error": "Provide either volume_m3 > 0 (to solve alpha) or 0 < alpha <= 1 (to solve volume_m3)."}


def compute_room_rir_modes(
    lx: float,
    ly: float,
    lz: float,
    alpha: float = 0.12,
    max_order: int = 3,
    top_modes: int = 15,
) -> Dict[str, Any]:
    """Computes 3D rectangular chamber eigenmodes (axial/tangential/oblique) + Sabine T60."""
    dims = (float(lx), float(ly), float(lz))
    if any(d <= 0 for d in dims):
        return {"ok": False, "error": "All room dimensions (Lx, Ly, Lz) must be > 0 meters."}
    vol = dims[0] * dims[1] * dims[2]
    area = 2.0 * (dims[0] * dims[1] + dims[1] * dims[2] + dims[0] * dims[2])
    sab = sabine_forward(vol, area, alpha)

    modes: List[Dict[str, Any]] = []
    mo = max(1, min(6, int(max_order)))
    for nx_i in range(0, mo + 1):
        for ny_i in range(0, mo + 1):
            for nz_i in range(0, mo + 1):
                if nx_i == 0 and ny_i == 0 and nz_i == 0:
                    continue
                freq = (SPEED_OF_SOUND_M_S / 2.0) * math.sqrt(
                    (nx_i / dims[0]) ** 2 + (ny_i / dims[1]) ** 2 + (nz_i / dims[2]) ** 2
                )
                nonzero = sum(1 for k in (nx_i, ny_i, nz_i) if k > 0)
                mtype = "axial" if nonzero == 1 else ("tangential" if nonzero == 2 else "oblique")
                modes.append({"indices": [nx_i, ny_i, nz_i], "type": mtype, "freq_hz": round(freq, 2)})

    modes.sort(key=lambda m: m["freq_hz"])
    return {
        "ok": True,
        "dimensions_m": {"Lx": dims[0], "Ly": dims[1], "Lz": dims[2]},
        "sabine": sab,
        "lowest_axial_hz": next((m["freq_hz"] for m in modes if m["type"] == "axial"), None),
        "modes": modes[: max(1, min(50, int(top_modes)))],
    }


def analyze_wav_fft(
    wav_rel_path: str,
    sandbox_root: str | Path,
    top_peaks: int = 8,
) -> Dict[str, Any]:
    """Read-only WAV FFT spectral analyzer confined to `sandbox_workspace/` (Gate S4)."""
    root = Path(sandbox_root).resolve()
    cand = Path(wav_rel_path)
    full = cand if cand.is_absolute() else (root / cand)
    safe_path = resolve_safe_path(full, [root])
    if not safe_path.exists():
        return {"ok": False, "error": f"WAV file not found inside sandbox_workspace: {wav_rel_path}"}

    with wave.open(str(safe_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(min(nframes, sr * 15))  # cap analysis at 15s for fast CLI

    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        return {"ok": False, "error": f"Unsupported WAV sample width: {sw} bytes (use 8-bit or 16-bit PCM)."}

    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    if data.size < 16:
        return {"ok": False, "error": "WAV audio too short for FFT analysis."}

    window = np.hanning(data.size)
    spec = np.abs(np.fft.rfft(data * window))
    freqs = np.fft.rfftfreq(data.size, d=1.0 / sr)
    rms = float(np.sqrt(np.mean(data ** 2)))
    centroid = float(np.sum(freqs * spec) / max(float(np.sum(spec)), 1e-12))

    # Extract top distinct spectral peaks (local maxima)
    k = max(1, min(20, int(top_peaks)))
    if spec.size > 3:
        is_peak = (spec[1:-1] > spec[:-2]) & (spec[1:-1] >= spec[2:])
        peak_idxs = np.where(is_peak)[0] + 1
    else:
        peak_idxs = np.arange(spec.size)
    peak_idxs = peak_idxs[np.argsort(spec[peak_idxs])[::-1]]

    peaks: List[Dict[str, Any]] = []
    max_mag = float(spec.max()) or 1.0
    for idx in peak_idxs:
        f_hz = float(freqs[idx])
        if f_hz < 1.0:
            continue
        if any(abs(f_hz - p["freq_hz"]) < 1.5 for p in peaks):
            continue
        peaks.append({"freq_hz": round(f_hz, 2), "rel_amplitude": round(float(spec[idx] / max_mag), 4)})
        if len(peaks) >= k:
            break

    # Check proximity to Awen / megalithic reference frequencies (within +/- 2.5 Hz)
    harmonic_hits: List[Dict[str, Any]] = []
    for p in peaks:
        for label, ref_hz in REFERENCE_FREQUENCIES_HZ.items():
            diff = abs(p["freq_hz"] - ref_hz)
            if diff <= 2.5:
                harmonic_hits.append({"peak_hz": p["freq_hz"], "reference": label, "ref_hz": ref_hz, "delta_hz": round(diff, 3)})

    return {
        "ok": True,
        "file": str(safe_path.relative_to(root)).replace("\\", "/"),
        "sample_rate_hz": sr,
        "channels": nch,
        "duration_s": round(nframes / max(1, sr), 3),
        "rms_amplitude": round(rms, 5),
        "spectral_centroid_hz": round(centroid, 2),
        "dominant_peaks": peaks,
        "harmonic_resonances": harmonic_hits,
    }
