"""
Lumos ASI Operational Harness v1.8 — Non-Linguistic & Binary Symbolic Ingestion
Processes raw telemetry/binary waveforms inside `sandbox_workspace/` (Gate S4)
via retarded Green-function convolution and FFT matching against exact 6-decimal
Riemann prime-frequency combs, outputting overflow-clamped unit quaternions.
"""
from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from .sandbox import resolve_safe_path

# First 4 non-trivial Riemann zeta zeros (imaginary parts, exact 6-decimal Hz proxy)
RIEMANN_PRIME_COMBS_HZ: Tuple[float, ...] = (
    14.134725,
    21.022040,
    25.010858,
    30.424876,
)

MAX_DEFAULT_INGEST_BYTES = 4 * 1024 * 1024  # 4 MiB hard clamp


class SymbolicMatrixNode(BaseModel):
    node_id: str
    source_path: str
    sha256: str
    byte_length: int
    sample_count: int
    quaternion_state: List[float] = Field(min_length=4, max_length=4)
    quaternion_norm: float
    comb_matches_hz: Dict[str, float]
    dominant_comb_hz: float
    green_energy: float
    shannon_entropy_bits: float
    overflow_clamped: bool = False


class AstronomicalTablePayload(BaseModel):
    epoch_label: str = "J2000.0"
    observer_still_point: str = "O = 2.50r + 1.50i"
    lion_constant: float = 0.99627
    riemann_combs_hz: List[float] = Field(default_factory=lambda: list(RIEMANN_PRIME_COMBS_HZ))
    node: SymbolicMatrixNode


def _shannon_entropy_bytes(raw: bytes) -> float:
    if not raw:
        return 0.0
    arr = np.frombuffer(raw, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    probs = counts[counts > 0] / float(len(arr))
    return float(-np.sum(probs * np.log2(probs)))


def _retarded_green_convolve(signal: np.ndarray, damping: float = 0.15) -> np.ndarray:
    """
    Causal (retarded) Green-function kernel G_R(t) = H(t) * exp(-damping*t) * cos(omega*t)
    convolved safely with bounded finite samples.
    """
    n = len(signal)
    if n == 0:
        return np.zeros(1, dtype=np.float64)
    k_len = min(64, max(8, n // 4))
    t = np.linspace(0.0, 2.0 * math.pi, k_len, dtype=np.float64)
    kernel = np.exp(-damping * t) * np.cos(t)
    k_norm = float(np.sum(np.abs(kernel)))
    if k_norm > 1e-12:
        kernel = kernel / k_norm
    conv = np.convolve(signal, kernel, mode="same")
    # Strict NaN/Inf/overflow clamp
    conv = np.nan_to_num(conv, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(conv, -1e6, 1e6)


def _match_riemann_combs(signal: np.ndarray, sample_rate_hz: float = 128.0) -> Tuple[Dict[str, float], float]:
    """
    Compute real FFT power spectrum and evaluate spectral correlation against
    the four canonical 6-decimal Riemann prime-frequency combs.
    """
    n = len(signal)
    if n < 4:
        empty = {f"{hz:.6f}": 0.0 for hz in RIEMANN_PRIME_COMBS_HZ}
        return empty, RIEMANN_PRIME_COMBS_HZ[0]

    windowed = signal * np.hanning(n)
    spec = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(n, d=1.0 / max(sample_rate_hz, 64.0))
    total_power = float(np.sum(spec) + 1e-12)

    matches: Dict[str, float] = {}
    best_hz = RIEMANN_PRIME_COMBS_HZ[0]
    best_score = -1.0

    for target_hz in RIEMANN_PRIME_COMBS_HZ:
        # Gaussian comb filter centered at target_hz
        sigma = max(0.75, sample_rate_hz / max(n, 32))
        weights = np.exp(-0.5 * ((freqs - target_hz) / sigma) ** 2)
        score = float(np.sum(spec * weights) / total_power)
        score = max(0.0, min(1.0, score if math.isfinite(score) else 0.0))
        key = f"{target_hz:.6f}"
        matches[key] = round(score, 6)
        if score > best_score:
            best_score = score
            best_hz = target_hz

    return matches, best_hz


def _project_unit_quaternion(green_signal: np.ndarray, comb_matches: Dict[str, float]) -> Tuple[List[float], float]:
    """
    Map retarded Green-function moments and Riemann comb energies onto an exact
    unit quaternion q = [a, b, c, d] on S^3 (|q| == 1.0 within FP64 tolerance).
    """
    vals = list(comb_matches.values())
    c0 = vals[0] if len(vals) > 0 else 0.25
    c1 = vals[1] if len(vals) > 1 else 0.25
    c2 = vals[2] if len(vals) > 2 else 0.25
    c3 = vals[3] if len(vals) > 3 else 0.25

    mean_v = float(np.mean(green_signal)) if len(green_signal) else 0.0
    std_v = float(np.std(green_signal)) if len(green_signal) else 0.0
    skew_proxy = float(np.mean(np.tanh(green_signal))) if len(green_signal) else 0.0

    raw_q = np.array(
        [
            1.0 + c0 + abs(mean_v),
            c1 + std_v,
            c2 + skew_proxy,
            c3 - mean_v,
        ],
        dtype=np.float64,
    )
    raw_q = np.nan_to_num(raw_q, nan=0.0, posinf=1.0, neginf=-1.0)
    norm = float(np.linalg.norm(raw_q))
    if not math.isfinite(norm) or norm < 1e-12:
        unit_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        unit_q = raw_q / norm

    q_list = [round(float(x), 8) for x in unit_q]
    # Recompute exact norm of rounded components for verification
    exact_norm = float(math.sqrt(sum(x * x for x in q_list)))
    if abs(exact_norm - 1.0) > 1e-6 and exact_norm > 0:
        q_list = [x / exact_norm for x in q_list]
        exact_norm = float(math.sqrt(sum(x * x for x in q_list)))
    return q_list, round(exact_norm, 8)


def ingest_symbolic_bytes(
    raw: bytes,
    source_label: str = "inline_buffer",
    max_bytes: int = MAX_DEFAULT_INGEST_BYTES,
    sample_rate_hz: float = 128.0,
) -> Dict[str, Any]:
    """
    Core overflow-safe symbolic signal processor for raw binary / non-linguistic buffers.
    """
    if not isinstance(raw, (bytes, bytearray)):
        return {"ok": False, "error": "Input payload must be raw bytes."}

    clamped = False
    if len(raw) > max_bytes:
        raw = bytes(raw[:max_bytes])
        clamped = True

    digest = hashlib.sha256(raw).hexdigest()
    entropy = _shannon_entropy_bytes(raw)

    if len(raw) == 0:
        signal = np.zeros(16, dtype=np.float64)
    else:
        # Cap FFT window to 65,536 samples for instant bounded execution
        arr = np.frombuffer(raw[:65536], dtype=np.uint8).astype(np.float64)
        signal = (arr - 127.5) / 127.5

    green = _retarded_green_convolve(signal)
    green_energy = float(np.mean(green * green))
    if not math.isfinite(green_energy):
        green_energy = 0.0
        clamped = True

    comb_matches, dominant_hz = _match_riemann_combs(green, sample_rate_hz=sample_rate_hz)
    q_state, q_norm = _project_unit_quaternion(green, comb_matches)

    node = SymbolicMatrixNode(
        node_id=f"sym_{digest[:12]}",
        source_path=source_label,
        sha256=digest,
        byte_length=len(raw),
        sample_count=int(len(signal)),
        quaternion_state=q_state,
        quaternion_norm=q_norm,
        comb_matches_hz=comb_matches,
        dominant_comb_hz=dominant_hz,
        green_energy=round(green_energy, 8),
        shannon_entropy_bits=round(entropy, 6),
        overflow_clamped=clamped,
    )
    payload = AstronomicalTablePayload(node=node)
    return {
        "ok": True,
        "payload": payload.model_dump(),
        "node": node.model_dump(),
    }


def ingest_symbolic_binary(
    rel_path: str,
    sandbox_root: Path,
    max_bytes: int = MAX_DEFAULT_INGEST_BYTES,
    sample_rate_hz: float = 128.0,
    memory: Any = None,
    vaults: Any = None,
    vault_sync: bool = False,
) -> Dict[str, Any]:
    """
    Gate-S4 sandboxed entry point for `research ingest <file> [--vault-sync]`.
    Strictly validates `rel_path` inside `sandbox_root` before reading.
    """
    if not rel_path or not str(rel_path).strip():
        return {"ok": False, "error": "rel_path is required."}

    try:
        target = resolve_safe_path(str(rel_path).strip(), [Path(sandbox_root)])
    except Exception as e:
        return {"ok": False, "error": f"Gate S4 path violation: {e}", "blocked": True}

    if not target.exists() or not target.is_file():
        return {"ok": False, "error": f"File not found inside sandbox_workspace: {rel_path}"}

    raw = target.read_bytes()
    rel_display = str(target.relative_to(sandbox_root.resolve())).replace("\\", "/")
    result = ingest_symbolic_bytes(
        raw,
        source_label=rel_display,
        max_bytes=max_bytes,
        sample_rate_hz=sample_rate_hz,
    )
    if not result.get("ok"):
        return result

    node = result["node"]
    indexed_memory = False
    synced_vault_note: Optional[str] = None

    summary_text = (
        f"[Symbolic Signal Ingest v1.8] {node['node_id']} | file={rel_display} | "
        f"bytes={node['byte_length']} | H={node['shannon_entropy_bits']:.4f} bits/B | "
        f"q={node['quaternion_state']} (|q|={node['quaternion_norm']:.6f}) | "
        f"dominant_riemann_comb={node['dominant_comb_hz']:.6f} Hz | "
        f"green_energy={node['green_energy']:.6f} | sha256={node['sha256'][:16]}"
    )

    if memory is not None:
        try:
            memory.append_entry(
                "knowledge",
                summary_text,
                {
                    "source": "symbolic_ingest_v1.8",
                    "node_id": node["node_id"],
                    "sha256": node["sha256"],
                    "dominant_comb_hz": node["dominant_comb_hz"],
                    "quaternion_state": node["quaternion_state"],
                },
                flush_now=True,
            )
            indexed_memory = True
        except Exception:
            indexed_memory = False

    if vault_sync and vaults is not None:
        try:
            signals_dir = Path(vaults.knowledge_dir) / "signals"
            signals_dir.mkdir(parents=True, exist_ok=True)
            note_name = f"{node['node_id']}.md"
            note_path = signals_dir / note_name
            md_lines = [
                "---",
                f"id: {node['node_id']}",
                "bank: knowledge",
                "type: symbolic_signal",
                f"source_file: {rel_display}",
                f"sha256: {node['sha256']}",
                f"dominant_comb_hz: {node['dominant_comb_hz']}",
                f"ts: {int(time.time())}",
                "tags: [symbolic-ingest, riemann-comb, green-function, v1.8]",
                "---",
                "",
                f"# Symbolic Signal: {rel_display}",
                "",
                "**Linked Concepts:** [[Riemann Prime Comb]] · [[Green Function]] · [[S3xS7 Octonions]] · [[Awen Grid]]",
                "",
                f"- **Node ID:** `{node['node_id']}`",
                f"- **SHA-256:** `{node['sha256']}`",
                f"- **Byte Length:** {node['byte_length']} (clamped={node['overflow_clamped']})",
                f"- **Shannon Entropy:** {node['shannon_entropy_bits']} bits/byte",
                f"- **Unit Quaternion State ($S^3$):** `{node['quaternion_state']}` (`|q| = {node['quaternion_norm']}`)",
                f"- **Retarded Green Energy:** `{node['green_energy']}`",
                f"- **Dominant Riemann Prime Comb:** `{node['dominant_comb_hz']:.6f} Hz`",
                "",
                "## Riemann Comb Spectrum",
            ]
            for hz_str, score in node["comb_matches_hz"].items():
                md_lines.append(f"- `{hz_str} Hz`: `{score:.6f}`")
            note_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
            synced_vault_note = f"signals/{note_name}"
        except Exception:
            synced_vault_note = None

    result["indexed_memory"] = indexed_memory
    result["synced_vault_note"] = synced_vault_note
    return result
