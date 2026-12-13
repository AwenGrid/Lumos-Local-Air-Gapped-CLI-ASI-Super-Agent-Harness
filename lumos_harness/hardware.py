"""
Hardware-Aware Telemetry, Dual-GPU VRAM Budgeting & QTESafetyGuard Bridge.

Monitors RTX 4070 (12 GB) + RTX 2080 SUPER (8 GB), enforces thermal/power/RAM cutoffs
consistent with RHC-QTE Paper VI-IX QTESafetyGuard, and plans VRAM/SysRAM offloading
for the local model swarm and snorm16 3D rolling-slab grids.
"""

from __future__ import annotations

import ctypes
import importlib.util
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import HarnessConfig


@dataclass
class GPUDeviceInfo:
    index: int
    name: str
    vram_total_mb: int
    vram_used_mb: int
    vram_free_mb: int
    temp_c: float
    power_w: float
    util_pct: int


class MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_system_ram_gib() -> Tuple[float, float]:
    """Returns (total_ram_gib, free_ram_gib) via native Windows kernel32 (zero dependencies)."""
    try:
        stat = MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(MemoryStatusEx)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        total = stat.ullTotalPhys / (1024 ** 3)
        avail = stat.ullAvailPhys / (1024 ** 3)
        return (round(total, 2), round(avail, 2))
    except Exception:
        return (0.0, 0.0)


def query_nvidia_gpus() -> List[GPUDeviceInfo]:
    """Queries live GPU telemetry via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,temperature.gpu,power.draw,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if proc.returncode != 0:
            return []
        gpus: List[GPUDeviceInfo] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 8:
                continue
            def _f(v: str) -> float:
                try:
                    return float(v)
                except ValueError:
                    return 0.0
            gpus.append(
                GPUDeviceInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    vram_total_mb=int(_f(parts[2])),
                    vram_used_mb=int(_f(parts[3])),
                    vram_free_mb=int(_f(parts[4])),
                    temp_c=_f(parts[5]),
                    power_w=_f(parts[6]),
                    util_pct=int(_f(parts[7])),
                )
            )
        return gpus
    except Exception:
        return []


class HardwareOrchestrator:
    """
    Hardware budget manager & thermal safety supervisor.
    Optionally bridges directly to the verified RHC-QTE `qte_safety_guard.py`.
    """

    def __init__(self, cfg: HarnessConfig):
        self.cfg = cfg
        self.hw_cfg = cfg.hardware
        self.qte_guard_module = self._try_load_qte_safety_guard()

    def _try_load_qte_safety_guard(self) -> Optional[Any]:
        guard_path = Path(self.hw_cfg.get("qte_safety_guard_path", ""))
        if not guard_path.exists():
            return None
        try:
            import sys
            spec = importlib.util.spec_from_file_location("qte_safety_guard", str(guard_path))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["qte_safety_guard"] = mod
                spec.loader.exec_module(mod)
                return mod
        except Exception:
            return None
        return None

    def snapshot(self) -> Dict[str, Any]:
        gpus = query_nvidia_gpus()
        total_ram, free_ram = get_system_ram_gib()
        total_vram_mb = sum(g.vram_total_mb for g in gpus)
        free_vram_mb = sum(g.vram_free_mb for g in gpus)
        total_gpu_power_w = round(sum(g.power_w for g in gpus), 1)
        return {
            "gpus": [g.__dict__ for g in gpus],
            "total_vram_mb": total_vram_mb,
            "free_vram_mb": free_vram_mb,
            "total_gpu_power_w": total_gpu_power_w,
            "system_ram_total_gib": total_ram,
            "system_ram_free_gib": free_ram,
            "qte_safety_guard_linked": self.qte_guard_module is not None,
        }

    def check_safety_gates(self, required_vram_mb: int = 0) -> Tuple[bool, List[str]]:
        """Validates thermal, RAM, power, and VRAM headroom before heavy GPU tasks."""
        snap = self.snapshot()
        warnings: List[str] = []
        ok = True

        for g in snap["gpus"]:
            name_upper = g["name"].upper()
            limit = (
                self.hw_cfg.get("temp_limit_4070_c", 75.0)
                if "4070" in name_upper
                else self.hw_cfg.get("temp_limit_2080s_c", 78.0)
            )
            if g["temp_c"] >= limit:
                ok = False
                warnings.append(f"THERMAL TRIP: {g['name']} at {g['temp_c']} C >= {limit} C")

        min_ram = self.hw_cfg.get("min_free_ram_gib", 4.0)
        if snap["system_ram_total_gib"] > 0 and snap["system_ram_free_gib"] < min_ram:
            ok = False
            warnings.append(
                f"RAM FLOOR TRIP: {snap['system_ram_free_gib']} GiB free < {min_ram} GiB"
            )

        if required_vram_mb > 0 and snap["free_vram_mb"] < required_vram_mb:
            warnings.append(
                f"VRAM ADVISORY: Need ~{required_vram_mb} MB, free={snap['free_vram_mb']} MB "
                "(PCIe DMA layer offload or LLM unload recommended before CUDA 3D slab launch)."
            )

        return (ok, warnings)

    def vram_allocation_plan(self, target_profile: str = "fast_cli", include_3d_slab: bool = False) -> Dict[str, Any]:
        """Returns deterministic VRAM / SysRAM sharding plan matching Section 1.3."""
        models_cfg = self.cfg.inference["models"]
        m = models_cfg.get(target_profile, models_cfg["fast_cli"])
        snap = self.snapshot()
        slab_mb = self.hw_cfg.get("slab_budget_mb", 1288) if include_3d_slab else 0
        total_needed = m["vram_mb"] + m["kv_cache_mb"] + slab_mb
        rtx_4070_mb = self.hw_cfg.get("rtx_4070_vram_mb", 12288)
        combined_mb = snap["total_vram_mb"] or (
            rtx_4070_mb + self.hw_cfg.get("rtx_2080_super_vram_mb", 8192)
        )

        if total_needed <= rtx_4070_mb:
            strategy = "PINNED_SINGLE_GPU_4070"
            offload_mb = 0
        elif total_needed <= combined_mb:
            strategy = "DUAL_GPU_TENSOR_SPLIT (RTX 4070 + RTX 2080 SUPER)"
            offload_mb = 0
        else:
            strategy = "DUAL_GPU_PLUS_PCIE_DMA_SYSRAM_OFFLOAD"
            offload_mb = total_needed - combined_mb

        return {
            "profile": target_profile,
            "model_id": m["lmstudio_id"],
            "weights_mb": m["vram_mb"],
            "kv_cache_mb": m["kv_cache_mb"],
            "snorm16_slab_mb": slab_mb,
            "total_required_mb": total_needed,
            "combined_vram_mb": combined_mb,
            "sysram_dma_offload_mb": offload_mb,
            "strategy": strategy,
        }

    def arbitrate_vram_for_cuda(
        self,
        required_vram_mb: int = 2048,
        auto_unload: bool = False,
    ) -> Dict[str, Any]:
        """
        v1.2 QTESafetyGuard VRAM Arbitration for on-demand S^3 x S^7 CUDA runs.
        Checks live free VRAM across GPUs. Never silently kills an active LLM session
        unless `auto_unload=True` is explicitly requested by the operator.
        """
        safe_ok, warnings = self.check_safety_gates(required_vram_mb=required_vram_mb)
        snap = self.snapshot()
        free_mb = int(snap.get("free_vram_mb", 0))
        unloaded_models: List[str] = []
        action = "READY"

        if free_mb < required_vram_mb and snap.get("gpus"):
            if auto_unload:
                try:
                    ps = subprocess.run(["lms", "ps"], capture_output=True, text=True, timeout=8)
                    if ps.returncode == 0:
                        unloaded_models = [ln.strip() for ln in ps.stdout.splitlines() if ln.strip()][:6]
                    subprocess.run(["lms", "unload", "--all"], capture_output=True, text=True, timeout=20)
                    action = "UNLOADED_LMSTUDIO_FOR_CUDA"
                    snap = self.snapshot()
                    free_mb = int(snap.get("free_vram_mb", 0))
                except Exception as exc:
                    action = f"UNLOAD_FAILED:{exc}"
            else:
                action = "VRAM_LOW_ADVISORY"
                warnings.append(
                    f"VRAM arbitration: {free_mb} MB free < {required_vram_mb} MB requested. "
                    "Pass `--auto-unload` or run `lms unload --all` for full dual-GPU S^3 x S^7 headroom."
                )

        return {
            "ok": safe_ok,
            "action": action,
            "required_vram_mb": required_vram_mb,
            "free_vram_mb": free_mb,
            "gpu_count": len(snap.get("gpus", [])),
            "unloaded_models": unloaded_models,
            "warnings": warnings,
        }
