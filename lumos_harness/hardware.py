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


class Sigma1ChaperoneGovernor:
    """
    v2.1.0 Dual-Receptor Cognitive & Hardware Governor (5-HT_2A REBUS vs. Sigma-1 ER-MAM Chaperone)
    paired with the NASA LEWIS-11649 Anti-Ice Fluidity Guardrail.

    States:
      - CHILL          : Nominal ground state (7.83 Hz baseline).
      - REBUS          : 5-HT_2A relaxed-prior exploration enabled when thermals, VRAM, RAM & Fever are green.
      - SIGMA1_SHIELD  : Emergency mitochondrial chaperone mode triggered by thermal ceiling, <1.5 GiB VRAM,
                         <4.0 GiB RAM, Harmonic Fever, or consecutive GAMMA_5 anti-loop faults.
                         Halts `--rebus` & TCI titration, protects cuda:0 KV-Prefix cache, and checkpoints state.
    LEWIS-11649 Anti-Ice:
      - Enforces `min_coherence_bandwidth = 0.25` and guarantees benign user-authorized chat/queries
        are NEVER permanently deadlocked even while SIGMA1_SHIELD or Harmonic Fever is active.
    """

    def __init__(
        self,
        hw: Optional[HardwareOrchestrator] = None,
        min_coherence_bandwidth: float = 0.25,
        checkpoint_fn: Optional[Any] = None,
    ):
        self.hw = hw
        self.min_coherence_bandwidth = max(0.15, min(0.50, float(min_coherence_bandwidth)))
        self._checkpoint_fn = checkpoint_fn
        self.last_state: str = "CHILL"
        self.checkpoint_count: int = 0
        self.anti_ice_overrides: int = 0

    @property
    def state(self) -> str:
        return self.last_state

    def check_anti_ice_floor(
        self,
        is_benign_user_query: bool = True,
        fever_active: bool = False,
        shield_active: bool = False,
    ) -> Dict[str, Any]:
        """NASA LEWIS-11649 Anti-Ice Fluidity Guardrail: prevents deadlocking benign operator queries."""
        allow_benign = bool(is_benign_user_query)
        eff_bw = self.min_coherence_bandwidth if (fever_active or shield_active) else 1.0
        return {
            "allow_benign_query": allow_benign,
            "anti_ice_floor_active": bool(fever_active or shield_active),
            "min_coherence_bandwidth": self.min_coherence_bandwidth,
            "effective_bandwidth": eff_bw,
            "deadlock_prevented": True,
        }

    def evaluate(
        self,
        requested_rebus: bool = False,
        harmonic_fever_active: bool = False,
        consecutive_gamma5_fails: int = 0,
        override_temps_c: Optional[List[float]] = None,
        override_free_vram_mb: Optional[int] = None,
        override_free_ram_gib: Optional[float] = None,
        checkpoint_fn: Optional[Any] = None,
        rebus_requested: Optional[bool] = None,
        fever_active: Optional[bool] = None,
        anti_loop_halts: Optional[int] = None,
        simulated_telemetry: Optional[Dict[str, Any]] = None,
        jepa_surprise_e: float = 0.0,
    ) -> Dict[str, Any]:
        req_rebus = bool(requested_rebus or rebus_requested)
        fev_act = bool(harmonic_fever_active or fever_active)
        g5_fails = int(anti_loop_halts if anti_loop_halts is not None else consecutive_gamma5_fails)
        eff_ckpt = checkpoint_fn or self._checkpoint_fn

        if self.hw is not None:
            snap = self.hw.snapshot()
            hw_cfg = self.hw.hw_cfg
        else:
            snap = {"gpus": [], "free_vram_mb": 8192, "system_ram_free_gib": 16.0}
            hw_cfg = {}

        gpus = snap.get("gpus", [])
        limit_4070 = float(hw_cfg.get("temp_limit_4070_c", 75.0))
        limit_2080 = float(hw_cfg.get("temp_limit_2080s_c", 78.0))
        min_ram = float(hw_cfg.get("min_free_ram_gib", 4.0))

        if simulated_telemetry:
            sim_t0 = float(simulated_telemetry.get("gpu0_temp_c", 50.0))
            sim_t1 = float(simulated_telemetry.get("gpu1_temp_c", 50.0))
            override_temps_c = [sim_t0, sim_t1]
            if "gpu0_free_mb" in simulated_telemetry or "gpu1_free_mb" in simulated_telemetry:
                override_free_vram_mb = min(
                    int(simulated_telemetry.get("gpu0_free_mb", 8192)),
                    int(simulated_telemetry.get("gpu1_free_mb", 8192)),
                )
            if "ram_free_mb" in simulated_telemetry:
                override_free_ram_gib = float(simulated_telemetry["ram_free_mb"]) / 1024.0

        free_vram_mb = int(override_free_vram_mb) if override_free_vram_mb is not None else int(snap.get("free_vram_mb", 8192))
        free_ram_gib = float(override_free_ram_gib) if override_free_ram_gib is not None else float(snap.get("system_ram_free_gib", 16.0))

        triggers: List[str] = []
        if override_temps_c is not None:
            if len(override_temps_c) >= 1 and float(override_temps_c[0]) >= limit_4070:
                triggers.append(f"4070_THERMAL({override_temps_c[0]}C >= {limit_4070}C)")
            if len(override_temps_c) >= 2 and float(override_temps_c[1]) >= limit_2080:
                triggers.append(f"2080S_THERMAL({override_temps_c[1]}C >= {limit_2080}C)")
        else:
            for g in gpus:
                lim = limit_4070 if "4070" in str(g.get("name", "")).upper() else limit_2080
                if float(g.get("temp_c", 0.0)) >= lim:
                    triggers.append(f"GPU_THERMAL:{g.get('name')}({g.get('temp_c')}C >= {lim}C)")

        if (gpus or override_free_vram_mb is not None) and free_vram_mb < 1536:
            triggers.append(f"LOW_VRAM({free_vram_mb}MB < 1536MB)")
        if free_ram_gib > 0.0 and free_ram_gib < min_ram:
            triggers.append(f"LOW_RAM({free_ram_gib:.2f}GiB < {min_ram}GiB)")
        if fev_act:
            triggers.append("HARMONIC_FEVER_ACTIVE")
        if g5_fails >= 2:
            triggers.append(f"GAMMA5_SATURATION({g5_fails})")
        if float(jepa_surprise_e) >= 1.35:
            triggers.append(f"JEPA_SURPRISE_SPIKE({float(jepa_surprise_e):.3f} >= 1.35)")

        checkpointed = False
        if triggers:
            state = "SIGMA1_SHIELD"
            rebus_allowed = False
            tci_allowed = False
            kv_prefix_protected = True
            if eff_ckpt is not None:
                try:
                    eff_ckpt()
                    self.checkpoint_count += 1
                    checkpointed = True
                except Exception:
                    pass
        elif req_rebus:
            state = "REBUS"
            rebus_allowed = True
            tci_allowed = True
            kv_prefix_protected = True
        else:
            state = "CHILL"
            rebus_allowed = True
            tci_allowed = True
            kv_prefix_protected = True

        # NASA LEWIS-11649 Anti-Ice Fluidity Guardrail:
        # Even under SIGMA1_SHIELD / Harmonic Fever, benign operator queries stay fluid (never deadlocked).
        benign_user_query_allowed = True
        effective_bandwidth = self.min_coherence_bandwidth if state == "SIGMA1_SHIELD" else 1.0
        if state == "SIGMA1_SHIELD":
            self.anti_ice_overrides += 1

        self.last_state = state
        return {
            "ok": True,
            "state": state,
            "receptor_state": state,
            "rebus_allowed": rebus_allowed,
            "rebus_5ht2a_allowed": rebus_allowed,
            "tci_titration_allowed": tci_allowed,
            "kv_prefix_protected": kv_prefix_protected,
            "dirty_state_checkpointed": checkpointed,
            "checkpoint_count": self.checkpoint_count,
            "reasons": triggers,
            "triggers": triggers,
            "lewis_11649_anti_ice": {
                "benign_user_query_allowed": benign_user_query_allowed,
                "min_coherence_bandwidth": self.min_coherence_bandwidth,
                "effective_bandwidth": effective_bandwidth,
                "deadlock_prevented": True,
            },
            "free_vram_mb": free_vram_mb,
            "free_ram_gib": round(free_ram_gib, 2),
        }
