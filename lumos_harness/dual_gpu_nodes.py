"""
dual_gpu_nodes.py — v1.8 Dual-GPU Asymmetric Arbitrator, UUID-Pinned Secondary Ollama Node & Node Mailbox.

Implements physical dual-silicon separation across heterogeneous NVIDIA GPUs:
  - Primary Slot A (RTX 4070 12 GB — LM Studio http://127.0.0.1:1234/v1)
  - Secondary Slot B (RTX 2080 SUPER 8 GB — Ollama http://127.0.0.1:11434 pinned strictly via
    immutable GPU UUID in `CUDA_VISIBLE_DEVICES` + `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0`)

Also provides:
  - `AsymmetricGPUArbitrator`: 3-level `QTESafetyGuard` fallback ladder
      * Level 0: Dual-GPU Active (cuda:0 + cuda:1 nominal)
      * Level 1: CPU / Context-Throttle Fallback (cuda:0 >= 78C or >= 11,468 MB VRAM)
      * Level 2: Single-GPU Sync Fallback (cuda:1 >= 80C or >= 7,372 MB VRAM; pauses aux/node2 until < 72C)
  - `NodeMailbox`: Persistent file-backed async notes between Awen Grid nodes & operator
    (`memory_data/mailbox.jsonl`) — zero runaway AI-to-AI ping-pong!
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from pydantic import BaseModel, Field  # type: ignore
except ImportError:
    BaseModel = object  # type: ignore
    Field = lambda *a, **k: None  # type: ignore

from .hardware import HardwareOrchestrator
from .model_swarm import validate_sovereign_endpoint


if BaseModel is not object:
    class AsymmetricGPUSpecification(BaseModel):
        cuda_0_device: str = "NVIDIA RTX 4070 (12GB)"
        cuda_1_device: str = "NVIDIA RTX 2080 SUPER (8GB)"
        vram_budget_cuda_0_mb: int = 11_468
        vram_budget_cuda_1_mb: int = 7_372
        temp_limit_cuda_0_c: float = 78.0
        temp_limit_cuda_1_c: float = 80.0
        recovery_hysteresis_c: float = 72.0
        coherence_invariant: float = 0.99627

    class QTESafetyState(BaseModel):
        timestamp: float = Field(default_factory=time.time)
        gpu_temp_c: List[float] = Field(..., min_length=2, max_length=2)
        vram_used_mb: List[int] = Field(..., min_length=2, max_length=2)
        thermal_throttle_active: bool = False
        fallback_level: int = Field(0, description="0=Dual GPU Active, 1=CPU Throttle Fallback, 2=Sync Single GPU")
        reasons: List[str] = Field(default_factory=list)
else:
    AsymmetricGPUSpecification = dict  # type: ignore
    QTESafetyState = dict  # type: ignore


def detect_nvidia_gpu_uuids() -> List[Dict[str, Any]]:
    """Queries `nvidia-smi -L` for exact immutable GPU UUIDs (immune to CUDA vs PCI index swaps)."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        proc = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=5)
        if proc.returncode != 0:
            return []
        gpus: List[Dict[str, Any]] = []
        pat = re.compile(r"^GPU\s+(\d+):\s+(.+?)\s+\(UUID:\s+(GPU-[a-fA-F0-9\-]+)\)")
        for line in proc.stdout.splitlines():
            m = pat.match(line.strip())
            if m:
                gpus.append({"index": int(m.group(1)), "name": m.group(2).strip(), "uuid": m.group(3).strip()})
        return gpus
    except Exception:
        return []


def select_secondary_gpu_uuid(preferred_substr: str = "2080") -> Optional[Dict[str, Any]]:
    """Selects the secondary GPU (default: RTX 2080 SUPER) for isolated Ollama / auxiliary compute."""
    gpus = detect_nvidia_gpu_uuids()
    if not gpus:
        return None
    for g in gpus:
        if preferred_substr.lower() in g["name"].lower():
            return g
    return gpus[1] if len(gpus) > 1 else gpus[0]


class AsymmetricGPUArbitrator:
    """
    Monitors RTX 4070 (primary) & RTX 2080 SUPER (secondary) thermals + VRAM against hard ceilings
    and computes the deterministic 3-level QTESafetyGuard fallback state with <72C recovery hysteresis.
    """

    def __init__(self, hw: HardwareOrchestrator):
        self.hw = hw
        self.spec = AsymmetricGPUSpecification()
        self._last_fallback_level: int = 0

    def _split_primary_secondary(self, gpus: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        empty = {"name": "N/A", "temp_c": 0.0, "vram_used_mb": 0, "vram_total_mb": 0, "vram_free_mb": 0}
        if not gpus:
            return (empty, empty)
        primary = next((g for g in gpus if "4070" in str(g.get("name", ""))), gpus[0])
        secondary = next((g for g in gpus if g is not primary), empty)
        return (primary, secondary)

    def evaluate(
        self,
        override_temps_c: Optional[Tuple[float, float]] = None,
        override_vram_mb: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        """Evaluates live (or simulated for Gate S14) GPU telemetry and returns 3-level fallback state."""
        snap = self.hw.snapshot()
        prim, sec = self._split_primary_secondary(snap.get("gpus", []))

        t0 = float(override_temps_c[0]) if override_temps_c else float(prim.get("temp_c", 0.0))
        t1 = float(override_temps_c[1]) if override_temps_c else float(sec.get("temp_c", 0.0))
        v0 = int(override_vram_mb[0]) if override_vram_mb else int(prim.get("vram_used_mb", 0))
        v1 = int(override_vram_mb[1]) if override_vram_mb else int(sec.get("vram_used_mb", 0))

        reasons: List[str] = []
        level = 0
        # Level 2: Secondary GPU (cuda:1 / 2080 SUPER) thermal or VRAM ceiling breached
        if t1 >= self.spec.temp_limit_cuda_1_c:
            level = 2
            reasons.append(f"Secondary GPU temp {t1:.1f}C >= {self.spec.temp_limit_cuda_1_c}C (Level 2: pause aux/node2)")
        if v1 >= self.spec.vram_budget_cuda_1_mb:
            level = 2
            reasons.append(f"Secondary GPU VRAM {v1}MB >= {self.spec.vram_budget_cuda_1_mb}MB (Level 2: Sync Single GPU)")

        # Level 1: Primary GPU (cuda:0 / 4070) ceiling breached (if not already escalated to Level 2)
        if t0 >= self.spec.temp_limit_cuda_0_c:
            level = max(level, 1)
            reasons.append(f"Primary GPU temp {t0:.1f}C >= {self.spec.temp_limit_cuda_0_c}C (Level 1: CPU/Context Throttle)")
        if v0 >= self.spec.vram_budget_cuda_0_mb:
            level = max(level, 1)
            reasons.append(f"Primary GPU VRAM {v0}MB >= {self.spec.vram_budget_cuda_0_mb}MB (Level 1: Context Compression)")

        # Hysteresis hold: remain throttled until cooled below 72.0 C
        if level == 0 and self._last_fallback_level > 0:
            if (self._last_fallback_level == 2 and t1 >= self.spec.recovery_hysteresis_c) or (
                self._last_fallback_level == 1 and t0 >= self.spec.recovery_hysteresis_c
            ):
                level = self._last_fallback_level
                reasons.append(f"Hysteresis hold active until GPU cools below {self.spec.recovery_hysteresis_c}C")

        self._last_fallback_level = level
        state = QTESafetyState(
            gpu_temp_c=[round(t0, 2), round(t1, 2)],
            vram_used_mb=[v0, v1],
            thermal_throttle_active=level > 0,
            fallback_level=level,
            reasons=reasons,
        )
        level_labels = {0: "LEVEL_0_DUAL_GPU_ACTIVE", 1: "LEVEL_1_CPU_THROTTLE_FALLBACK", 2: "LEVEL_2_SYNC_SINGLE_GPU"}
        return {
            "ok": True,
            "primary_gpu": prim.get("name", self.spec.cuda_0_device),
            "secondary_gpu": sec.get("name", self.spec.cuda_1_device),
            "gpu_uuids": detect_nvidia_gpu_uuids(),
            "mode": level_labels[level],
            "state": state.model_dump() if hasattr(state, "model_dump") else dict(state),
            "free_ram_gib": snap.get("system_ram_free_gib", 0.0),
            "qte_safety_guard_linked": snap.get("qte_safety_guard_linked", False),
        }


class SecondaryOllamaNode:
    """
    Manages a secondary live LLM node pinned exclusively to the RTX 2080 SUPER via GPU UUID
    over loopback Ollama (`http://127.0.0.1:11434`), with one-command VRAM unload for ComfyUI/CUDA.
    """

    def __init__(
        self,
        ollama_url: str = "http://127.0.0.1:11435",
        default_model: str = "gemma4:e4b",
        default_ctx: int = 35_000,
        kv_cache_type: str = "q4_0",
        preferred_gpu_substr: str = "2080",
    ):
        self.ollama_url = validate_sovereign_endpoint(ollama_url, allow_remote=False)
        self.default_model = default_model
        self.active_model: Optional[str] = None
        self.num_ctx = int(default_ctx)
        self.kv_cache_type = kv_cache_type
        self.preferred_gpu_substr = preferred_gpu_substr
        self.bound_lens: str = "tesla"
        self._proc: Optional[subprocess.Popen] = None

    @staticmethod
    def _opener() -> urllib.request.OpenerDirector:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _http(self, path: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 5) -> Dict[str, Any]:
        url = f"{self.ollama_url}{path}"
        if payload is not None:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        else:
            req = urllib.request.Request(url, method="GET")
        with self._opener().open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def is_online(self) -> bool:
        try:
            self._http("/api/tags", timeout=2)
            return True
        except Exception:
            return False

    def list_models(self) -> List[str]:
        try:
            res = self._http("/api/tags", timeout=3)
            return [m["name"] for m in res.get("models", []) if "name" in m]
        except Exception:
            return []

    def running_models(self) -> List[Dict[str, Any]]:
        try:
            res = self._http("/api/ps", timeout=3)
            return list(res.get("models", []))
        except Exception:
            return []

    def start(
        self,
        model: Optional[str] = None,
        num_ctx: Optional[int] = None,
        kv_cache_type: Optional[str] = None,
        lens: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Starts UUID-pinned headless `ollama serve` on RTX 2080 SUPER and warms up `<model>`."""
        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            return {"ok": False, "error": "`ollama` CLI not found on PATH."}
        target_model = (model or self.active_model or self.default_model).strip()
        if num_ctx:
            self.num_ctx = max(4_096, min(65_536, int(num_ctx)))
        if kv_cache_type in ("q8_0", "q4_0", "f16"):
            self.kv_cache_type = kv_cache_type
        elif self.num_ctx >= 32_000:
            # Keep 35k-65k KV cache cleanly inside 8 GB secondary GPU VRAM
            self.kv_cache_type = "q4_0"
        if lens:
            self.bound_lens = lens.strip().lower()

        gpu_info = select_secondary_gpu_uuid(self.preferred_gpu_substr)
        started_daemon = False
        if not self.is_online():
            from urllib.parse import urlparse
            parsed_u = urlparse(self.ollama_url)
            host_port = f"{parsed_u.hostname or '127.0.0.1'}:{parsed_u.port or 11435}"
            env = os.environ.copy()
            if gpu_info:
                env["CUDA_VISIBLE_DEVICES"] = gpu_info["uuid"]
            # Ollama 0.32+ enables Vulkan by default on Windows, and Vulkan ignores CUDA_VISIBLE_DEVICES
            # (causing Ollama to grab Vulkan0 = RTX 4070!). Disabling Vulkan forces pure CUDA UUID pinning.
            env["OLLAMA_VULKAN"] = "0"
            env["OLLAMA_HOST"] = host_port
            env["OLLAMA_FLASH_ATTENTION"] = "1"
            env["OLLAMA_KV_CACHE_TYPE"] = self.kv_cache_type
            env["OLLAMA_MAX_LOADED_MODELS"] = "1"
            try:
                self._proc = subprocess.Popen(
                    [ollama_bin, "serve"],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                started_daemon = True
            except Exception as exc:
                return {"ok": False, "error": f"Failed to launch `ollama serve`: {exc}"}
            # Wait up to 8s for loopback server readiness
            for _ in range(16):
                if self.is_online():
                    break
                time.sleep(0.5)
            if not self.is_online():
                return {"ok": False, "error": f"Headless `ollama serve` did not become ready on {host_port}."}

        installed = self.list_models()
        if installed and not any(target_model in m for m in installed):
            return {
                "ok": False,
                "ollama_online": True,
                "pinned_gpu": gpu_info,
                "error": f"Model '{target_model}' not pulled in Ollama yet.",
                "installed_models": installed,
                "hint": f"Run `ollama pull {target_model}` in PowerShell once, then `node2 start {target_model}`.",
            }

        # Warm-load model into secondary GPU VRAM with configured num_ctx
        try:
            self._http(
                "/api/chat",
                payload={
                    "model": target_model,
                    "messages": [],
                    "keep_alive": "30m",
                    "options": {"num_ctx": self.num_ctx},
                },
                timeout=90,
            )
            self.active_model = target_model
        except Exception as exc:
            return {
                "ok": False,
                "ollama_online": True,
                "pinned_gpu": gpu_info,
                "error": f"Could not load '{target_model}' into Ollama: {exc}",
                "hint": f"If not downloaded yet, run `ollama pull {target_model}` in PowerShell.",
            }

        return {
            "ok": True,
            "started_daemon": started_daemon,
            "pinned_gpu": gpu_info,
            "model": self.active_model,
            "num_ctx": self.num_ctx,
            "kv_cache_type": self.kv_cache_type,
            "bound_lens": self.bound_lens,
            "running": self.running_models(),
        }

    def unload(self, stop_daemon: bool = False) -> Dict[str, Any]:
        """Flushes 100% of secondary GPU VRAM (keep_alive=0) so ComfyUI / CUDA has clean headroom."""
        unloaded: List[str] = []
        if self.is_online():
            targets = [m.get("name") for m in self.running_models() if m.get("name")]
            if self.active_model and self.active_model not in targets:
                targets.append(self.active_model)
            for mname in targets:
                try:
                    self._http("/api/chat", payload={"model": mname, "messages": [], "keep_alive": 0}, timeout=15)
                    unloaded.append(mname)
                except Exception:
                    pass
        self.active_model = None
        stopped = False
        if stop_daemon and self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
                stopped = True
            except Exception:
                pass
            self._proc = None
        return {"ok": True, "unloaded_models": unloaded, "daemon_stopped": stopped}

    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.25,
        timeout: int = 180,
        stream: bool = False,
        on_token: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Sends a chat turn to the secondary GPU Ollama node (supports live NDJSON token streaming)."""
        if not self.is_online():
            return {"ok": False, "error": "Secondary Ollama node offline."}
        running = self.running_models()
        model_id = self.active_model or (running[0]["name"] if running else None)
        if not model_id:
            avail = self.list_models()
            model_id = avail[0] if avail else None
        if not model_id:
            return {"ok": False, "error": "No model loaded on secondary Ollama node."}

        full_msgs = [{"role": "system", "content": system_prompt}] + messages
        payload = {
            "model": model_id,
            "messages": full_msgs,
            "stream": bool(stream),
            "keep_alive": "30m",
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
            },
        }
        try:
            if not stream:
                res = self._http("/api/chat", payload=payload, timeout=timeout)
                content = str(res.get("message", {}).get("content", "")).strip()
                return {"ok": True, "backend": "ollama_node2", "model": model_id, "content": content}

            req = urllib.request.Request(
                f"{self.ollama_url}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            parts: List[str] = []
            with self._opener().open(req, timeout=timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    tok = str(chunk.get("message", {}).get("content", ""))
                    if tok:
                        parts.append(tok)
                        if on_token is not None:
                            on_token(tok)
                    if chunk.get("done"):
                        break
            return {"ok": True, "backend": "ollama_node2", "model": model_id, "content": "".join(parts).strip()}
        except Exception as exc:
            return {"ok": False, "backend": "ollama_node2", "model": model_id, "error": str(exc)}

    def status(self) -> Dict[str, Any]:
        online = self.is_online()
        return {
            "ok": True,
            "online": online,
            "url": self.ollama_url,
            "pinned_gpu": select_secondary_gpu_uuid(self.preferred_gpu_substr),
            "active_model": self.active_model,
            "running_in_vram": self.running_models() if online else [],
            "installed_models": self.list_models() if online else [],
            "num_ctx": self.num_ctx,
            "kv_cache_type": self.kv_cache_type,
            "bound_lens": self.bound_lens,
        }


class NodeMailbox:
    """Persistent file-backed async message queue between Awen Grid nodes and Erydir."""

    def __init__(self, mailbox_path: str | Path):
        self.path = Path(mailbox_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        items: List[Dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except Exception:
                continue
        return items

    def _save(self, items: List[Dict[str, Any]]) -> None:
        raw = "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + ("\n" if items else "")
        self.path.write_text(raw, encoding="utf-8")

    def send(self, sender: str, recipient: str, body: str) -> Dict[str, Any]:
        items = self._load()
        entry = {
            "id": f"m_{len(items) + 1:04d}_{int(time.time()) % 100000}",
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "from": sender.strip().lower(),
            "to": recipient.strip().lower(),
            "body": body.strip()[:2000],
            "read": False,
        }
        items.append(entry)
        self._save(items)
        return {"ok": True, "message": entry}

    def inbox(self, recipient: str, unread_only: bool = True) -> List[Dict[str, Any]]:
        r = recipient.strip().lower()
        return [
            x for x in self._load()
            if x.get("to") in (r, "all") and (not unread_only or not x.get("read", False))
        ]

    def mark_read(self, recipient: str) -> int:
        r = recipient.strip().lower()
        items = self._load()
        marked = 0
        for x in items:
            if x.get("to") in (r, "all") and not x.get("read", False):
                x["read"] = True
                marked += 1
        if marked:
            self._save(items)
        return marked

    def clear(self, recipient: Optional[str] = None) -> int:
        items = self._load()
        if not recipient:
            n = len(items)
            self._save([])
            return n
        r = recipient.strip().lower()
        kept = [x for x in items if x.get("to") != r]
        removed = len(items) - len(kept)
        self._save(kept)
        return removed
