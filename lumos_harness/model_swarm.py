"""
Local Model Swarm & Dual-Backend Inference Router (LM Studio Primary + Ollama Fallback).

Routes tasks dynamically across:
  - fast_cli      -> Qwen3.5-9B (Q8_0, pinned RTX 4070 VRAM)
  - reasoning     -> Qwen3.6-35B-A3B (Q4_K_M, Dual-GPU / SysRAM split)
  - code_security -> gpt-oss-20b (Code generation, refactoring & static audits)

Supports LM Studio OpenAI-compatible HTTP API (http://127.0.0.1:1234/v1), `lms` CLI
auto-start / model hot-swapping, Ollama HTTP API fallback, and strict JSON tool-call parsing.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from .config import HarnessConfig


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def validate_sovereign_endpoint(url: str, allow_remote: bool = False) -> str:
    """Enforces sovereign loopback-only inference URLs to prevent SSRF / memory exfiltration."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Blocked non-HTTP(S) inference URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if not allow_remote and host not in LOOPBACK_HOSTS:
        raise PermissionError(
            f"Sovereign Air-Gap Guard blocked non-loopback inference endpoint '{url}'. "
            "Set `allow_remote_endpoints: true` in config/swarm_config.json only if intentional."
        )
    return url.rstrip("/")


class ModelSwarmRouter:
    """Routes prompts to the optimal local model via LM Studio or Ollama."""

    CODE_KEYWORDS = (
        "refactor", "code", "python", "cuda", "kernel", "audit", "binary",
        "elf", "pe header", "disassemble", "exploit", "vulnerability", "patch",
        "script", "compile", "test suite", "pytest", "bash", "powershell",
    )
    REASONING_KEYWORDS = (
        "monograph", "paper", "prove", "derive", "rhc", "qte", "hopfion",
        "octonion", "ephemeris", "regulus", "sphinx", "research", "synthesize",
        "compare", "theorem", "lagrangian", "cosmology", "gnostic", "analyze deeply",
    )

    def __init__(self, cfg: HarnessConfig):
        self.cfg = cfg
        self.inf_cfg = cfg.inference
        self.backend = self.inf_cfg.get("primary_backend", "lmstudio")
        allow_remote = bool(self.inf_cfg.get("allow_remote_endpoints", False))
        self.lmstudio_url = validate_sovereign_endpoint(
            self.inf_cfg.get("lmstudio_base_url", "http://127.0.0.1:1234/v1"),
            allow_remote=allow_remote,
        )
        self.ollama_url = validate_sovereign_endpoint(
            self.inf_cfg.get("ollama_base_url", "http://127.0.0.1:11434"),
            allow_remote=allow_remote,
        )
        self.timeout_s = int(self.inf_cfg.get("request_timeout_s", 180))
        self.models_cfg = self.inf_cfg["models"]
        self.single_model_mode = bool(self.inf_cfg.get("single_model_mode", False))
        self.default_profile = str(self.inf_cfg.get("default_profile", "reasoning"))
        self.active_profile_override: Optional[str] = None

    def classify_profile(self, prompt: str, explicit_profile: Optional[str] = None) -> str:
        """Selects target profile: honors explicit override, single-model mode, or multi-model swarm routing."""
        if explicit_profile and explicit_profile in self.models_cfg:
            return explicit_profile
        if self.active_profile_override and self.active_profile_override in self.models_cfg:
            return self.active_profile_override
        if self.single_model_mode and self.default_profile in self.models_cfg:
            return self.default_profile

        low = prompt.lower()
        if any(k in low for k in self.CODE_KEYWORDS):
            return "code_security"
        if len(prompt) > 360 or any(k in low for k in self.REASONING_KEYWORDS):
            return "reasoning"
        return "fast_cli"

    # --- LM Studio CLI & Server Discovery ---

    def _lmstudio_origin(self) -> str:
        """Returns the LM Studio scheme://host:port origin without trailing /v1."""
        return re.sub(r"/v1/?$", "", self.lmstudio_url.rstrip("/"))

    def _http_json(self, url: str, payload: Optional[Dict[str, Any]] = None, timeout: Optional[int] = None) -> Dict[str, Any]:
        req_timeout = timeout or self.timeout_s
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        else:
            req = urllib.request.Request(url, method="GET")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=req_timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def list_lmstudio_available_models(self) -> List[str]:
        """Returns all downloaded/available model IDs advertised by OpenAI-compatible /v1/models."""
        try:
            res = self._http_json(f"{self.lmstudio_url}/models", timeout=3)
            return [m["id"] for m in res.get("data", []) if "id" in m]
        except Exception:
            return []

    def list_lmstudio_loaded_models(self) -> List[str]:
        """
        Returns ONLY chat/VLM models currently loaded in VRAM.

        Modern LM Studio `/v1/models` lists every downloaded model on disk (for JIT auto-loading).
        Querying `/api/v0/models` lets us inspect `state == "loaded"` so we never accidentally
        trigger LM Studio to JIT-load a second model (e.g. gpt-oss-20b) on top of the model the
        operator actually loaded (e.g. prism-ml/bonsai-27b). Falls back to `/v1/models` only for
        non-LM-Studio OpenAI-compatible servers that lack `/api/v0/models`.
        """
        try:
            res = self._http_json(f"{self._lmstudio_origin()}/api/v0/models", timeout=3)
            data = res.get("data")
            if isinstance(data, list):
                loaded_chat = [
                    m["id"]
                    for m in data
                    if isinstance(m, dict)
                    and "id" in m
                    and str(m.get("state", "")).lower() == "loaded"
                    and str(m.get("type", "")).lower() != "embeddings"
                    and "embed" not in str(m["id"]).lower()
                    and "bge-" not in str(m["id"]).lower()
                ]
                return loaded_chat
        except Exception:
            pass
        return self.list_lmstudio_available_models()

    def list_ollama_models(self) -> List[str]:
        try:
            res = self._http_json(f"{self.ollama_url}/api/tags", timeout=3)
            return [m["name"] for m in res.get("models", []) if "name" in m]
        except Exception:
            return []

    def ensure_lmstudio_server(self) -> Tuple[bool, str]:
        """Checks if LM Studio server is reachable; starts it via `lms server start` if configured."""
        if self.list_lmstudio_loaded_models() or self._lmstudio_ping():
            return (True, f"LM Studio server online at {self.lmstudio_url}")
        if not self.inf_cfg.get("auto_start_lms_server", True):
            return (False, "LM Studio server offline (auto-start disabled).")
        lms_bin = shutil.which("lms")
        if not lms_bin:
            return (False, "LM Studio server offline and `lms` CLI not found on PATH.")
        try:
            proc = subprocess.run(
                [lms_bin, "server", "start"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            if proc.returncode == 0:
                return (True, f"Started LM Studio server via `lms server start` ({self.lmstudio_url})")
            return (False, f"`lms server start` failed: {proc.stderr.strip() or proc.stdout.strip()}")
        except Exception as e:
            return (False, f"Failed to start LM Studio server: {e}")

    def _lmstudio_ping(self) -> bool:
        try:
            self._http_json(f"{self.lmstudio_url}/models", timeout=2)
            return True
        except Exception:
            return False

    def resolve_loaded_model_id(self, profile: str) -> Optional[str]:
        """
        Matches configured swarm profile to a currently LOADED LM Studio model in VRAM.
        Never sends an unloaded downloaded model ID when another chat/VLM model is already loaded,
        preventing LM Studio JIT auto-load from stacking a second model into VRAM.
        """
        loaded = self.list_lmstudio_loaded_models()
        target_cfg = self.models_cfg[profile]
        want = target_cfg["lmstudio_id"].lower()
        hint = target_cfg.get("gguf_hint", "").lower().replace(".gguf", "")

        if loaded:
            # 1. Prefer matching profile ONLY among models currently loaded in VRAM
            for mid in loaded:
                low = mid.lower()
                if want in low or (hint and hint in low):
                    return mid
            # 2. Otherwise honor whatever chat/VLM model the operator loaded into VRAM
            chat_models = [m for m in loaded if "embed" not in m.lower() and "bge-" not in m.lower()]
            return chat_models[0] if chat_models else loaded[0]

        # 3. Nothing loaded in VRAM yet -> allow JIT fallback from downloaded /v1/models
        available = self.list_lmstudio_available_models()
        if not available:
            return None
        for mid in available:
            low = mid.lower()
            if want in low or (hint and hint in low):
                return mid
        chat_avail = [m for m in available if "embed" not in m.lower() and "bge-" not in m.lower()]
        return chat_avail[0] if chat_avail else available[0]

    def lms_load_profile(self, profile: str, unload_others: bool = True) -> Tuple[bool, str]:
        """Uses `lms` CLI for VRAM-aware model hot-swapping in LM Studio."""
        lms_bin = shutil.which("lms")
        if not lms_bin:
            return (False, "`lms` CLI not found.")
        ok, msg = self.ensure_lmstudio_server()
        if not ok:
            return (False, msg)

        if unload_others:
            subprocess.run(
                [lms_bin, "unload", "--all"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
            )

        target_cfg = self.models_cfg[profile]
        model_hint = target_cfg["lmstudio_id"]
        num_ctx = str(target_cfg.get("num_ctx", 16384))
        try:
            proc = subprocess.run(
                [lms_bin, "load", model_hint, "--context-length", num_ctx, "-y"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
            )
            if proc.returncode == 0:
                return (True, f"Loaded '{model_hint}' (ctx={num_ctx}) in LM Studio.")
            return (False, f"lms load '{model_hint}' returned {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}")
        except Exception as e:
            return (False, f"lms load failed: {e}")

    def unload_all_vram(self) -> str:
        """Releases LLM VRAM via `lms unload --all` before heavy CUDA 3D lattice kernels."""
        lms_bin = shutil.which("lms")
        if not lms_bin:
            return "lms CLI unavailable; nothing unloaded."
        try:
            proc = subprocess.run(
                [lms_bin, "unload", "--all"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
            )
            return proc.stdout.strip() or "Unloaded all LM Studio models from VRAM."
        except Exception as e:
            return f"Unload warning: {e}"

    # --- Chat Completion ---

    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        profile: Optional[str] = None,
        max_tokens: Optional[int] = None,
        stream: Optional[bool] = None,
        on_token: Optional[Any] = None,
        on_thinking: Optional[Any] = None,
        json_mode: bool = False,
    ) -> Dict[str, Any]:
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        selected_profile = self.classify_profile(last_user, explicit_profile=profile)
        m_cfg = self.models_cfg[selected_profile]
        eff_max_tokens = int(max_tokens or self.inf_cfg.get("default_max_tokens", 8192))
        eff_stream = self.inf_cfg.get("stream_responses", True) if stream is None else stream

        if self.backend == "lmstudio":
            return self._chat_lmstudio(
                selected_profile,
                m_cfg,
                system_prompt,
                messages,
                eff_max_tokens,
                stream=bool(eff_stream),
                on_token=on_token,
                on_thinking=on_thinking,
                json_mode=json_mode,
            )
        return self._chat_ollama(selected_profile, m_cfg, system_prompt, messages)

    def _chat_lmstudio(
        self,
        profile: str,
        m_cfg: Dict[str, Any],
        system_prompt: str,
        messages: List[Dict[str, str]],
        max_tokens: int,
        stream: bool = False,
        on_token: Optional[Any] = None,
        on_thinking: Optional[Any] = None,
        json_mode: bool = False,
    ) -> Dict[str, Any]:
        model_id = self.resolve_loaded_model_id(profile)
        if not model_id:
            # Try starting server or loading if offline
            ok, start_msg = self.ensure_lmstudio_server()
            model_id = self.resolve_loaded_model_id(profile) if ok else None
            if not model_id:
                return {
                    "ok": False,
                    "backend": "lmstudio",
                    "profile": profile,
                    "model": m_cfg["lmstudio_id"],
                    "content": (
                        f"[Swarm Offline] No model loaded in LM Studio ({start_msg}). "
                        f"Load `{m_cfg['gguf_hint']}` in LM Studio or run `model load {profile}` in the REPL."
                    ),
                }

        full_messages = [{"role": "system", "content": system_prompt}] + messages
        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": full_messages,
            "temperature": m_cfg.get("temperature", 0.2),
            "top_p": m_cfg.get("top_p", 0.9),
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            if not stream:
                res = self._http_json(f"{self.lmstudio_url}/chat/completions", payload=payload)
                choice = res["choices"][0]
                content = choice["message"].get("content", "")
                finish_reason = choice.get("finish_reason")
                usage = res.get("usage", {})
                return {
                    "ok": True,
                    "backend": "lmstudio",
                    "profile": profile,
                    "model": model_id,
                    "content": content,
                    "finish_reason": finish_reason,
                    "usage": usage,
                    "tool_call": extract_tool_call(content),
                }

            # Streaming SSE mode (supports both `content` and `reasoning_content` for Qwen3.6-35B-A3B)
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.lmstudio_url}/chat/completions",
                data=data,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
                method="POST",
            )
            content_parts: List[str] = []
            thinking_count = 0
            finish_reason = None
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=self.timeout_s) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    chunk_str = line[5:].strip()
                    if chunk_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(chunk_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = c0["finish_reason"]
                    delta = c0.get("delta") or {}
                    r_tok = delta.get("reasoning_content") or delta.get("reasoning")
                    if r_tok:
                        thinking_count += 1
                        if on_thinking:
                            on_thinking(r_tok, thinking_count)
                    tok = delta.get("content")
                    if tok:
                        content_parts.append(tok)
                        if on_token:
                            on_token(tok)

            content = "".join(content_parts)
            return {
                "ok": True,
                "backend": "lmstudio",
                "profile": profile,
                "model": model_id,
                "content": content,
                "finish_reason": finish_reason,
                "thinking_tokens": thinking_count,
                "tool_call": extract_tool_call(content),
            }
        except urllib.error.URLError as e:
            return {
                "ok": False,
                "backend": "lmstudio",
                "profile": profile,
                "model": model_id,
                "content": f"[LM Studio Connection Error] {e}",
            }
        except Exception as e:
            return {
                "ok": False,
                "backend": "lmstudio",
                "profile": profile,
                "model": model_id,
                "content": f"[LM Studio Inference Error] {e}",
            }

    def _chat_ollama(
        self,
        profile: str,
        m_cfg: Dict[str, Any],
        system_prompt: str,
        messages: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        model_id = m_cfg["ollama_id"]
        full_messages = [{"role": "system", "content": system_prompt}] + messages
        payload = {
            "model": model_id,
            "messages": full_messages,
            "stream": False,
            "options": {
                "temperature": m_cfg.get("temperature", 0.2),
                "top_p": m_cfg.get("top_p", 0.9),
                "num_ctx": m_cfg.get("num_ctx", 16384),
            },
        }
        try:
            res = self._http_json(f"{self.ollama_url}/api/chat", payload=payload)
            content = res.get("message", {}).get("content", "")
            return {
                "ok": True,
                "backend": "ollama",
                "profile": profile,
                "model": model_id,
                "content": content,
                "tool_call": extract_tool_call(content),
            }
        except Exception as e:
            return {
                "ok": False,
                "backend": "ollama",
                "profile": profile,
                "model": model_id,
                "content": f"[Ollama Inference Error] {e}",
            }

    def status(self) -> Dict[str, Any]:
        lms_loaded = self.list_lmstudio_loaded_models()
        ollama_models = self.list_ollama_models()
        return {
            "primary_backend": self.backend,
            "lmstudio_url": self.lmstudio_url,
            "lmstudio_online": self._lmstudio_ping(),
            "lmstudio_loaded_models": lms_loaded,
            "ollama_models": ollama_models,
            "configured_profiles": {
                k: {"lmstudio_id": v["lmstudio_id"], "role": v["role"], "vram_mb": v["vram_mb"]}
                for k, v in self.models_cfg.items()
            },
            "profile_override": self.active_profile_override,
        }


def _extract_balanced_json_objects(text: str) -> List[str]:
    """Extracts top-level balanced `{...}` JSON substrings from raw/Harmony-tagged LLM output."""
    objs: List[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for idx, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                objs.append(text[start : idx + 1])
                start = -1
    return objs


def strip_harmony_channel_tags(text: str) -> str:
    """Removes OpenAI Harmony / gpt-oss channel framing tags (`<|channel|>...<|message|>`) cleanly."""
    if not text:
        return ""
    cleaned = re.sub(r"<\|channel\|>[^<]*?(?:<\|constrain\|>[^<]*?)?<\|message\|>", "", text)
    cleaned = re.sub(r"<\|(?:start|end|return|call)\|>[^<]*", "", cleaned)
    return cleaned.strip()


def extract_all_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Extracts ALL valid structured JSON tool calls in order from fenced, raw, or Harmony-tagged output."""
    if not text:
        return []
    stripped = strip_harmony_channel_tags(text)
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
    balanced = _extract_balanced_json_objects(stripped)
    # Preserve appearance order from balanced objects first when present, plus fenced blocks
    candidates = balanced if balanced else (blocks + [stripped])
    found: List[Dict[str, Any]] = []
    seen_raw: set[str] = set()
    for cand in candidates:
        c = cand.strip()
        if not c.startswith("{") or c in seen_raw:
            continue
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                if "tool_name" in obj and "action" in obj:
                    seen_raw.add(c)
                    found.append(obj)
                    continue
                # v1.4 dotted shorthand normalization: {"name": "file.write", "parameters": {...}}
                raw_name = obj.get("name")
                if isinstance(raw_name, str) and "." in raw_name:
                    tname, act = raw_name.split(".", 1)
                    seen_raw.add(c)
                    found.append({
                        "tool_name": tname.strip(),
                        "action": act.strip(),
                        "parameters": obj.get("parameters") or obj.get("arguments") or {},
                    })
        except Exception:
            continue
    return found


def extract_tool_call(text: str) -> Optional[Dict[str, Any]]:
    """Extracts the first structured JSON tool invocation payload if present in model output."""
    calls = extract_all_tool_calls(text)
    return calls[0] if calls else None
