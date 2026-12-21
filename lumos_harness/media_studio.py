"""
media_studio.py — v1.7 Sovereign Local AI Media Studio Director (ComfyUI + FFmpeg + VRAM Handoff).

Orchestrates multi-stage local image, image-to-video (Wan 2.2 TI2V-5B / LTX), TTS (Kokoro),
and music (ACE-Step 1.5) production strictly on local loopback hardware without bloating the
Python harness:
  1. `plan`: LLM breaks an idea into a structured `storyboard.json` + `SHOT_SHEET.md` inside
     `sandbox_workspace/studio/<project>/`.
  2. `render`: Automatically unloads LM Studio (`lms unload --all`) to free 100% of RTX 4070
     12 GiB VRAM, checks `QTESafetyGuard` thermals/RAM between shots, drives local ComfyUI
     (`http://127.0.0.1:8000` Desktop or `http://127.0.0.1:8188` Portable, Gate S5 loopback-locked),
     and flushes VRAM via ComfyUI `POST /free` between Image -> Video -> Audio passes.
  3. `chain`: Extracts the exact final frame of a 5-8s I2V clip via `ffmpeg` so you can chain
     seamless 15-20s scenes within 12 GiB VRAM.
  4. `assemble`: Builds an `ffmpeg` rough cut (`rough_cut.mp4` or still-frame animatic preview)
     while keeping every raw `scene_XX.png`, `clip_XX.mp4`, and `.wav` intact for external editing.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .model_swarm import validate_sovereign_endpoint
from .sandbox import resolve_safe_path

DEFAULT_COMFY_CANDIDATES = (
    "http://127.0.0.1:8188",  # ComfyUI default / Desktop standalone
    "http://127.0.0.1:8000",  # Alternate ComfyUI Desktop port
)

DEFAULT_KOKORO_VOICES = (
    "bm_george",   # British male documentary narrator
    "bm_lewis",    # British male warm baritone
    "bf_emma",     # British female narrator
    "af_heart",    # American female natural
    "am_michael",  # American male narrator
)

DEFAULT_WAN22_A14B_MULTIGPU_WORKFLOW: Dict[str, Any] = {
    "1": {"class_type": "UnetLoaderGGUFMultiGPU", "inputs": {"unet_name": "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", "device": "cuda:0"}},
    "2": {"class_type": "UnetLoaderGGUFMultiGPU", "inputs": {"unet_name": "Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", "device": "cuda:0"}},
    "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", "strength_model": 1.0}},
    "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", "strength_model": 1.0}},
    "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": 5.0}},
    "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["4", 0], "shift": 5.0}},
    "7": {"class_type": "CLIPLoaderGGUFMultiGPU", "inputs": {"clip_name": "umt5-xxl-encoder-Q5_K_M.gguf", "type": "wan", "device": "{{AUX_DEVICE}}"}},
    "8": {"class_type": "VAELoaderMultiGPU", "inputs": {"vae_name": "wan_2.1_vae.safetensors", "device": "{{AUX_DEVICE}}"}},
    "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": "{{PROMPT}}"}},
    "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": "{{NEGATIVE_PROMPT}}"}},
    "11": {"class_type": "LoadImage", "inputs": {"image": "{{INPUT_IMAGE}}"}},
    "12": {
        "class_type": "WanImageToVideo",
        "inputs": {
            "positive": ["9", 0],
            "negative": ["10", 0],
            "vae": ["8", 0],
            "width": 832,
            "height": 480,
            "length": "{{FRAMES}}",
            "batch_size": 1,
            "start_image": ["11", 0],
        },
    },
    "13": {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": ["5", 0],
            "add_noise": "enable",
            "noise_seed": "{{SEED}}",
            "steps": 8,
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["12", 0],
            "negative": ["12", 1],
            "latent_image": ["12", 2],
            "start_at_step": 0,
            "end_at_step": 4,
            "return_with_leftover_noise": "enable",
        },
    },
    "14": {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            "model": ["6", 0],
            "add_noise": "disable",
            "noise_seed": "{{SEED}}",
            "steps": 8,
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["12", 0],
            "negative": ["12", 1],
            "latent_image": ["13", 0],
            "start_at_step": 4,
            "end_at_step": 8,
            "return_with_leftover_noise": "disable",
        },
    },
    "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["8", 0]}},
    "16": {"class_type": "CreateVideo", "inputs": {"images": ["15", 0], "fps": 16.0}},
    "17": {"class_type": "SaveVideo", "inputs": {"video": ["16", 0], "filename_prefix": "lumos_studio/clip_a14b", "format": "mp4", "codec": "h264"}},
}


def compute_wan_frame_length(seconds: float, fps: int = 16, min_frames: int = 17, max_frames: int = 121) -> int:
    """Wan 2.2 requires `4k + 1` frames (e.g. 3.0s->49, 3.5s->57, 4.0s->65, 5.0s->81 @ 16fps)."""
    raw = max(min_frames, min(max_frames, int(round(float(seconds) * fps))))
    val = math.ceil((raw - 1) / 4.0) * 4 + 1
    return min(max_frames, max(min_frames, val))


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (s[:48] or f"project_{int(time.time())}")


class SovereignMediaStudio:
    """Air-gapped loopback Media Studio Director inside `sandbox_workspace/studio/`."""

    def __init__(self, sandbox_root: str | Path, comfy_url: Optional[str] = None, kokoro_dir: Optional[str | Path] = None):
        self.sandbox_root = Path(sandbox_root).resolve()
        self.studio_root = (self.sandbox_root / "studio").resolve()
        self.workflows_dir = (self.studio_root / "workflows").resolve()
        self.kokoro_dir = (
            Path(kokoro_dir).resolve()
            if kokoro_dir
            else (self.sandbox_root.parent / "models" / "kokoro").resolve()
        )
        self.studio_root.mkdir(parents=True, exist_ok=True)
        self.workflows_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_a14b_workflow()
        self.configured_comfy_url = (
            validate_sovereign_endpoint(comfy_url, allow_remote=False)
            if comfy_url
            else None
        )

    def _ensure_a14b_workflow(self) -> Path:
        wf_p = self.workflows_dir / "video_i2v_a14b_multigpu_api.json"
        if not wf_p.exists():
            try:
                wf_p.write_text(json.dumps(DEFAULT_WAN22_A14B_MULTIGPU_WORKFLOW, indent=2), encoding="utf-8")
            except Exception:
                pass
        return wf_p

    def detect_multigpu_aux_device(self, comfy_url: str) -> Optional[str]:
        """
        Queries loopback ComfyUI `/object_info/CLIPLoaderGGUFMultiGPU` to verify MultiGPU node
        availability and pick `cuda:1` (RTX 2080 SUPER) when present, else `cpu`.
        Returns None if the MultiGPU custom node is not installed in ComfyUI.
        """
        try:
            safe_url = validate_sovereign_endpoint(comfy_url, allow_remote=False)
            req = urllib.request.Request(f"{safe_url}/object_info/CLIPLoaderGGUFMultiGPU", method="GET")
            with self._loopback_opener().open(req, timeout=3.0) as resp:
                if resp.status != 200:
                    return None
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            devs = data.get("CLIPLoaderGGUFMultiGPU", {}).get("input", {}).get("optional", {}).get("device", [[]])[0]
            if isinstance(devs, list) and devs:
                return "cuda:1" if "cuda:1" in devs else "cpu"
            return "cpu"
        except Exception:
            return None

    def find_upscaler_weights(self, explicit_path: Optional[str] = None) -> Optional[Path]:
        """Locates RealESRGAN_x4plus_anime_6B.pth from env or local model folders (0 network downloads)."""
        candidates: List[Path] = []
        if explicit_path:
            candidates.append(Path(explicit_path))
        env_p = os.environ.get("LUMOS_UPSCALER_PATH", "").strip()
        if env_p:
            candidates.append(Path(env_p))
        candidates.extend([
            self.sandbox_root.parent / "models" / "upscale_models" / "RealESRGAN_x4plus_anime_6B.pth",
            Path(r"E:\ComfyUI\models\upscale_models\RealESRGAN_x4plus_anime_6B.pth"),
            Path(r"C:\ComfyUI\models\upscale_models\RealESRGAN_x4plus_anime_6B.pth"),
        ])
        for c in candidates:
            try:
                if c.is_file():
                    return c.resolve()
            except Exception:
                continue
        return None

    def _safe_studio_path(self, rel_path: str) -> Path:
        raw = str(rel_path or "").strip()
        if not raw or "\x00" in raw:
            raise PermissionError("Invalid studio path.")
        cand = Path(raw)
        full = cand if cand.is_absolute() else (self.studio_root / cand)
        return resolve_safe_path(full, [self.studio_root])

    @staticmethod
    def _loopback_opener() -> urllib.request.OpenerDirector:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def detect_comfyui(self) -> Optional[str]:
        """Probes loopback ComfyUI Desktop (:8000) and Portable (:8188) endpoints."""
        candidates = [self.configured_comfy_url] if self.configured_comfy_url else list(DEFAULT_COMFY_CANDIDATES)
        opener = self._loopback_opener()
        for base in candidates:
            if not base:
                continue
            try:
                safe_url = validate_sovereign_endpoint(base, allow_remote=False)
                req = urllib.request.Request(f"{safe_url}/system_stats", method="GET")
                with opener.open(req, timeout=1.5) as resp:
                    if resp.status == 200:
                        return safe_url
            except Exception:
                continue
        return None

    def status(self) -> Dict[str, Any]:
        """Reports readiness of local ComfyUI, FFmpeg, Kokoro TTS, workflows, and studio projects."""
        comfy = self.detect_comfyui()
        multigpu_aux = self.detect_multigpu_aux_device(comfy) if comfy else None
        upscaler_p = self.find_upscaler_weights()
        ffmpeg_bin = shutil.which("ffmpeg")
        try:
            import kokoro_onnx  # type: ignore # noqa: F401
            kokoro_pkg_ok = True
        except Exception:
            kokoro_pkg_ok = False
        kokoro_onnx_file = self.kokoro_dir / "kokoro-v1.0.onnx"
        kokoro_voices_file = self.kokoro_dir / "voices-v1.0.bin"
        kokoro_ok = kokoro_pkg_ok and kokoro_onnx_file.exists() and kokoro_voices_file.exists()

        workflows = sorted(p.name for p in self.workflows_dir.glob("*.json"))
        projects = sorted(
            p.name for p in self.studio_root.iterdir()
            if p.is_dir() and p.name != "workflows" and (p / "storyboard.json").exists()
        )
        return {
            "ok": True,
            "studio_dir": str(self.studio_root),
            "workflows_dir": str(self.workflows_dir),
            "comfyui_online": comfy is not None,
            "comfyui_url": comfy,
            "comfyui_multigpu_aux_device": multigpu_aux,
            "upscaler_ready": upscaler_p is not None,
            "upscaler_path": str(upscaler_p) if upscaler_p else None,
            "comfyui_expected_workflows": [
                "image_api.json",
                "video_i2v_a14b_multigpu_api.json",
                "video_i2v_api.json",
                "audio_acestep_api.json",
            ],
            "installed_workflows": workflows,
            "ffmpeg_ready": ffmpeg_bin is not None,
            "ffmpeg_path": ffmpeg_bin,
            "kokoro_tts_ready": kokoro_ok,
            "kokoro_pkg_installed": kokoro_pkg_ok,
            "kokoro_model_dir": str(self.kokoro_dir),
            "kokoro_voices_sample": list(DEFAULT_KOKORO_VOICES),
            "projects": projects,
            "vram_strategy": "Auto unload LM Studio + Ollama node2 -> ComfyUI Image -> `/free` -> Dual-GPU Wan 2.2 A14B LightX2V (4070 DiT + 2080S UMT5/VAE) -> `/free` -> RealESRGAN 1080p Upscale -> Broadcast Sidechain Mix",
        }

    def create_storyboard_plan(
        self,
        idea: str,
        scenes: int = 6,
        clip_seconds: int = 6,
        llm_fn: Optional[Callable[[str], str]] = None,
        project_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Creates a structured `storyboard.json` + `SHOT_SHEET.md` for multi-stage local rendering."""
        n_scenes = max(1, min(30, int(scenes)))
        clip_s = max(3, min(10, int(clip_seconds)))
        slug = _slugify(project_name or idea)
        proj_dir = self._safe_studio_path(slug)
        proj_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("images", "clips", "audio"):
            (proj_dir / sub).mkdir(exist_ok=True)

        parsed_scenes: List[Dict[str, Any]] = []
        used_llm = False
        if llm_fn is not None:
            plan_prompt = (
                f"Create a visual storyboard JSON array with EXACTLY {n_scenes} scenes for this video concept:\n"
                f"{idea}\n\n"
                "Return ONLY a valid JSON array of objects, each with keys:\n"
                '  "scene_id" (int 1..N), "title" (str), "image_prompt" (detailed still keyframe prompt), '
                '"motion_prompt" (5-8s camera/subject motion for Wan 2.2 I2V), '
                '"negative_prompt" (str), "narration_text" (str), "music_cue" (str).'
            )
            try:
                raw_out = llm_fn(plan_prompt)
                m = re.search(r"\[.*\]", raw_out, re.S)
                if m:
                    arr = json.loads(m.group(0))
                    if isinstance(arr, list) and arr:
                        used_llm = True
                        for idx, item in enumerate(arr[:n_scenes], 1):
                            if not isinstance(item, dict):
                                continue
                            parsed_scenes.append(
                                {
                                    "scene_id": idx,
                                    "title": str(item.get("title", f"Scene {idx}")),
                                    "clip_seconds": clip_s,
                                    "image_prompt": str(item.get("image_prompt", idea)),
                                    "motion_prompt": str(item.get("motion_prompt", "Slow cinematic camera push-in, subtle atmospheric motion")),
                                    "negative_prompt": str(item.get("negative_prompt", "blurry, watermark, text, deformed, flicker")),
                                    "narration_text": str(item.get("narration_text", "")),
                                    "music_cue": str(item.get("music_cue", "atmospheric cinematic synth pulse")),
                                    "image_file": f"images/scene_{idx:02d}.png",
                                    "clip_file": f"clips/clip_{idx:02d}.mp4",
                                    "voice_file": f"audio/voice_{idx:02d}.wav",
                                }
                            )
            except Exception:
                parsed_scenes = []

        if not parsed_scenes:
            beats = [
                "Opening establishing wide shot",
                "Rising atmospheric reveal",
                "Close-up symbolic focal detail",
                "Dynamic kinetic transition",
                "Climactic wide resonance vista",
                "Closing horizon fade-out",
            ]
            for idx in range(1, n_scenes + 1):
                beat = beats[(idx - 1) % len(beats)]
                parsed_scenes.append(
                    {
                        "scene_id": idx,
                        "title": f"Scene {idx:02d} — {beat}",
                        "clip_seconds": clip_s,
                        "image_prompt": f"{beat} depicting {idea}, ultra-detailed cinematic lighting, 16:9 composition, crisp textures",
                        "motion_prompt": f"Smooth 24fps cinematic dolly movement across {beat.lower()}, stable geometry, subtle particle motion",
                        "negative_prompt": "blurry, lowres, watermark, text overlay, jitter, deformed anatomy",
                        "narration_text": f"Scene {idx}: {idea} — {beat.lower()}.",
                        "music_cue": "ambient harmonic drone with subtle rhythmic pulse",
                        "image_file": f"images/scene_{idx:02d}.png",
                        "clip_file": f"clips/clip_{idx:02d}.mp4",
                        "voice_file": f"audio/voice_{idx:02d}.wav",
                    }
                )

        storyboard = {
            "project": slug,
            "idea": idea,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "generated_by_llm": used_llm,
            "scene_count": len(parsed_scenes),
            "target_clip_seconds": clip_s,
            "estimated_total_seconds": len(parsed_scenes) * clip_s,
            "recommended_models_12gb": {
                "image": "FLUX.1-schnell/dev FP8 or SDXL (ComfyUI)",
                "video_i2v": "Wan 2.2 TI2V-5B Q8/FP8 (~5.4 GB) or LTX-Video FP8 (ComfyUI)",
                "tts": "Kokoro-82M (Apache 2.0)",
                "music": "ACE-Step 1.5 (MIT, ComfyUI)",
            },
            "scenes": parsed_scenes,
        }
        sb_path = proj_dir / "storyboard.json"
        sb_path.write_text(json.dumps(storyboard, indent=2, ensure_ascii=False), encoding="utf-8")

        md_lines = [
            f"# Storyboard: {slug}",
            f"- **Concept:** {idea}",
            f"- **Scenes:** {len(parsed_scenes)} × ~{clip_s}s (~{len(parsed_scenes) * clip_s}s total)",
            "",
        ]
        for sc in parsed_scenes:
            md_lines.extend(
                [
                    f"## Scene {sc['scene_id']:02d}: {sc['title']}",
                    f"- **Image Prompt:** {sc['image_prompt']}",
                    f"- **Motion Prompt (I2V):** {sc['motion_prompt']}",
                    f"- **Narration:** {sc['narration_text']}",
                    f"- **Music Cue:** {sc['music_cue']}",
                    "",
                ]
            )
        (proj_dir / "SHOT_SHEET.md").write_text("\n".join(md_lines), encoding="utf-8")

        return {
            "ok": True,
            "project": slug,
            "project_dir": str(proj_dir.relative_to(self.sandbox_root)).replace("\\", "/"),
            "storyboard_path": str(sb_path.relative_to(self.sandbox_root)).replace("\\", "/"),
            "scene_count": len(parsed_scenes),
            "estimated_total_seconds": len(parsed_scenes) * clip_s,
            "generated_by_llm": used_llm,
        }

    def upload_image_to_comfy(self, comfy_url: str, image_path: Path) -> str:
        """Uploads a local PNG keyframe to ComfyUI `POST /upload/image` and returns its input filename."""
        safe_url = validate_sovereign_endpoint(comfy_url, allow_remote=False)
        boundary = f"----LumosStudioBoundary{int(time.time() * 1000)}"
        fname = image_path.name
        img_bytes = image_path.read_bytes()
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{fname}"\r\n'
            f"Content-Type: image/png\r\n\r\n"
        ).encode("utf-8") + img_bytes + (
            f"\r\n--{boundary}\r\n"
            f'Content-Disposition: form-data; name="overwrite"\r\n\r\n'
            f"true\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{safe_url}/upload/image",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with self._loopback_opener().open(req, timeout=30) as resp:
            meta = json.loads(resp.read().decode("utf-8", errors="replace"))
        return str(meta.get("name", fname))

    def render_voice_narration(
        self,
        project_slug: str,
        voice: str = "bm_george",
        speed: float = 1.0,
        lang: str = "en-gb",
    ) -> Dict[str, Any]:
        """Generates per-scene `.wav` voiceovers using local offline Kokoro-82M ONNX."""
        proj_dir = self._safe_studio_path(project_slug)
        sb_path = proj_dir / "storyboard.json"
        if not sb_path.exists():
            return {"ok": False, "error": f"No storyboard.json found for project '{project_slug}'."}

        model_p = self.kokoro_dir / "kokoro-v1.0.onnx"
        voices_p = self.kokoro_dir / "voices-v1.0.bin"
        if not model_p.exists() or not voices_p.exists():
            return {
                "ok": False,
                "error": f"Kokoro-82M ONNX weights missing in {self.kokoro_dir} (need kokoro-v1.0.onnx & voices-v1.0.bin).",
            }
        try:
            import soundfile as sf  # type: ignore
            from kokoro_onnx import Kokoro  # type: ignore
        except ImportError as exc:
            return {"ok": False, "error": f"Missing package for native voice narration: {exc}. Install via `pip install kokoro-onnx soundfile`."}

        eff_lang = "en-gb" if voice.startswith(("bm_", "bf_")) else ("en-us" if voice.startswith(("am_", "af_")) else lang)
        sb = json.loads(sb_path.read_text(encoding="utf-8"))
        kokoro = Kokoro(str(model_p), str(voices_p))
        rendered: List[Dict[str, Any]] = []
        wav_paths: List[Path] = []

        for sc in sb.get("scenes", []):
            text = str(sc.get("narration_text", "")).strip()
            if not text:
                continue
            out_wav = proj_dir / sc.get("voice_file", f"audio/voice_{int(sc['scene_id']):02d}.wav")
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            samples, sr = kokoro.create(text, voice=voice, speed=float(speed), lang=eff_lang)
            sf.write(str(out_wav), samples, sr)
            wav_paths.append(out_wav)
            rendered.append({
                "scene_id": sc["scene_id"],
                "file": str(out_wav.relative_to(self.sandbox_root)).replace("\\", "/"),
                "duration_s": round(len(samples) / max(1, sr), 2),
            })

        merged_rel = None
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin and wav_paths:
            vlist = proj_dir / "voice_concat.txt"
            vlist.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in wav_paths) + "\n", encoding="utf-8")
            merged = proj_dir / "audio" / "voice_track.wav"
            proc = subprocess.run(
                [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(vlist), "-c", "copy", str(merged)],
                capture_output=True, text=True, timeout=60,
            )
            if proc.returncode == 0 and merged.exists():
                merged_rel = str(merged.relative_to(self.sandbox_root)).replace("\\", "/")

        return {
            "ok": True,
            "project": project_slug,
            "voice": voice,
            "lang": eff_lang,
            "clips_rendered": len(rendered),
            "voices": rendered,
            "merged_voice_track": merged_rel,
        }

    def comfy_free_vram(self, comfy_url: str) -> bool:
        """Instructs local ComfyUI to unload models & free GPU VRAM between stages."""
        safe_url = validate_sovereign_endpoint(comfy_url, allow_remote=False)
        try:
            data = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
            req = urllib.request.Request(
                f"{safe_url}/free",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self._loopback_opener().open(req, timeout=10) as resp:
                return resp.status == 200
        except Exception:
            return False

    @staticmethod
    def _inject_workflow_vars(workflow: Dict[str, Any], replacements: Dict[str, Any]) -> Dict[str, Any]:
        """Substitutes `{{PROMPT}}`, `{{NEGATIVE_PROMPT}}`, `{{INPUT_IMAGE}}`, `{{SEED}}` into ComfyUI API JSON."""
        raw = json.dumps(workflow)
        for key, val in replacements.items():
            placeholder = "{{" + key + "}}"
            if isinstance(val, (int, float)):
                raw = raw.replace(f'"{placeholder}"', str(val))
            raw = raw.replace(placeholder, json.dumps(str(val))[1:-1])
        return json.loads(raw)

    def _run_comfy_prompt(self, comfy_url: str, workflow: Dict[str, Any], out_path: Path, poll_timeout_s: int = 300) -> Dict[str, Any]:
        safe_url = validate_sovereign_endpoint(comfy_url, allow_remote=False)
        opener = self._loopback_opener()
        payload = json.dumps({"prompt": workflow}).encode("utf-8")
        req = urllib.request.Request(
            f"{safe_url}/prompt",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=30) as resp:
            queued = json.loads(resp.read().decode("utf-8", errors="replace"))
        pid = queued.get("prompt_id")
        if not pid:
            return {"ok": False, "error": f"ComfyUI did not return prompt_id: {queued}"}

        t0 = time.time()
        while time.time() - t0 < poll_timeout_s:
            time.sleep(1.5)
            h_req = urllib.request.Request(f"{safe_url}/history/{pid}", method="GET")
            with opener.open(h_req, timeout=15) as h_resp:
                hist = json.loads(h_resp.read().decode("utf-8", errors="replace"))
            if pid not in hist:
                continue
            outputs = hist[pid].get("outputs", {})
            for node_out in outputs.values():
                for media_key in ("images", "gifs", "videos", "audio"):
                    items = node_out.get(media_key) or []
                    if items:
                        first = items[0]
                        qs = urllib.parse.urlencode(
                            {
                                "filename": first.get("filename", ""),
                                "subfolder": first.get("subfolder", ""),
                                "type": first.get("type", "output"),
                            }
                        )
                        v_req = urllib.request.Request(f"{safe_url}/view?{qs}", method="GET")
                        with opener.open(v_req, timeout=60) as v_resp:
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            out_path.write_bytes(v_resp.read())
                        return {"ok": True, "prompt_id": pid, "saved": str(out_path)}
            return {"ok": False, "error": f"ComfyUI finished prompt {pid} with no downloadable media outputs."}
        return {"ok": False, "error": f"ComfyUI prompt {pid} timed out after {poll_timeout_s}s."}

    def render_project(
        self,
        project_slug: str,
        stage: str = "all",
        unload_llm_fn: Optional[Callable[[], str]] = None,
        safety_check_fn: Optional[Callable[[], tuple[bool, List[str]]]] = None,
        vertical: bool = False,
        image_style: Optional[str] = None,
        video_profile: str = "auto",
        force: bool = False,
    ) -> Dict[str, Any]:
        """Executes VRAM-safe sequential rendering via local ComfyUI for a storyboard project."""
        proj_dir = self._safe_studio_path(project_slug)
        sb_path = proj_dir / "storyboard.json"
        if not sb_path.exists():
            return {"ok": False, "error": f"No storyboard.json found for project '{project_slug}'."}
        sb = json.loads(sb_path.read_text(encoding="utf-8"))
        use_vertical = bool(vertical or sb.get("aspect_ratio") == "9:16")
        eff_style = (image_style or str(sb.get("image_style", "default"))).strip().lower()
        v_prof = (video_profile or str(sb.get("video_profile", "auto"))).strip().lower()

        want_stages = {"images", "video", "audio", "voice"} if stage == "all" else {stage}
        scenes = sb.get("scenes", [])

        if stage == "voice":
            return self.render_voice_narration(project_slug)

        comfy_url = self.detect_comfyui() if (want_stages & {"images", "video", "audio"}) else None
        if (want_stages & {"images", "video", "audio"}) and not comfy_url:
            return {
                "ok": False,
                "error": "Local ComfyUI not reachable on 127.0.0.1:8188 or 127.0.0.1:8000.",
                "hint": "Start ComfyUI Desktop so its local API is listening on 127.0.0.1:8188, then re-run `studio render`.",
            }

        unload_note = unload_llm_fn() if (unload_llm_fn is not None and comfy_url) else "skipped"
        results: Dict[str, Any] = {
            "ok": True,
            "project": project_slug,
            "aspect_ratio": "9:16" if use_vertical else "16:9",
            "image_style": eff_style,
            "video_profile": v_prof,
            "comfyui_url": comfy_url,
            "llm_unload": unload_note,
            "rendered_images": [],
            "rendered_clips": [],
            "rendered_audio": [],
            "rendered_voices": None,
            "warnings": [],
        }

        def _check_hw() -> bool:
            if safety_check_fn is None:
                return True
            ok_hw, warns = safety_check_fn()
            if not ok_hw:
                results["warnings"].extend(warns)
            return ok_hw

        def _apply_aspect(wf_dict: Dict[str, Any]) -> Dict[str, Any]:
            for node in wf_dict.values():
                if not isinstance(node, dict):
                    continue
                ctype = node.get("class_type", "")
                inp = node.get("inputs", {})
                if not isinstance(inp, dict):
                    continue
                if ctype in ("EmptyLatentImage", "EmptySD3LatentImage"):
                    if use_vertical:
                        inp["width"], inp["height"] = 768, 1344
                elif ctype in ("Wan22ImageToVideoLatent", "WanImageToVideo"):
                    if use_vertical:
                        inp["width"], inp["height"] = 480, 832
                    else:
                        inp["width"], inp["height"] = 832, 480
            return wf_dict

        if "images" in want_stages and comfy_url:
            style_wf = self.workflows_dir / f"image_{eff_style}_api.json"
            wf_path = style_wf if (eff_style not in ("", "default", "zimage") and style_wf.exists()) else (self.workflows_dir / "image_api.json")
            if not wf_path.exists():
                results["warnings"].append(f"Missing {wf_path.name}.")
            else:
                base_wf = json.loads(wf_path.read_text(encoding="utf-8"))
                total_sc = len(scenes)
                for sc in scenes:
                    out_p = proj_dir / sc["image_file"]
                    if not force and out_p.exists() and out_p.stat().st_size > 20_000:
                        print(f"[Studio] [SKIP] image {sc['scene_id']}/{total_sc} already exists ({out_p.stat().st_size // 1024} KB)", flush=True)
                        results["rendered_images"].append({"scene_id": sc["scene_id"], "ok": True, "skipped": True, "saved": str(out_p)})
                        continue
                    if not _check_hw():
                        results["warnings"].append("Paused image stage due to QTESafetyGuard thermal/RAM threshold.")
                        break
                    t_sc = time.perf_counter()
                    print(f"[Studio] Rendering image {sc['scene_id']}/{total_sc} ({wf_path.stem}, {'9:16' if use_vertical else '16:9'})...", flush=True)
                    wf = _apply_aspect(
                        self._inject_workflow_vars(
                            copy.deepcopy(base_wf),
                            {
                                "PROMPT": sc["image_prompt"],
                                "NEGATIVE_PROMPT": sc.get("negative_prompt", ""),
                                "SEED": 1000 + int(sc["scene_id"]),
                            },
                        )
                    )
                    r = self._run_comfy_prompt(comfy_url, wf, out_p)
                    print(f"[Studio]   -> {'OK' if r.get('ok') else 'ERR'} ({time.perf_counter() - t_sc:.1f}s): {sc['image_file']}", flush=True)
                    results["rendered_images"].append({"scene_id": sc["scene_id"], **r})
                self.comfy_free_vram(comfy_url)

        if "video" in want_stages and comfy_url:
            a14b_wf = self.workflows_dir / "video_i2v_a14b_multigpu_api.json"
            fb_wf = self.workflows_dir / "video_i2v_api.json"
            aux_dev = self.detect_multigpu_aux_device(comfy_url)
            use_a14b = (v_prof == "a14b" and a14b_wf.exists()) or (v_prof == "auto" and a14b_wf.exists() and aux_dev is not None)
            wf_path = a14b_wf if use_a14b else fb_wf
            eff_aux = aux_dev or "cpu"
            results["video_workflow_used"] = wf_path.name
            results["video_aux_device"] = eff_aux if use_a14b else "single_gpu"
            if not wf_path.exists():
                results["warnings"].append(f"Missing workflows/{wf_path.name}.")
            else:
                base_wf = json.loads(wf_path.read_text(encoding="utf-8"))
                total_sc = len(scenes)
                for sc in scenes:
                    out_p = proj_dir / sc["clip_file"]
                    if not force and out_p.exists() and out_p.stat().st_size > 50_000:
                        print(f"[Studio] [SKIP] clip {sc['scene_id']}/{total_sc} already exists ({out_p.stat().st_size // 1024} KB)", flush=True)
                        results["rendered_clips"].append({"scene_id": sc["scene_id"], "ok": True, "skipped": True, "saved": str(out_p)})
                        continue
                    if not _check_hw():
                        results["warnings"].append("Paused video stage due to QTESafetyGuard thermal/RAM threshold.")
                        break
                    img_p = proj_dir / sc["image_file"]
                    if not img_p.exists():
                        results["warnings"].append(f"Skipped video scene {sc['scene_id']}: missing keyframe {sc['image_file']}.")
                        continue
                    t_sc = time.perf_counter()
                    sec_len = float(sc.get("clip_seconds", 4.0))
                    n_frames = compute_wan_frame_length(sec_len, fps=16 if use_a14b else 24)
                    engine_lbl = f"Wan 2.2 A14B Dual-GPU (cuda:0 + {eff_aux}, {n_frames}f)" if use_a14b else f"Wan 2.2 5B ({n_frames}f)"
                    print(f"[Studio] Rendering {engine_lbl} clip {sc['scene_id']}/{total_sc} ({'9:16' if use_vertical else '16:9'})...", flush=True)
                    uploaded_name = self.upload_image_to_comfy(comfy_url, img_p)
                    wf = _apply_aspect(
                        self._inject_workflow_vars(
                            copy.deepcopy(base_wf),
                            {
                                "PROMPT": sc["motion_prompt"],
                                "NEGATIVE_PROMPT": sc.get("negative_prompt", ""),
                                "INPUT_IMAGE": uploaded_name,
                                "SEED": 2000 + int(sc["scene_id"]),
                                "SECONDS": sec_len,
                                "FRAMES": n_frames,
                                "AUX_DEVICE": eff_aux,
                            },
                        )
                    )
                    r = self._run_comfy_prompt(comfy_url, wf, out_p, poll_timeout_s=600)
                    print(f"[Studio]   -> {'OK' if r.get('ok') else 'ERR'} ({time.perf_counter() - t_sc:.1f}s): {sc['clip_file']}", flush=True)
                    results["rendered_clips"].append({"scene_id": sc["scene_id"], **r})
                self.comfy_free_vram(comfy_url)

        if "audio" in want_stages and comfy_url:
            wf_path = self.workflows_dir / "audio_acestep_api.json"
            if not wf_path.exists():
                results["warnings"].append("Missing workflows/audio_acestep_api.json.")
            else:
                t_au = time.perf_counter()
                print(f"[Studio] Rendering ACE-Step 1.5 soundtrack ({sb.get('estimated_total_seconds', 36)}s)...", flush=True)
                base_wf = json.loads(wf_path.read_text(encoding="utf-8"))
                cue = (
                    str(sb.get("music_prompt", "")).strip()
                    or "; ".join(sc.get("music_cue", "") for sc in scenes[:4] if sc.get("music_cue"))
                    or sb.get("idea", "")
                )
                wf = self._inject_workflow_vars(
                    copy.deepcopy(base_wf),
                    {"PROMPT": cue, "SECONDS": sb.get("estimated_total_seconds", 36), "SEED": 3001},
                )
                out_p = proj_dir / "audio" / "music.wav"
                r = self._run_comfy_prompt(comfy_url, wf, out_p, poll_timeout_s=300)
                print(f"[Studio]   -> {'OK' if r.get('ok') else 'ERR'} ({time.perf_counter() - t_au:.1f}s): audio/music.wav", flush=True)
                results["rendered_audio"].append(r)
                self.comfy_free_vram(comfy_url)

        if "voice" in want_stages:
            results["rendered_voices"] = self.render_voice_narration(project_slug)

        return results

    def extract_last_frame(self, video_rel: str, out_png_rel: str) -> Dict[str, Any]:
        """Extracts the exact final frame of an MP4 clip via `ffmpeg` for chained 15-20s I2V generation."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return {"ok": False, "error": "ffmpeg not found on PATH."}
        src = self._safe_studio_path(video_rel)
        dst = self._safe_studio_path(out_png_rel)
        if not src.exists():
            return {"ok": False, "error": f"Clip not found inside sandbox_workspace/studio: {video_rel}"}
        dst.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [ffmpeg_bin, "-y", "-sseof", "-0.1", "-i", str(src), "-vframes", "1", str(dst)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0 or not dst.exists():
            return {"ok": False, "error": f"ffmpeg last-frame extraction failed: {proc.stderr[-300:]}"}
        return {
            "ok": True,
            "source_clip": str(src.relative_to(self.studio_root)).replace("\\", "/"),
            "last_frame_png": str(dst.relative_to(self.studio_root)).replace("\\", "/"),
        }

    def assemble_rough_cut(self, project_slug: str, still_duration_s: float = 4.0) -> Dict[str, Any]:
        """Assembles clips (or still storyboard PNGs into a preview animatic) via `ffmpeg`, keeping raw assets intact."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return {"ok": False, "error": "ffmpeg not found on PATH."}
        proj_dir = self._safe_studio_path(project_slug)
        if not proj_dir.exists():
            return {"ok": False, "error": f"Project folder not found: {project_slug}"}

        clips = sorted((proj_dir / "clips").glob("*.mp4")) if (proj_dir / "clips").exists() else []
        images = sorted((proj_dir / "images").glob("*.png")) if (proj_dir / "images").exists() else []
        music_wav = proj_dir / "audio" / "music.wav"

        if clips:
            concat_txt = proj_dir / "concat_list.txt"
            lines = [f"file '{p.resolve().as_posix()}'" for p in clips]
            concat_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
            out_mp4 = proj_dir / "rough_cut.mp4"
            cmd = [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt)]
            if music_wav.exists():
                cmd.extend(["-i", str(music_wav), "-c:v", "copy", "-c:a", "aac", "-shortest", str(out_mp4)])
            else:
                cmd.extend(["-c", "copy", str(out_mp4)])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if proc.returncode != 0:
                return {"ok": False, "error": f"ffmpeg concat failed: {proc.stderr[-300:]}"}
            return {
                "ok": True,
                "mode": "video_clips_concat",
                "clip_count": len(clips),
                "audio_muxed": music_wav.exists(),
                "output_mp4": str(out_mp4.relative_to(self.sandbox_root)).replace("\\", "/"),
            }

        if images:
            concat_txt = proj_dir / "animatic_list.txt"
            dur = max(1.0, min(15.0, float(still_duration_s)))
            lines = []
            for p in images:
                lines.append(f"file '{p.resolve().as_posix()}'")
                lines.append(f"duration {dur}")
            lines.append(f"file '{images[-1].resolve().as_posix()}'")
            concat_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
            out_mp4 = proj_dir / "animatic_preview.mp4"
            cmd = [
                ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                "-vsync", "vfr", "-pix_fmt", "yuv420p", str(out_mp4),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if proc.returncode != 0:
                return {"ok": False, "error": f"ffmpeg animatic failed: {proc.stderr[-300:]}"}
            return {
                "ok": True,
                "mode": "still_storyboard_animatic",
                "image_count": len(images),
                "output_mp4": str(out_mp4.relative_to(self.sandbox_root)).replace("\\", "/"),
            }

        return {"ok": False, "error": f"No rendered clips/*.mp4 or images/*.png found in project '{project_slug}' yet."}

    def run_visual_qa(self, project_slug: str, jepa_sidecar: Any = None) -> Dict[str, Any]:
        """
        v2.2.0 Zero-Token Perceptual/Latent Visual QA (`studio qa <project>`):
          Inspects rendered storyboard frames inside `sandbox_workspace/studio/<project>/images/`
          with 0 MB VRAM and 0 network calls, flagging blank/blown-out frames and abrupt cuts.
        """
        proj_dir = self._safe_studio_path(project_slug)
        if not proj_dir.exists():
            return {"ok": False, "error": f"Project folder not found: {project_slug}"}
        img_dir = proj_dir / "images"
        imgs: List[Path] = []
        if img_dir.exists():
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
                imgs.extend(sorted(img_dir.glob(ext)))
        imgs = sorted(set(imgs))
        if not imgs:
            return {"ok": False, "error": f"No rendered images found inside {project_slug}/images/."}
        if jepa_sidecar is None:
            from .jepa_sidecar import JEPASidecarEngine
            jepa_sidecar = JEPASidecarEngine(self.sandbox_root / "jepa")
        qa = jepa_sidecar.verify_visual_qa(imgs)
        return {"project": project_slug, **qa}

    def upscale_clips(
        self,
        project_slug: str,
        vertical: Optional[bool] = None,
        target_fps: int = 24,
        upscaler_path: Optional[str] = None,
        force: bool = False,
        unload_llm_fn: Optional[Callable[[], str]] = None,
    ) -> Dict[str, Any]:
        """
        v2.4.1 GPU RealESRGAN_x4plus_anime_6B 1080p Upscaler (`studio upscale <proj>`):
          - Frees ComfyUI VRAM (and optional LLM VRAM) before upscaling.
          - Uses `spandrel` + PyTorch FP16 GPU with `RealESRGAN_x4plus_anime_6B.pth` when present,
            falling back cleanly to high-quality `ffmpeg` Lanczos 1080p scaling when weights or
            `spandrel` are unavailable.
          - Writes crisp 1080x1920 (9:16) or 1920x1080 (16:9) 24fps clips to `clips_1080p/`.
        """
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return {"ok": False, "error": "ffmpeg not found on PATH."}
        proj_dir = self._safe_studio_path(project_slug)
        clips_dir = proj_dir / "clips"
        if not clips_dir.exists():
            return {"ok": False, "error": f"No clips/ folder found in project '{project_slug}'."}
        clips = sorted(clips_dir.glob("*.mp4"))
        if not clips:
            return {"ok": False, "error": f"No .mp4 clips found in '{project_slug}/clips/'."}

        sb_path = proj_dir / "storyboard.json"
        sb = json.loads(sb_path.read_text(encoding="utf-8")) if sb_path.exists() else {}
        use_vert = bool(vertical) if vertical is not None else (sb.get("aspect_ratio") == "9:16")
        out_w, out_h = (1080, 1920) if use_vert else (1920, 1080)
        fps = max(12, min(60, int(target_fps)))

        comfy_url = self.detect_comfyui()
        if comfy_url:
            self.comfy_free_vram(comfy_url)
        if unload_llm_fn is not None:
            try:
                unload_llm_fn()
            except Exception:
                pass

        out_dir = proj_dir / "clips_1080p"
        out_dir.mkdir(parents=True, exist_ok=True)
        weights = self.find_upscaler_weights(upscaler_path)

        spandrel_model = None
        torch_mod = None
        cv2_mod = None
        np_mod = None
        backend = "ffmpeg_lanczos"
        device = "cpu"
        if weights is not None:
            try:
                import cv2 as _cv2  # type: ignore
                import numpy as _np  # type: ignore
                import spandrel as _spandrel  # type: ignore
                import torch as _torch  # type: ignore

                device = "cuda:0" if _torch.cuda.is_available() else "cpu"
                mdl = _spandrel.ModelLoader(device=device).load_from_file(str(weights))
                mdl.eval()
                if device.startswith("cuda"):
                    mdl.half()
                spandrel_model, torch_mod, cv2_mod, np_mod = mdl, _torch, _cv2, _np
                backend = f"realesrgan_anime_6b ({device})"
            except Exception:
                spandrel_model = None

        upscaled: List[Dict[str, Any]] = []
        for idx, clip_p in enumerate(clips, 1):
            dst_p = out_dir / clip_p.name
            if not force and dst_p.exists() and dst_p.stat().st_size > 80_000:
                upscaled.append({"clip": clip_p.name, "ok": True, "skipped": True, "output": str(dst_p.relative_to(self.sandbox_root)).replace("\\", "/")})
                continue
            t0 = time.perf_counter()
            print(f"[Studio] Upscaling {idx}/{len(clips)} -> {out_w}x{out_h}@{fps}fps ({backend}): {clip_p.name}", flush=True)
            if spandrel_model is not None and torch_mod is not None and cv2_mod is not None and np_mod is not None:
                cap = cv2_mod.VideoCapture(str(clip_p))
                src_fps = cap.get(cv2_mod.CAP_PROP_FPS) or 16.0
                frames = []
                while True:
                    ok_f, fr = cap.read()
                    if not ok_f:
                        break
                    frames.append(fr)
                cap.release()
                if not frames:
                    upscaled.append({"clip": clip_p.name, "ok": False, "error": "empty clip"})
                    continue
                dur_s = len(frames) / max(1.0, float(src_fps))
                n_out = max(1, int(round(dur_s * fps)))
                idxs = np_mod.linspace(0, len(frames) - 1, n_out)
                retimed = [frames[int(round(pos))] for pos in idxs]

                proc = subprocess.Popen(
                    [
                        ffmpeg_bin, "-y",
                        "-f", "rawvideo", "-pix_fmt", "bgr24",
                        "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "-",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst_p),
                    ],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                assert proc.stdin is not None
                with torch_mod.inference_mode():
                    for b0 in range(0, len(retimed), 4):
                        chunk = retimed[b0:b0 + 4]
                        arr = np_mod.stack([cv2_mod.cvtColor(f, cv2_mod.COLOR_BGR2RGB) for f in chunk], axis=0)
                        ten = torch_mod.from_numpy(arr).permute(0, 3, 1, 2).to(
                            device=device, dtype=(torch_mod.float16 if device.startswith("cuda") else torch_mod.float32)
                        ) / 255.0
                        up = spandrel_model(ten).clamp(0, 1)
                        up = torch_mod.nn.functional.interpolate(up, size=(out_h, out_w), mode="bicubic", align_corners=False).clamp(0, 1)
                        up_np = up.permute(0, 2, 3, 1).mul(255.0).byte().cpu().numpy()
                        for rgb in up_np:
                            proc.stdin.write(cv2_mod.cvtColor(rgb, cv2_mod.COLOR_RGB2BGR).tobytes())
                proc.stdin.close()
                rc = proc.wait(timeout=300)
                ok_c = rc == 0 and dst_p.exists()
            else:
                vf = f"scale={out_w}:{out_h}:flags=lanczos,fps={fps}"
                proc = subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-i", str(clip_p), "-vf", vf,
                        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst_p),
                    ],
                    capture_output=True, text=True, timeout=300,
                )
                ok_c = proc.returncode == 0 and dst_p.exists()
            upscaled.append({
                "clip": clip_p.name,
                "ok": ok_c,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "output": str(dst_p.relative_to(self.sandbox_root)).replace("\\", "/") if ok_c else None,
            })

        if spandrel_model is not None and torch_mod is not None and torch_mod.cuda.is_available():
            del spandrel_model
            torch_mod.cuda.empty_cache()

        return {
            "ok": all(u.get("ok") for u in upscaled),
            "project": project_slug,
            "backend": backend,
            "resolution": f"{out_w}x{out_h}",
            "fps": fps,
            "clips_upscaled": len(upscaled),
            "results": upscaled,
        }

    def mix_master_audio(
        self,
        project_slug: str,
        music_rel: Optional[str] = None,
        voice_rel: Optional[str] = None,
        video_rel: Optional[str] = None,
        duck_ratio: float = 4.5,
    ) -> Dict[str, Any]:
        """
        v2.4.1 Broadcast Sidechain-Ducked Audio Master & Zero-Loss Video Mux (`studio mix <proj>`):
          - Works seamlessly with external Suno `.mp3` + ElevenLabs `.wav` dropped into `audio/`,
            OR local ACE-Step + Kokoro-82M tracks.
          - Sidechain-ducks music under dialogue (`sidechaincompress` 15ms attack / 240ms release),
            limits & normalizes to `-14 LUFS` (`loudnorm=I=-14:TP=-1.0`), and stream-copies video
            (`-c:v copy -c:a aac -b:a 256k -movflags +faststart`) into `final_master.mp4`.
        """
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return {"ok": False, "error": "ffmpeg not found on PATH."}
        proj_dir = self._safe_studio_path(project_slug)
        if not proj_dir.exists():
            return {"ok": False, "error": f"Project folder not found: {project_slug}"}

        def _resolve_proj_file(rel: Optional[str], fallbacks: List[Path]) -> Optional[Path]:
            if rel:
                cand = resolve_safe_path(proj_dir / rel, [proj_dir])
                return cand if cand.is_file() else None
            for fb in fallbacks:
                if fb.is_file():
                    return fb
            return None

        audio_dir = proj_dir / "audio"
        audio_dir.mkdir(exist_ok=True)
        mp3s = sorted(audio_dir.glob("*.mp3")) + sorted(proj_dir.glob("*.mp3"))
        music_p = _resolve_proj_file(
            music_rel,
            [audio_dir / "music.wav", audio_dir / "music.mp3"] + mp3s,
        )
        voice_p = _resolve_proj_file(
            voice_rel,
            [audio_dir / "master_voices_only.wav", audio_dir / "voice_track.wav", audio_dir / "voice.wav"],
        )
        if music_p is None and voice_p is None:
            return {
                "ok": False,
                "error": f"No music or voice file found inside {project_slug}/audio/. Drop a Suno .mp3 / ElevenLabs .wav or run `studio render` first.",
            }

        final_wav = audio_dir / "final_mix.wav"
        if music_p and voice_p:
            ratio = max(1.5, min(12.0, float(duck_ratio)))
            fc = (
                "[1:a]aresample=48000,aformat=channel_layouts=stereo,asplit=2[v_sc][v_raw];"
                "[v_raw]volume=1.22[v_main];"
                "[0:a]aresample=48000,aformat=channel_layouts=stereo,volume=0.68[m_pre];"
                f"[m_pre][v_sc]sidechaincompress=threshold=0.025:ratio={ratio:.1f}:attack=15:release=240:makeup=1[m_duck];"
                "[m_duck][v_main]amix=inputs=2:duration=longest:normalize=0,"
                "alimiter=limit=0.95,loudnorm=I=-14:TP=-1.0[final]"
            )
            cmd = [ffmpeg_bin, "-y", "-i", str(music_p), "-i", str(voice_p), "-filter_complex", fc, "-map", "[final]", "-ar", "48000", "-ac", "2", str(final_wav)]
            mix_mode = "sidechain_ducked_music_and_voice"
        else:
            solo = music_p or voice_p
            assert solo is not None
            cmd = [ffmpeg_bin, "-y", "-i", str(solo), "-af", "alimiter=limit=0.95,loudnorm=I=-14:TP=-1.0", "-ar", "48000", "-ac", "2", str(final_wav)]
            mix_mode = "normalized_music_only" if music_p else "normalized_voice_only"

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0 or not final_wav.exists():
            return {"ok": False, "error": f"ffmpeg audio master failed: {proc.stderr[-300:]}"}

        # Locate video source (prefer explicit, else 1080p concat, else rough_cut.mp4)
        vid_p = _resolve_proj_file(video_rel, [proj_dir / "rough_cut_1080p.mp4", proj_dir / "rough_cut.mp4"])
        if vid_p is None and (proj_dir / "clips_1080p").exists():
            up_clips = sorted((proj_dir / "clips_1080p").glob("*.mp4"))
            if up_clips:
                clist = proj_dir / "concat_1080p.txt"
                clist.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in up_clips) + "\n", encoding="utf-8")
                vid_p = proj_dir / "rough_cut_1080p.mp4"
                subprocess.run([ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(clist), "-c", "copy", str(vid_p)], capture_output=True, text=True, timeout=120)

        master_mp4_rel = None
        if vid_p and vid_p.exists():
            master_mp4 = proj_dir / "final_master.mp4"
            mproc = subprocess.run(
                [
                    ffmpeg_bin, "-y", "-i", str(vid_p), "-i", str(final_wav),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart",
                    str(master_mp4),
                ],
                capture_output=True, text=True, timeout=180,
            )
            if mproc.returncode == 0 and master_mp4.exists():
                master_mp4_rel = str(master_mp4.relative_to(self.sandbox_root)).replace("\\", "/")

        return {
            "ok": True,
            "project": project_slug,
            "mix_mode": mix_mode,
            "music_source": str(music_p.name) if music_p else None,
            "voice_source": str(voice_p.name) if voice_p else None,
            "final_wav": str(final_wav.relative_to(self.sandbox_root)).replace("\\", "/"),
            "final_master_mp4": master_mp4_rel,
        }

    def build_clip_strips(self, project_slug: str, frames_per_clip: int = 6) -> Dict[str, Any]:
        """Builds a 6-frame visual QA contact strip (.jpg) for every rendered clip inside `qa_strips/`."""
        proj_dir = self._safe_studio_path(project_slug)
        src_dir = (proj_dir / "clips_1080p") if (proj_dir / "clips_1080p").exists() and list((proj_dir / "clips_1080p").glob("*.mp4")) else (proj_dir / "clips")
        clips = sorted(src_dir.glob("*.mp4")) if src_dir.exists() else []
        if not clips:
            return {"ok": False, "error": f"No .mp4 clips found in '{project_slug}' to build QA strips."}
        try:
            import cv2  # type: ignore
            import numpy as np  # type: ignore
            from PIL import Image, ImageDraw  # type: ignore
        except ImportError as exc:
            return {"ok": False, "error": f"Strip generation requires opencv-python, numpy, pillow: {exc}"}

        out_dir = proj_dir / "qa_strips"
        out_dir.mkdir(parents=True, exist_ok=True)
        n = max(2, min(10, int(frames_per_clip)))
        strips: List[str] = []
        for cp in clips:
            cap = cv2.VideoCapture(str(cp))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            idxs = np.linspace(0, max(total - 1, 0), n, dtype=int)
            frames = []
            for fi in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok_f, fr = cap.read()
                if ok_f:
                    frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            cap.release()
            if not frames:
                continue
            fh, fw = frames[0].shape[:2]
            tw = 240
            th = max(120, int(round(tw * (fh / max(1, fw)))))
            strip = Image.new("RGB", (tw * len(frames), th + 24), (14, 15, 22))
            dr = ImageDraw.Draw(strip)
            for k, (fi, fr) in enumerate(zip(idxs, frames)):
                im = Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS)
                strip.paste(im, (k * tw, 0))
                dr.text((k * tw + 8, th + 5), f"f{int(fi)}", fill=(230, 235, 245))
            out_jpg = out_dir / f"{cp.stem}_strip.jpg"
            strip.save(str(out_jpg), "JPEG", quality=88)
            strips.append(str(out_jpg.relative_to(self.sandbox_root)).replace("\\", "/"))

        return {"ok": True, "project": project_slug, "strips_created": len(strips), "strips": strips}
