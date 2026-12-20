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
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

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
        self.configured_comfy_url = (
            validate_sovereign_endpoint(comfy_url, allow_remote=False)
            if comfy_url
            else None
        )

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
            "comfyui_expected_workflows": ["image_api.json", "video_i2v_api.json", "audio_acestep_api.json"],
            "installed_workflows": workflows,
            "ffmpeg_ready": ffmpeg_bin is not None,
            "ffmpeg_path": ffmpeg_bin,
            "kokoro_tts_ready": kokoro_ok,
            "kokoro_pkg_installed": kokoro_pkg_ok,
            "kokoro_model_dir": str(self.kokoro_dir),
            "kokoro_voices_sample": list(DEFAULT_KOKORO_VOICES),
            "projects": projects,
            "vram_strategy": "Auto `lms unload --all` -> ComfyUI Image -> `/free` -> Wan 2.2 TI2V-5B -> `/free` -> ACE-Step Music -> Native Kokoro-82M Voice",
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
    ) -> Dict[str, Any]:
        """Executes VRAM-safe sequential rendering via local ComfyUI for a storyboard project."""
        proj_dir = self._safe_studio_path(project_slug)
        sb_path = proj_dir / "storyboard.json"
        if not sb_path.exists():
            return {"ok": False, "error": f"No storyboard.json found for project '{project_slug}'."}
        sb = json.loads(sb_path.read_text(encoding="utf-8"))
        use_vertical = bool(vertical or sb.get("aspect_ratio") == "9:16")
        eff_style = (image_style or str(sb.get("image_style", "default"))).strip().lower()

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
            if not use_vertical:
                return wf_dict
            for node in wf_dict.values():
                if not isinstance(node, dict):
                    continue
                ctype = node.get("class_type", "")
                inp = node.get("inputs", {})
                if ctype in ("EmptyLatentImage", "EmptySD3LatentImage") and isinstance(inp, dict):
                    inp["width"] = 768
                    inp["height"] = 1344
                elif ctype == "Wan22ImageToVideoLatent" and isinstance(inp, dict):
                    inp["width"] = 480
                    inp["height"] = 832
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
                    out_p = proj_dir / sc["image_file"]
                    r = self._run_comfy_prompt(comfy_url, wf, out_p)
                    print(f"[Studio]   -> {'OK' if r.get('ok') else 'ERR'} ({time.perf_counter() - t_sc:.1f}s): {sc['image_file']}", flush=True)
                    results["rendered_images"].append({"scene_id": sc["scene_id"], **r})
                self.comfy_free_vram(comfy_url)

        if "video" in want_stages and comfy_url:
            wf_path = self.workflows_dir / "video_i2v_api.json"
            if not wf_path.exists():
                results["warnings"].append("Missing workflows/video_i2v_api.json.")
            else:
                base_wf = json.loads(wf_path.read_text(encoding="utf-8"))
                total_sc = len(scenes)
                for sc in scenes:
                    if not _check_hw():
                        results["warnings"].append("Paused video stage due to QTESafetyGuard thermal/RAM threshold.")
                        break
                    img_p = proj_dir / sc["image_file"]
                    if not img_p.exists():
                        results["warnings"].append(f"Skipped video scene {sc['scene_id']}: missing keyframe {sc['image_file']}.")
                        continue
                    t_sc = time.perf_counter()
                    print(f"[Studio] Rendering Wan 2.2 video {sc['scene_id']}/{total_sc} ({'9:16' if use_vertical else '16:9'})...", flush=True)
                    uploaded_name = self.upload_image_to_comfy(comfy_url, img_p)
                    wf = _apply_aspect(
                        self._inject_workflow_vars(
                            copy.deepcopy(base_wf),
                            {
                                "PROMPT": sc["motion_prompt"],
                                "NEGATIVE_PROMPT": sc.get("negative_prompt", ""),
                                "INPUT_IMAGE": uploaded_name,
                                "SEED": 2000 + int(sc["scene_id"]),
                                "SECONDS": sc.get("clip_seconds", 6),
                            },
                        )
                    )
                    out_p = proj_dir / sc["clip_file"]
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
