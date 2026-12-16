"""
stego_engine.py — v1.7 Sovereign Air-Gapped Steganography & LSB Forensics Engine.

Pure-Python PNG & 16-bit PCM WAV LSB embedding/extraction inspired by StealthStream-Stegro,
upgraded with the harness's verified RFC 8439 ChaCha20-Poly1305 AEAD + Extended Binary
Golay G_24 `(24,12,8)` 3-bit FEC (`phase5_crypto.py`).

Security boundaries:
  - ALL file reads/writes are strictly confined to `sandbox_workspace/` via Gate S4
    `resolve_safe_path()` (zero traversal or symlink escape).
  - Tampered carrier pixels/samples or wrong passphrases fail closed on Poly1305 MAC check.
  - Read-only `detect_lsb_stego()` computes LSB bit-plane entropy, 0/1 balance, and
    Pair-of-Values (PoV) chi-square anomaly statistics for defensive forensics.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .phase5_crypto import ChaCha20ARXChannel, golay24_decode_bytes, golay24_encode_bytes
from .sandbox import resolve_safe_path

try:
    from PIL import Image  # type: ignore
except ImportError:
    Image = None

STEGO_MAGIC = b"STG7"
STEGO_AAD = b"LUMOS-STEGO-V17"
FLAG_GOLAY = 0x01


def _derive_key(passphrase: str) -> bytes:
    """Derives a 256-bit RFC 8439 ChaCha20 key via PBKDF2-HMAC-SHA256."""
    return hashlib.pbkdf2_hmac(
        "sha256",
        passphrase.encode("utf-8"),
        b"AwenGrid-Lumos-Stego-v1.7-Salt",
        100_000,
        dklen=32,
    )


def _bytes_to_bits(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    return np.unpackbits(arr)


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    pad = (-len(bits)) % 8
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    return bytes(np.packbits(bits.astype(np.uint8)).tobytes())


class SovereignStegoEngine:
    """Air-gapped PNG/WAV LSB steganography + ChaCha20-Poly1305 + Golay G_24 + LSB forensics."""

    def __init__(self, sandbox_root: str | Path):
        self.sandbox_root = Path(sandbox_root).resolve()
        self.sandbox_root.mkdir(parents=True, exist_ok=True)

    def _safe(self, rel_path: str) -> Path:
        raw = str(rel_path or "").strip()
        if not raw or "\x00" in raw:
            raise PermissionError("Invalid stego path.")
        cand = Path(raw)
        full = cand if cand.is_absolute() else (self.sandbox_root / cand)
        return resolve_safe_path(full, [self.sandbox_root])

    def _pack_payload(self, plaintext: bytes, passphrase: str, use_golay: bool = True) -> bytes:
        chan = ChaCha20ARXChannel(_derive_key(passphrase))
        packet = chan.seal(plaintext, aad=STEGO_AAD, with_mra_golay=False)
        body = json.dumps(packet, separators=(",", ":")).encode("utf-8")
        flags = FLAG_GOLAY if use_golay else 0
        encoded_body = golay24_encode_bytes(body) if use_golay else body
        # Header: magic(4) + flags(1) + raw_body_len(4) + encoded_len(4)
        header = STEGO_MAGIC + struct.pack(">BII", flags, len(body), len(encoded_body))
        return header + encoded_body

    def _unpack_payload(self, frame: bytes, passphrase: str) -> Tuple[bytes, Dict[str, Any]]:
        if len(frame) < 13 or frame[:4] != STEGO_MAGIC:
            raise ValueError("No valid STG7 stego header found in carrier.")
        flags, raw_len, enc_len = struct.unpack(">BII", frame[4:13])
        if enc_len > len(frame) - 13 or raw_len < 16:
            raise ValueError("Corrupted STG7 frame lengths.")
        enc_body = frame[13 : 13 + enc_len]
        golay_corrected = 0
        if flags & FLAG_GOLAY:
            body, golay_corrected, ok_fec = golay24_decode_bytes(enc_body)
            if not ok_fec:
                raise ValueError("Golay G_24 uncorrectable block error (>3 bit flips).")
            body = body[:raw_len]
        else:
            body = enc_body[:raw_len]
        packet = json.loads(body.decode("utf-8"))
        chan = ChaCha20ARXChannel(_derive_key(passphrase))
        pt = chan.open(packet, expected_aad=STEGO_AAD)
        return pt, {"golay_enabled": bool(flags & FLAG_GOLAY), "golay_bits_corrected": golay_corrected}

    def hide_in_media(
        self,
        cover_rel: str,
        output_rel: str,
        message: str,
        passphrase: str,
        use_golay: bool = True,
    ) -> Dict[str, Any]:
        """Encrypts `message` with ChaCha20-Poly1305 (+ optional Golay G_24) and embeds in PNG or WAV LSBs."""
        if not passphrase:
            return {"ok": False, "error": "Passphrase is required for sovereign stego embedding."}
        src = self._safe(cover_rel)
        dst = self._safe(output_rel)
        if not src.exists():
            return {"ok": False, "error": f"Cover file not found inside sandbox_workspace: {cover_rel}"}

        frame = self._pack_payload(message.encode("utf-8"), passphrase, use_golay=use_golay)
        bits = _bytes_to_bits(frame)
        ext = src.suffix.lower()

        if ext == ".png":
            if Image is None:
                return {"ok": False, "error": "Pillow (PIL) is required for PNG steganography."}
            img = Image.open(src).convert("RGB")
            arr = np.array(img, dtype=np.uint8)
            flat = arr.reshape(-1)
            if len(bits) > flat.size:
                return {"ok": False, "error": f"Payload ({len(bits)} bits) exceeds PNG capacity ({flat.size} bits)."}
            flat[: len(bits)] = (flat[: len(bits)] & np.uint8(0xFE)) | bits
            out_img = Image.fromarray(flat.reshape(arr.shape), mode="RGB")
            dst.parent.mkdir(parents=True, exist_ok=True)
            out_img.save(dst, format="PNG")
            return {
                "ok": True,
                "carrier": "png",
                "output_path": str(dst.relative_to(self.sandbox_root)).replace("\\", "/"),
                "payload_bytes": len(message.encode("utf-8")),
                "frame_bytes": len(frame),
                "bits_embedded": int(len(bits)),
                "capacity_bits": int(flat.size),
                "utilization_pct": round(100.0 * len(bits) / flat.size, 3),
                "cipher": "RFC-8439 ChaCha20-Poly1305",
                "golay_g24": use_golay,
            }

        if ext == ".wav":
            with wave.open(str(src), "rb") as wf:
                params = wf.getparams()
                if params.sampwidth != 2:
                    return {"ok": False, "error": "Only 16-bit PCM WAV carriers are supported."}
                raw_samples = wf.readframes(params.nframes)
            samples = np.frombuffer(raw_samples, dtype=np.int16).copy()
            if len(bits) > samples.size:
                return {"ok": False, "error": f"Payload ({len(bits)} bits) exceeds WAV capacity ({samples.size} bits)."}
            u_samples = samples.view(np.uint16)
            u_samples[: len(bits)] = (u_samples[: len(bits)] & np.uint16(0xFFFE)) | bits.astype(np.uint16)
            dst.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(dst), "wb") as out_wf:
                out_wf.setparams(params)
                out_wf.writeframes(u_samples.view(np.int16).tobytes())
            return {
                "ok": True,
                "carrier": "wav",
                "output_path": str(dst.relative_to(self.sandbox_root)).replace("\\", "/"),
                "payload_bytes": len(message.encode("utf-8")),
                "frame_bytes": len(frame),
                "bits_embedded": int(len(bits)),
                "capacity_bits": int(samples.size),
                "utilization_pct": round(100.0 * len(bits) / samples.size, 3),
                "cipher": "RFC-8439 ChaCha20-Poly1305",
                "golay_g24": use_golay,
            }

        return {"ok": False, "error": f"Unsupported carrier format {ext!r}. Use .png or .wav."}

    def extract_from_media(self, stego_rel: str, passphrase: str) -> Dict[str, Any]:
        """Extracts and Poly1305-authenticates a hidden STG7 payload from a PNG or WAV carrier."""
        src = self._safe(stego_rel)
        if not src.exists():
            return {"ok": False, "error": f"File not found inside sandbox_workspace: {stego_rel}"}
        ext = src.suffix.lower()

        if ext == ".png":
            if Image is None:
                return {"ok": False, "error": "Pillow (PIL) is required for PNG steganography."}
            arr = np.array(Image.open(src).convert("RGB"), dtype=np.uint8).reshape(-1)
            lsb = (arr & np.uint8(1)).astype(np.uint8)
        elif ext == ".wav":
            with wave.open(str(src), "rb") as wf:
                if wf.getsampwidth() != 2:
                    return {"ok": False, "error": "Only 16-bit PCM WAV carriers are supported."}
                samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.uint16)
            lsb = (samples & np.uint16(1)).astype(np.uint8)
        else:
            return {"ok": False, "error": f"Unsupported carrier format {ext!r}. Use .png or .wav."}

        if lsb.size < 13 * 8:
            return {"ok": False, "error": "Carrier too small for STG7 header."}
        header_bytes = _bits_to_bytes(lsb[: 13 * 8])
        if header_bytes[:4] != STEGO_MAGIC:
            return {"ok": False, "error": "No valid STG7 stego header detected."}
        _flags, _raw_len, enc_len = struct.unpack(">BII", header_bytes[4:13])
        total_bytes = 13 + enc_len
        if total_bytes * 8 > lsb.size:
            return {"ok": False, "error": "Truncated or invalid STG7 payload length."}
        frame = _bits_to_bytes(lsb[: total_bytes * 8])
        try:
            pt, meta = self._unpack_payload(frame, passphrase)
        except Exception as exc:
            return {"ok": False, "error": f"Authentication/decryption failed (wrong passphrase or tampered carrier): {exc}"}
        return {
            "ok": True,
            "carrier": ext.lstrip("."),
            "message": pt.decode("utf-8", errors="replace"),
            "payload_bytes": len(pt),
            **meta,
        }

    def detect_lsb_stego(self, target_rel: str) -> Dict[str, Any]:
        """Read-only forensic LSB analyzer: bit-plane entropy, 0/1 ratio, PoV chi-square & header check."""
        src = self._safe(target_rel)
        if not src.exists():
            return {"ok": False, "error": f"File not found inside sandbox_workspace: {target_rel}"}
        ext = src.suffix.lower()

        if ext == ".png":
            if Image is None:
                return {"ok": False, "error": "Pillow (PIL) is required."}
            arr = np.array(Image.open(src).convert("RGB"), dtype=np.uint8).reshape(-1)
            lsb = (arr & np.uint8(1)).astype(np.uint8)
            hist = np.bincount(arr, minlength=256).astype(np.float64)
        elif ext == ".wav":
            with wave.open(str(src), "rb") as wf:
                if wf.getsampwidth() != 2:
                    return {"ok": False, "error": "Only 16-bit PCM WAV files supported."}
                samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.uint16)
            lsb = (samples & np.uint16(1)).astype(np.uint8)
            hist = np.bincount((samples & np.uint16(0xFF)).astype(np.uint8), minlength=256).astype(np.float64)
        else:
            return {"ok": False, "error": f"Unsupported format {ext!r}. Use .png or .wav."}

        p1 = float(np.mean(lsb)) if lsb.size else 0.0
        p0 = 1.0 - p1
        entropy = 0.0
        for p in (p0, p1):
            if p > 0:
                entropy -= p * math.log2(p)

        # Pair-of-Values (PoV) chi-square statistic on adjacent even/odd bins (2k, 2k+1)
        even = hist[0::2]
        odd = hist[1::2]
        expected = 0.5 * (even + odd)
        mask = expected >= 5.0
        if np.any(mask):
            chi2_stat = float(np.sum(((even[mask] - expected[mask]) ** 2) / expected[mask]))
            dof = int(np.sum(mask))
            chi2_reduced = chi2_stat / max(1, dof)
        else:
            chi2_stat = 0.0
            dof = 0
            chi2_reduced = 0.0

        has_stg7 = lsb.size >= 32 and _bits_to_bytes(lsb[:32]) == STEGO_MAGIC
        return {
            "ok": True,
            "file": str(src.relative_to(self.sandbox_root)).replace("\\", "/"),
            "carrier": ext.lstrip("."),
            "total_lsb_bits": int(lsb.size),
            "lsb_ones_ratio": round(p1, 5),
            "lsb_shannon_entropy": round(entropy, 5),
            "pov_chi2_stat": round(chi2_stat, 4),
            "pov_chi2_reduced": round(chi2_reduced, 4),
            "pov_dof": dof,
            "stg7_header_detected": bool(has_stg7),
            "assessment": (
                "KNOWN_STG7_PAYLOAD"
                if has_stg7
                else ("HIGH_LSB_ENTROPY_SUSPECT" if entropy > 0.995 and chi2_reduced < 1.2 and dof > 10 else "NORMAL_OR_LOW_EMBED")
            ),
        }
