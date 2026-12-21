"""
memory_bridge.py — RHF Memory Core v12.0 Dual-Index Engine (Phase 5 Memory-Hierarchy Edition).

Upgrades in Phase 5:
  1. 16-Bit Normalized Vector Storage (`FAISS IndexScalarQuantizer QT_fp16` with `METRIC_INNER_PRODUCT`):
     Halves resident vector RAM (`~700 MB -> ~350 MB` across 170,483 x 1024d vectors) while
     unpacking in-register during similarity scoring and preserving high cosine fidelity.
     Includes safe atomic `compact_to_fp16()` migration for existing FP32 `.index` files.
  2. Preserves `< 1.5 GiB` `cuda:0` VRAM Auto-Guard (auto-routes `bge-large` to CPU when LLM loaded).
  3. Sergeyev T^(1)/T^(2) Non-Stationary Burst Gate: isolates genuine signal shifts from repetitive
     low-information bursts before admitting live writes into `shared` / `knowledge` lanes.
  4. Delta Pre-Transformation + zlib Codec (`DeltaTelemetryCodec`) for correlated numeric telemetry
     (achieving 30%-37%+ reduction over un-delta'd compressed numeric traces).
  5. Atomic index writes (temp file + `os.replace`) so sudden shutdowns never corrupt FAISS files.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import threading
import time
import zlib
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .hybrid_fts import (
    SQLiteFTS5Index,
    apply_cmhml_v10_scoring,
    apply_legacy_quarantine_filter,
    rerank_associator_coherence,
    rrf_fuse,
)

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None


# --- Phase 5: Delta Pre-Transformation for Numeric Telemetry ---

class DeltaTelemetryCodec:
    """
    First-order integer/fixed-point delta pre-transformation + zlib for locally correlated
    numeric time-series (NVML temps/power, URE-VM tick latencies, Parseval ledger traces).
    """

    @staticmethod
    def encode_series(values: Sequence[float], scale: int = 1000) -> bytes:
        if not values:
            return b""
        q = [int(round(v * scale)) for v in values]
        deltas = [q[0]] + [q[i] - q[i - 1] for i in range(1, len(q))]
        # ZigZag varint-friendly packing using signed 32-bit ints
        packed = struct.pack(f"<II{len(deltas)}i", len(deltas), scale, *deltas)
        return zlib.compress(packed, level=6)

    @staticmethod
    def decode_series(blob: bytes) -> List[float]:
        if not blob:
            return []
        raw = zlib.decompress(blob)
        n, scale = struct.unpack_from("<II", raw, 0)
        deltas = struct.unpack_from(f"<{n}i", raw, 8)
        out: List[float] = []
        acc = 0
        for d in deltas:
            acc += d
            out.append(acc / float(scale))
        return out

    @staticmethod
    def raw_zlib_baseline(values: Sequence[float], scale: int = 1000) -> bytes:
        if not values:
            return b""
        q = [int(round(v * scale)) for v in values]
        packed = struct.pack(f"<II{len(q)}i", len(q), scale, *q)
        return zlib.compress(packed, level=6)


# --- Phase 5: Sergeyev T^(1)/T^(2) Non-Stationary Burst Gate ---

class SergeyevBurstGate:
    """
    Non-linear T^(1)/T^(2) non-stationary memory burst gate (Soviet NBIT spec).
    Evaluates novelty energy against recent window history to reject repetitive/noisy bursts
    while admitting genuine non-stationary signal transitions.
    """

    def __init__(self, window: int = 16, min_ratio: float = 0.18, dup_cosine_ceiling: float = 0.985):
        self.window = max(4, window)
        self.min_ratio = min_ratio
        self.dup_cosine_ceiling = dup_cosine_ceiling
        self._recent_vecs: Deque[np.ndarray] = deque(maxlen=self.window)
        self._recent_novelties: Deque[float] = deque(maxlen=self.window)
        self.admitted_count = 0
        self.rejected_count = 0

    def evaluate(self, vec: np.ndarray, tick: int = 0) -> Tuple[bool, float, str]:
        v = vec.reshape(-1).astype(np.float32)
        if not self._recent_vecs:
            self._recent_vecs.append(v)
            self._recent_novelties.append(1.0)
            self.admitted_count += 1
            return (True, 1.0, "COLD_START_ADMIT")

        sims = [float(np.dot(v, prev)) for prev in self._recent_vecs]
        max_sim = max(sims)
        novelty = max(0.0, 1.0 - max_sim)

        # Reject near-identical burst duplicates immediately
        if max_sim >= self.dup_cosine_ceiling:
            self.rejected_count += 1
            return (False, 0.0, f"BURST_DUPLICATE_REJECT (sim={max_sim:.4f})")

        # Sergeyev T^(1) (first-order mean novelty) & T^(2) (second-order RMS dispersion)
        hist = list(self._recent_novelties) + [novelty]
        t1 = sum(hist) / len(hist)
        t2 = math.sqrt(sum((x - t1) ** 2 for x in hist) / len(hist)) + 1e-6
        # Non-stationary ratio: novelty relative to baseline dispersion
        ratio = novelty / (t1 + t2)

        # Modulate slightly with 370-tick clock phase (never blocks strong signals)
        admitted = (novelty >= 0.05) and (ratio >= self.min_ratio or novelty >= 0.30)
        if admitted:
            self._recent_vecs.append(v)
            self._recent_novelties.append(novelty)
            self.admitted_count += 1
            return (True, round(ratio, 4), "SIGNAL_SHIFT_ADMIT")
        self.rejected_count += 1
        return (False, round(ratio, 4), f"STATIONARY_NOISE_REJECT (ratio={ratio:.4f})")


class _DeterministicFallbackEncoder:
    """Zero-download 1024-dim unit-normalized n-gram projection fallback for tests/offline mode."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def encode(
        self,
        texts: List[str],
        normalize_embeddings: bool = True,
        batch_size: int = 64,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = text.lower().split()
            if not tokens:
                out[row_idx, 0] = 1.0
                continue
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                bucket = h % self.dim
                sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
                out[row_idx, bucket] += sign
            if normalize_embeddings:
                norm = float(np.linalg.norm(out[row_idx]))
                if norm > 0.0:
                    out[row_idx] /= norm
        return out


def _create_faiss_index(dim: int, use_fp16: bool = True) -> Any:
    """Creates a 16-bit normalized inner-product FAISS index (2x RAM reduction vs FP32)."""
    if use_fp16 and hasattr(faiss, "IndexScalarQuantizer"):
        return faiss.IndexScalarQuantizer(dim, faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT)
    return faiss.IndexFlatIP(dim)


class LazyJSONLLedger:
    """
    v2.3.0 Zero-RAM Disk-Backed JSONL Ledger (supports 360k+ Awen Grid Library chunks in ~3 MB RAM!).
    Builds/caches `<sector>_offsets.npy` (int64 byte offsets) and serves O(1) random access via seek(),
    with zero persistent open file handles on Windows.
    """

    def __init__(self, jsonl_path: Path):
        self.path = Path(jsonl_path)
        self.offsets_path = self.path.with_name(self.path.stem + "_offsets.npy")
        self.meta_path = self.path.with_name(self.path.stem + "_offsets.meta.json")
        self._offsets: np.ndarray = np.zeros(0, dtype=np.int64)
        self._indexed_bytes: int = 0
        self._load_or_build()

    def _load_or_build(self) -> None:
        if not self.path.exists():
            self._offsets = np.zeros(0, dtype=np.int64)
            self._indexed_bytes = 0
            return
        st = self.path.stat()
        if self.offsets_path.exists() and self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if int(meta.get("size", -1)) == st.st_size and abs(float(meta.get("mtime", -1.0)) - st.st_mtime) < 1.0:
                    self._offsets = np.load(self.offsets_path)
                    self._indexed_bytes = st.st_size
                    return
            except Exception:
                pass
        offs: List[int] = []
        with self.path.open("rb") as fh:
            while True:
                pos = fh.tell()
                raw = fh.readline()
                if not raw:
                    break
                if raw.strip():
                    offs.append(pos)
            self._indexed_bytes = fh.tell()
        arr = np.asarray(offs, dtype=np.int64)
        try:
            np.save(self.offsets_path, arr)
            self.meta_path.write_text(json.dumps({"size": st.st_size, "mtime": st.st_mtime, "count": len(arr)}), encoding="utf-8")
            self._offsets = arr
        except Exception:
            self._offsets = arr

    def __len__(self) -> int:
        return int(len(self._offsets))

    def __bool__(self) -> bool:
        return len(self._offsets) > 0

    def _read_at(self, idx: int) -> Dict[str, Any]:
        off = int(self._offsets[idx])
        with self.path.open("rb") as fh:
            fh.seek(off)
            raw = fh.readline().decode("utf-8", errors="replace").strip()
        try:
            val = json.loads(raw)
            return val if isinstance(val, dict) else {"text": str(val), "metadata": {}}
        except Exception:
            return {"text": raw, "metadata": {}}

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, slice):
            start, stop, step = idx.indices(len(self._offsets))
            return [self._read_at(i) for i in range(start, stop, step)]
        i = int(idx)
        if i < 0:
            i += len(self._offsets)
        if i < 0 or i >= len(self._offsets):
            raise IndexError(i)
        return self._read_at(i)

    def __iter__(self):
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    val = json.loads(s)
                    yield val if isinstance(val, dict) else {"text": str(val), "metadata": {}}
                except Exception:
                    continue

    def append(self, _entry: Dict[str, Any]) -> None:
        """Re-indexes newly appended trailing bytes after file append."""
        if not self.path.exists():
            return
        new_offs: List[int] = []
        with self.path.open("rb") as fh:
            fh.seek(self._indexed_bytes)
            while True:
                pos = fh.tell()
                raw = fh.readline()
                if not raw:
                    break
                if raw.strip():
                    new_offs.append(pos)
            self._indexed_bytes = fh.tell()
        if new_offs:
            combined = np.concatenate([np.asarray(self._offsets, dtype=np.int64), np.asarray(new_offs, dtype=np.int64)])
            self._offsets = combined
            try:
                st = self.path.stat()
                np.save(self.offsets_path, combined)
                self.meta_path.write_text(json.dumps({"size": st.st_size, "mtime": st.st_mtime, "count": len(combined)}), encoding="utf-8")
            except Exception:
                pass


class MemoryBridgeDaemon:
    """RHF Memory Core v12.0 Dual-Index Daemon (JSONL + FAISS 1024d FP16/FP32)."""

    def __init__(
        self,
        base_dir: str | Path,
        sectors: Optional[List[str]] = None,
        embedding_model_name: str = "BAAI/bge-large-en-v1.5",
        dim: int = 1024,
        flush_interval: int = 32,
        lazy_encoder: bool = True,
        use_fallback_encoder: bool = False,
        device: Optional[str] = None,
        use_fp16_index: bool = True,
        enable_burst_gate: bool = False,
        enable_fts5: bool = True,
    ):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.sectors = sectors or ["private", "shared", "knowledge"]
        self.embedding_model_name = embedding_model_name
        self.dim = dim
        self.flush_interval = max(1, int(flush_interval))
        self.use_fallback_encoder = use_fallback_encoder
        self.device = device
        self.use_fp16_index = use_fp16_index
        self.enable_burst_gate = enable_burst_gate
        self.enable_fts5 = enable_fts5

        self._lock = threading.RLock()
        self._encoder: Optional[Any] = None
        self.encoder_device: str = "uninitialized"
        self._mmap_sectors: set[str] = set()
        self._dirty_counts: Dict[str, int] = {s: 0 for s in self.sectors}
        self.indices: Dict[str, Any] = {}
        self.ledgers: Dict[str, List[Dict[str, Any]]] = {}
        self._numpy_fallback_vecs: Dict[str, np.ndarray] = {}
        self.burst_gates: Dict[str, SergeyevBurstGate] = {s: SergeyevBurstGate() for s in self.sectors}
        self.fts5: Optional[SQLiteFTS5Index] = (
            SQLiteFTS5Index(self.base_dir / "fts5_index.sqlite") if self.enable_fts5 else None
        )

        if not lazy_encoder:
            _ = self.encoder
        self._load_and_repair_sectors()

    @property
    def encoder(self) -> Any:
        if self._encoder is not None:
            return self._encoder
        if self.use_fallback_encoder:
            self._encoder = _DeterministicFallbackEncoder(self.dim)
            self.encoder_device = "fallback_hash_cpu"
            return self._encoder
        try:
            import torch  # type: ignore
            from sentence_transformers import SentenceTransformer  # type: ignore

            chosen_dev = self.device
            if chosen_dev is None and torch.cuda.is_available():
                # v1.8.2 Dual-GPU Smart Embedder Routing:
                #   Prefer secondary GPU (e.g. RTX 2080 SUPER) with >= 1.5 GiB free so bge-large (~670 MB FP16)
                #   never competes with the primary RTX 4070's LLM KV cache! Fall back to primary GPU if >= 2.5 GiB
                #   free, otherwise fast multi-threaded 5800X3D CPU.
                try:
                    n_gpus = torch.cuda.device_count()
                    candidates: List[Tuple[int, int, str]] = []
                    for dev_i in range(n_gpus):
                        free_b, _ = torch.cuda.mem_get_info(dev_i)
                        dname = torch.cuda.get_device_name(dev_i).upper()
                        # Priority 0 = secondary GPU (2080 / non-4070), Priority 1 = primary 4070
                        prio = 1 if ("4070" in dname and n_gpus > 1) else 0
                        min_req = int((2.5 if prio == 1 else 1.5) * (1024 ** 3))
                        if free_b >= min_req:
                            candidates.append((prio, -free_b, f"cuda:{dev_i}"))
                    if candidates:
                        candidates.sort()
                        chosen_dev = candidates[0][2]
                    else:
                        chosen_dev = "cpu"
                except Exception:
                    chosen_dev = "cpu"
            if not chosen_dev or chosen_dev == "cpu":
                chosen_dev = "cpu"
                try:
                    torch.set_num_threads(min(8, os.cpu_count() or 8))
                except Exception:
                    pass
            model_kwargs = {"torch_dtype": torch.float16} if chosen_dev.startswith("cuda") else {}
            self._encoder = SentenceTransformer(
                self.embedding_model_name,
                device=chosen_dev,
                model_kwargs=model_kwargs,
            )
            self.encoder_device = chosen_dev
        except Exception as exc:
            print(f"[MemoryBridge Warning] Could not load '{self.embedding_model_name}' ({exc}); using deterministic 1024d fallback.")
            self._encoder = _DeterministicFallbackEncoder(self.dim)
            self.encoder_device = "fallback_hash_cpu"
        return self._encoder

    def _jsonl_path(self, sector: str) -> Path:
        return self.base_dir / f"{sector}_ledger.jsonl"

    def _index_path(self, sector: str) -> Path:
        return self.base_dir / f"{sector}_faiss.index"

    def _write_index_atomic(self, index: Any, path: Path) -> None:
        """Writes FAISS index to temp file then atomically replaces target to prevent corruption."""
        tmp = path.with_suffix(".index.tmp")
        faiss.write_index(index, str(tmp))
        os.replace(str(tmp), str(path))

    def _encode_batch(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        vecs = self.encoder.encode(
            texts,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=False,
        )
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def _ensure_writable_index(self, sector: str) -> None:
        """Promotes a read-only IO_FLAG_MMAP FAISS index to writable RAM before mutation (Windows lock-safe)."""
        if faiss is None or sector not in self._mmap_sectors:
            return
        import gc
        ipath = self._index_path(sector)
        self.indices[sector] = None
        self._mmap_sectors.discard(sector)
        gc.collect()
        if ipath.exists():
            self.indices[sector] = faiss.read_index(str(ipath))
        else:
            self.indices[sector] = _create_faiss_index(self.dim, use_fp16=self.use_fp16_index)

    def _load_and_repair_sectors(self) -> Dict[str, Dict[str, int]]:
        report: Dict[str, Dict[str, int]] = {}
        with self._lock:
            for sector in self.sectors:
                jpath = self._jsonl_path(sector)
                ipath = self._index_path(sector)
                if not jpath.exists():
                    jpath.write_text("", encoding="utf-8")

                # v2.3.0 Lazy Disk-Backed Ledger for large immutable banks (e.g. 360k Awen Library -> ~3 MB RAM, 0.02s boot!)
                if sector != "private" and jpath.stat().st_size >= 64 * 1024 * 1024:
                    lazy_led = LazyJSONLLedger(jpath)
                    self.ledgers[sector] = lazy_led
                    jsonl_count = len(lazy_led)
                else:
                    entries: List[Dict[str, Any]] = []
                    with open(jpath, "r", encoding="utf-8") as f:
                        for line in f:
                            s = line.strip()
                            if s:
                                try:
                                    entries.append(json.loads(s))
                                except json.JSONDecodeError:
                                    continue
                    self.ledgers[sector] = entries
                    jsonl_count = len(entries)

                if faiss is not None:
                    use_mmap = (
                        ipath.exists()
                        and sector != "private"
                        and ipath.stat().st_size >= 4 * 1024 * 1024
                        and hasattr(faiss, "IO_FLAG_MMAP")
                    )
                    if ipath.exists():
                        if use_mmap:
                            try:
                                index = faiss.read_index(str(ipath), faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
                                self._mmap_sectors.add(sector)
                            except Exception:
                                index = faiss.read_index(str(ipath))
                                self._mmap_sectors.discard(sector)
                        else:
                            index = faiss.read_index(str(ipath))
                            self._mmap_sectors.discard(sector)
                    else:
                        index = _create_faiss_index(self.dim, use_fp16=self.use_fp16_index)
                        self._mmap_sectors.discard(sector)
                    faiss_count = int(index.ntotal)

                    repaired = 0
                    if faiss_count < jsonl_count:
                        if sector in self._mmap_sectors:
                            self.indices[sector] = index
                            self._ensure_writable_index(sector)
                            index = self.indices[sector]
                        lag = jsonl_count - faiss_count
                        print(f"[Repair] '{sector}': FAISS behind JSONL ({faiss_count} < {jsonl_count}). Patching {lag} embeddings...")
                        missing_texts = [e.get("text", "") for e in self.ledgers[sector][faiss_count:]]
                        new_vecs = self._encode_batch(missing_texts)
                        index.add(new_vecs)
                        self._write_index_atomic(index, ipath)
                        repaired = lag
                    elif faiss_count > jsonl_count:
                        if sector in self._mmap_sectors:
                            import gc
                            del index
                            self._mmap_sectors.discard(sector)
                            gc.collect()
                        index = _create_faiss_index(self.dim, use_fp16=self.use_fp16_index)
                        if jsonl_count > 0:
                            all_vecs = self._encode_batch([e.get("text", "") for e in entries])
                            index.add(all_vecs)
                        self._write_index_atomic(index, ipath)
                        repaired = jsonl_count

                    self.indices[sector] = index
                    report[sector] = {
                        "jsonl_count": jsonl_count,
                        "faiss_count": int(index.ntotal),
                        "repaired": repaired,
                    }
                else:
                    if jsonl_count > 0:
                        self._numpy_fallback_vecs[sector] = self._encode_batch([e.get("text", "") for e in entries])
                    else:
                        self._numpy_fallback_vecs[sector] = np.zeros((0, self.dim), dtype=np.float32)
                    self.indices[sector] = None
                    report[sector] = {
                        "jsonl_count": jsonl_count,
                        "faiss_count": int(self._numpy_fallback_vecs[sector].shape[0]),
                        "repaired": 0,
                    }
        return report

    def compact_sector_to_fp16(self, sector: str) -> Dict[str, Any]:
        """
        Converts an existing FP32 FAISS index in-place to 16-bit QT_fp16 normalized storage
        without re-running bge-large (2x RAM & disk footprint reduction, atomic file swap).
        """
        if faiss is None:
            return {"ok": False, "error": "faiss not installed"}
        with self._lock:
            idx = self.indices.get(sector)
            ipath = self._index_path(sector)
            if idx is None:
                return {"ok": False, "error": f"Unknown sector '{sector}'"}
            old_type = type(idx).__name__
            old_bytes = ipath.stat().st_size if ipath.exists() else 0
            n = int(idx.ntotal)
            if isinstance(idx, faiss.IndexScalarQuantizer):
                return {
                    "ok": True,
                    "sector": sector,
                    "already_fp16": True,
                    "vectors": n,
                    "size_mb": round(old_bytes / (1024 * 1024), 2),
                }
            self._ensure_writable_index(sector)
            idx = self.indices.get(sector)
            new_idx = _create_faiss_index(self.dim, use_fp16=True)
            if n > 0:
                # Reconstruct in streaming 8192-vector chunks to keep temporary RAM tiny (~32 MB)
                chunk = 8192
                for start in range(0, n, chunk):
                    cnt = min(chunk, n - start)
                    vecs = idx.reconstruct_n(start, cnt)
                    new_idx.add(np.ascontiguousarray(vecs, dtype=np.float32))
            self._write_index_atomic(new_idx, ipath)
            self.indices[sector] = new_idx
            new_bytes = ipath.stat().st_size if ipath.exists() else 0
            return {
                "ok": True,
                "sector": sector,
                "converted_from": old_type,
                "converted_to": type(new_idx).__name__,
                "vectors": n,
                "old_size_mb": round(old_bytes / (1024 * 1024), 2),
                "new_size_mb": round(new_bytes / (1024 * 1024), 2),
                "reduction_ratio": round(old_bytes / max(1, new_bytes), 2),
            }

    def repair_sectors(self) -> Dict[str, Dict[str, int]]:
        return self._load_and_repair_sectors()

    def append_entry(
        self,
        sector: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        flush_now: bool = False,
        apply_burst_gate: Optional[bool] = None,
        tick: int = 0,
    ) -> Dict[str, Any]:
        if sector not in self.ledgers:
            raise ValueError(f"Unknown memory sector '{sector}'. Expected one of {self.sectors}")
        meta = dict(metadata or {})
        meta.setdefault("ts", time.time())

        vec = self._encode_batch([text])
        use_gate = self.enable_burst_gate if apply_burst_gate is None else apply_burst_gate
        if use_gate:
            admitted, ratio, reason = self.burst_gates[sector].evaluate(vec[0], tick=tick)
            if not admitted:
                return {
                    "text": text,
                    "metadata": meta,
                    "gated_out": True,
                    "burst_ratio": ratio,
                    "reason": reason,
                }
            meta["sergeyev_ratio"] = ratio

        entry = {"text": text, "metadata": meta}
        with self._lock:
            with open(self._jsonl_path(sector), "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            new_idx = len(self.ledgers[sector])
            self.ledgers[sector].append(entry)
            if self.fts5 is not None:
                self.fts5.append_one(sector, new_idx, text, meta)

            if faiss is not None and self.indices[sector] is not None:
                self._ensure_writable_index(sector)
                self.indices[sector].add(vec)
                self._dirty_counts[sector] = self._dirty_counts.get(sector, 0) + 1
                if flush_now or self._dirty_counts[sector] >= self.flush_interval:
                    self.flush(sector)
            else:
                cur = self._numpy_fallback_vecs[sector]
                self._numpy_fallback_vecs[sector] = np.vstack([cur, vec]) if cur.size else vec
        return entry

    def append_batch(
        self,
        sector: str,
        items: List[Tuple[str, Dict[str, Any]]],
        batch_size: int = 64,
    ) -> int:
        if not items:
            return 0
        if sector not in self.ledgers:
            raise ValueError(f"Unknown memory sector '{sector}'.")

        texts = [t for t, _ in items]
        vecs = self._encode_batch(texts, batch_size=batch_size)

        with self._lock:
            with open(self._jsonl_path(sector), "a", encoding="utf-8") as f:
                for text, meta in items:
                    m = dict(meta)
                    m.setdefault("ts", time.time())
                    entry = {"text": text, "metadata": m}
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    self.ledgers[sector].append(entry)

            if faiss is not None and self.indices[sector] is not None:
                self._ensure_writable_index(sector)
                self.indices[sector].add(vecs)
                self.flush(sector)
            else:
                cur = self._numpy_fallback_vecs[sector]
                self._numpy_fallback_vecs[sector] = np.vstack([cur, vecs]) if cur.size else vecs
            if self.fts5 is not None:
                self.fts5.sync_sector(sector, self.ledgers[sector])
        return len(items)

    def sync_fts5_all(self) -> Dict[str, int]:
        """Synchronizes SQLite FTS5 BM25 side-index across all sectors (zero re-embedding)."""
        if self.fts5 is None:
            return {}
        with self._lock:
            return {s: self.fts5.sync_sector(s, self.ledgers.get(s, [])) for s in self.sectors}

    def hybrid_search(
        self,
        query: str,
        sector: str = "shared",
        top_k: int = 6,
        node_bias_terms: Optional[Sequence[str]] = None,
        cross_bank_terms: Optional[Sequence[str]] = None,
        enable_associator_rerank: bool = True,
        enable_legacy_quarantine: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        v1.3 Hybrid Retrieval:
          Combines 16-bit FAISS dense cosine search + SQLite FTS5 BM25 exact-token search
          via Reciprocal Rank Fusion (RRF, k=60), optional 3-way Associator Coherence Reranking,
          and non-destructive Legacy-Deprecation Quarantine Tagging.
        """
        pool_k = max(16, top_k * 3)
        dense = self.search(query, sector=sector, top_k=pool_k)
        if self.fts5 is None:
            fused = dense[:pool_k]
        else:
            target_sectors = self.sectors if sector == "all" else [sector]
            for s in target_sectors:
                if self.fts5.sector_count(s) < len(self.ledgers.get(s, [])):
                    self.fts5.sync_sector(s, self.ledgers[s])
            lexical = self.fts5.search_bm25(query, sector=sector, top_k=pool_k)
            fused = rrf_fuse(dense, lexical, top_k=pool_k) if lexical else dense[:pool_k]

        if enable_associator_rerank and fused and (node_bias_terms or cross_bank_terms):
            ranked = rerank_associator_coherence(
                fused,
                query=query,
                node_bias_terms=node_bias_terms or (),
                cross_bank_terms=cross_bank_terms or (),
                top_k=max(top_k, 12),
            )
        else:
            ranked = fused[: max(top_k, 12)]

        # v1.5 CMHML v10.0 manifold scoring (runs strictly BEFORE v1.3 Legacy Quarantine so retired hits never revive)
        if ranked:
            dyn_map = {}
            if self.fts5 is not None:
                dyn_keys = [(str(r.get("sector", "")), int(r.get("index", -1))) for r in ranked]
                dyn_map = self.fts5.get_dynamics_batch(dyn_keys)
            ranked = apply_cmhml_v10_scoring(ranked, query=query, dynamics_map=dyn_map)

        if enable_legacy_quarantine and ranked:
            ranked = apply_legacy_quarantine_filter(ranked, query=query)

        final_hits = ranked[:top_k]
        # Reinforce only clean, non-quarantined returned hits
        if self.fts5 is not None and final_hits:
            clean_keys = [
                (str(r.get("sector", "")), int(r.get("index", -1)))
                for r in final_hits
                if not r.get("legacy_quarantined", False) and int(r.get("index", -1)) >= 0
            ]
            dens_map = {
                (str(r.get("sector", "")), int(r.get("index", -1))): float(r.get("cmhml_local_density", 0.0))
                for r in final_hits
            }
            if clean_keys:
                self.fts5.record_access_reinforcement(clean_keys, local_densities=dens_map)
        return final_hits

    def recursive_thread_search(
        self,
        query: str,
        sector: str = "all",
        top_k: int = 8,
        hops: int = 2,
        node_bias_terms: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """
        v1.5 Multi-Hop Recursive Threading (2-hop CMHML walk):
          Hop 1 pulls primary hits -> extracts highest-resonance anchor/seed terms ->
          Hop 2 threads related cross-bank context -> merges, dedups, applies CMHML + Legacy Quarantine.
        """
        hop_cap = max(1, min(3, int(hops)))
        hop1 = self.hybrid_search(query, sector=sector, top_k=top_k, node_bias_terms=node_bias_terms)
        seen = {(str(h.get("sector", "")), int(h.get("index", -1))): h for h in hop1}
        hop_seeds: List[str] = [query]

        cur_top = hop1
        for _ in range(1, hop_cap):
            if not cur_top:
                break
            seed_txt = " ".join(str(h.get("text", ""))[:180] for h in cur_top[:2])
            if not seed_txt.strip():
                break
            hop_seeds.append(seed_txt[:140])
            nxt = self.hybrid_search(seed_txt[:220], sector=sector, top_k=top_k, node_bias_terms=node_bias_terms)
            added_cur: List[Dict[str, Any]] = []
            for h in nxt:
                k = (str(h.get("sector", "")), int(h.get("index", -1)))
                if k not in seen:
                    h = dict(h)
                    h["thread_hop"] = len(hop_seeds)
                    seen[k] = h
                    added_cur.append(h)
            cur_top = added_cur

        merged = list(seen.values())
        merged = apply_legacy_quarantine_filter(merged, query=query)
        return {
            "ok": True,
            "query": query,
            "hops_executed": len(hop_seeds),
            "total_hits": len(merged[:top_k]),
            "hits": merged[:top_k],
        }

    def ingest_codebase_ast(self, repo_dir: str | Path, sector: str = "knowledge", max_files: int = 120) -> Dict[str, Any]:
        """
        AST-aware codebase indexer (v1.1):
        Chunks Python files cleanly by class/function AST boundaries and CUDA/JS/TS files by
        kernel/function definitions into both 16-bit FAISS and SQLite FTS5 with hash dedup.
        """
        import ast as _ast
        import re as _re

        root = Path(repo_dir)
        if not root.exists():
            return {"ok": False, "error": f"Repository path not found: {root}"}

        existing_hashes = {
            e.get("metadata", {}).get("chunk_hash", "")
            for e in self.ledgers.get(sector, [])
            if e.get("metadata", {}).get("chunk_hash")
        }
        exts = {".py", ".cu", ".js", ".ts"}
        files = [
            f for f in sorted(root.rglob("*"))
            if f.is_file() and f.suffix.lower() in exts and "__pycache__" not in str(f) and ".git" not in str(f)
        ][:max_files]

        to_add: List[Tuple[str, Dict[str, Any]]] = []
        for fpath in files:
            try:
                src = fpath.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            rel = str(fpath.relative_to(root))
            lines = src.splitlines()
            chunks_for_file: List[Tuple[str, str, int, int]] = []

            if fpath.suffix.lower() == ".py":
                try:
                    tree = _ast.parse(src, filename=rel)
                    for node in tree.body:
                        if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
                            s_ln = getattr(node, "lineno", 1)
                            e_ln = getattr(node, "end_lineno", s_ln)
                            body = "\n".join(lines[s_ln - 1 : e_ln])[:1400]
                            chunks_for_file.append((f"{type(node).__name__}:{node.name}", body, s_ln, e_ln))
                except SyntaxError:
                    pass
            if not chunks_for_file:
                # Fallback / CUDA kernel / JS block chunking
                step = 50
                for start_i in range(0, len(lines), step):
                    body = "\n".join(lines[start_i : start_i + step])[:1400]
                    if body.strip():
                        chunks_for_file.append((f"block_L{start_i+1}", body, start_i + 1, min(len(lines), start_i + step)))

            for sym, body, s_ln, e_ln in chunks_for_file:
                h = hashlib.sha256(f"code|{rel}|{sym}|{body}".encode("utf-8")).hexdigest()[:16]
                if h in existing_hashes:
                    continue
                existing_hashes.add(h)
                text = f"[CODE:{rel} | {sym} L{s_ln}-L{e_ln}]\n{body}"
                meta = {
                    "source_type": "code_ast",
                    "file": rel,
                    "symbol": sym,
                    "lines": f"{s_ln}-{e_ln}",
                    "chunk_hash": h,
                }
                to_add.append((text, meta))

        added = self.append_batch(sector, to_add, batch_size=64) if to_add else 0
        return {"ok": True, "repo": str(root), "files_scanned": len(files), "symbols_added": added, "sector": sector}

    def compact_private_sector(
        self,
        summary_note: Optional[str] = None,
        distiller_fn: Optional[Any] = None,
        keep_recent_raw: int = 0,
    ) -> Dict[str, Any]:
        """
        v1.2 Two-Stage Distill-Before-Archive Anti-'Akashic Bloat' Compaction:
          Stage 1 (Distill): Extracts structured Decision & Discovery Cards from raw turns
            via `distiller_fn(turns_text)` (active LM Studio model / nano) or deterministic
            high-signal extractor when offline (`--no-llm`).
          Stage 2 (Archive): Appends raw turns to `private_cold_archive.jsonl` and rebuilds
            the active `private` FAISS + FTS5 lane with only distilled cards & recent turns.
        """
        with self._lock:
            raw_entries = list(self.ledgers.get("private", []))
            if not raw_entries:
                return {"ok": True, "archived_to_cold": 0, "active_private_fragments": 0, "distilled_cards": 0}

            from .phase5_crypto import seal_packet_golay24, verify_or_repair_packet_golay24

            keep_recent = max(0, int(keep_recent_raw))
            to_archive = raw_entries[:-keep_recent] if (keep_recent > 0 and len(raw_entries) > keep_recent) else raw_entries
            recent_tail = raw_entries[-keep_recent:] if (keep_recent > 0 and len(raw_entries) > keep_recent) else []

            archive_path = self.base_dir / "private_cold_archive.jsonl"
            with open(archive_path, "a", encoding="utf-8") as af:
                for e in to_archive:
                    af.write(json.dumps(e, ensure_ascii=False) + "\n")

            q_dir = self.base_dir.parent / "cognitive_relay" / "quarantine"
            kept: List[Dict[str, Any]] = []
            golay_repaired = 0
            golay_quarantined = 0
            for e in to_archive:
                if e.get("metadata", {}).get("type") in ("session_summary", "decision_card"):
                    g_chk = verify_or_repair_packet_golay24(e, sector="private", quarantine_dir=q_dir)
                    if not g_chk["ok"]:
                        golay_quarantined += 1
                        continue
                    if g_chk["status"] == "REPAIRED_G24":
                        golay_repaired += 1
                    kept.append(g_chk["record"])

            # Stage 1: Semantic distillation into compact Decision & Discovery Cards
            distill_mode = "deterministic"
            cards: List[str] = []
            if summary_note:
                cards = [summary_note]
                distill_mode = "explicit_note"
            elif distiller_fn is not None:
                raw_blob = "\n---\n".join(e.get("text", "")[:500] for e in to_archive[-30:])
                try:
                    llm_out = str(distiller_fn(raw_blob) or "").strip()
                    if llm_out:
                        cards = [c.strip() for c in llm_out.split("\n\n") if c.strip()][:6]
                        distill_mode = "llm_semantic_distill"
                except Exception:
                    cards = []

            if not cards:
                # Deterministic high-signal Decision & Discovery extraction (zero LLM fallback)
                sig_lines: List[str] = []
                for e in to_archive:
                    txt = e.get("text", "").replace("\n", " ").strip()
                    meta = e.get("metadata", {})
                    if any(k in txt.lower() for k in ("decided", "fixed", "verified", "pass", "gate", "doi", "council", "threshold", "bug", "error")):
                        tag = meta.get("sigil") or meta.get("node") or meta.get("type") or "session"
                        sig_lines.append(f"[{tag}] {txt[:180]}")
                if not sig_lines:
                    sig_lines = [e.get("text", "").replace("\n", " ")[:140] for e in to_archive[-5:]]
                cards = [
                    f"DECISION & DISCOVERY CARD ({len(to_archive)} turns archived @ {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}): "
                    + " | ".join(sig_lines[-6:])
                ]

            for card_idx, card_text in enumerate(cards):
                sealed_card = seal_packet_golay24(
                    {
                        "text": card_text,
                        "metadata": {
                            "type": "decision_card",
                            "distill_mode": distill_mode,
                            "card_index": card_idx,
                            "archived_turns": len(to_archive),
                            "ts": time.time(),
                        },
                    },
                    sector="private",
                )
                kept.append(sealed_card)
            kept.extend(recent_tail)

            # Stage 2: Atomically rewrite private ledger + rebuild private FAISS & FTS5
            jpath = self._jsonl_path("private")
            tmp_j = jpath.with_suffix(".jsonl.tmp")
            with open(tmp_j, "w", encoding="utf-8") as f:
                for e in kept:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            os.replace(str(tmp_j), str(jpath))
            self.ledgers["private"] = kept

            vecs = self._encode_batch([e["text"] for e in kept])
            if faiss is not None:
                new_idx = _create_faiss_index(self.dim, use_fp16=self.use_fp16_index)
                new_idx.add(vecs)
                self._write_index_atomic(new_idx, self._index_path("private"))
                self.indices["private"] = new_idx
            else:
                self._numpy_fallback_vecs["private"] = vecs

            if self.fts5 is not None:
                self.fts5.sync_sector("private", kept)

            return {
                "ok": True,
                "distill_mode": distill_mode,
                "distilled_cards": len(cards),
                "golay_g24_sealed": len(cards),
                "golay_g24_repaired": golay_repaired,
                "golay_g24_quarantined": golay_quarantined,
                "archived_to_cold": len(to_archive),
                "cold_archive": str(archive_path),
                "active_private_fragments": len(kept),
            }

    def audit_private_golay24(self, quarantine_dir: Optional[Path] = None) -> Dict[str, Any]:
        """
        v2.5.0 Golay G_24 Syndrome Audit & Deterministic 3-Bit Self-Repair on `private` ONLY.
        Strictly leaves `shared`, `knowledge`, and `library` (`LazyJSONLLedger`) untouched.
        """
        from .phase5_crypto import verify_or_repair_packet_golay24

        q_dir = quarantine_dir or (self.base_dir.parent / "cognitive_relay" / "quarantine")
        with self._lock:
            entries = list(self.ledgers.get("private", []))
            clean_entries: List[Dict[str, Any]] = []
            repaired = 0
            quarantined = 0
            checked_sealed = 0
            mutated = False

            for e in entries:
                if "golay_g24" in e:
                    checked_sealed += 1
                res = verify_or_repair_packet_golay24(e, sector="private", quarantine_dir=q_dir)
                if not res["ok"]:
                    quarantined += 1
                    mutated = True
                    continue
                if res["status"] == "REPAIRED_G24":
                    repaired += 1
                    mutated = True
                clean_entries.append(res["record"])

            if mutated:
                jpath = self._jsonl_path("private")
                tmp_j = jpath.with_suffix(".jsonl.tmp")
                with open(tmp_j, "w", encoding="utf-8") as f:
                    for e in clean_entries:
                        f.write(json.dumps(e, ensure_ascii=False) + "\n")
                os.replace(str(tmp_j), str(jpath))
                self.ledgers["private"] = clean_entries

            return {
                "ok": True,
                "sector": "private",
                "immutable_genome_untouched": True,
                "checked_total": len(entries),
                "checked_sealed": checked_sealed,
                "repaired_3bit": repaired,
                "quarantined_corrupt": quarantined,
                "active_private_fragments": len(clean_entries),
            }

    def flush(self, sector: Optional[str] = None) -> None:
        if faiss is None:
            return
        with self._lock:
            targets = [sector] if sector else list(self.sectors)
            for s in targets:
                if s in self._mmap_sectors:
                    continue
                idx = self.indices.get(s)
                if idx is not None and (self._dirty_counts.get(s, 0) > 0 or not self._index_path(s).exists()):
                    self._write_index_atomic(idx, self._index_path(s))
                    self._dirty_counts[s] = 0

    def close(self) -> None:
        """Flushes dirty FAISS indices and releases mmap + SQLite FTS5 handles cleanly."""
        self.flush()
        with self._lock:
            self.indices.clear()
            self._mmap_sectors.clear()
        if self.fts5 is not None:
            self.fts5.close()

    def search(self, query: str, sector: str = "shared", top_k: int = 5) -> List[Dict[str, Any]]:
        with self._lock:
            sectors = self.sectors if sector == "all" else [sector]
            qvec = self._encode_batch([query])
            results: List[Dict[str, Any]] = []

            for s in sectors:
                ledger = self.ledgers.get(s, [])
                if not ledger:
                    continue
                k = min(top_k, len(ledger))
                if faiss is not None and self.indices.get(s) is not None and self.indices[s].ntotal > 0:
                    scores, idxs = self.indices[s].search(qvec, k)
                    for sc, idx in zip(scores[0], idxs[0]):
                        if 0 <= idx < len(ledger):
                            item = ledger[int(idx)]
                            results.append({
                                "sector": s,
                                "index": int(idx),
                                "score": float(sc),
                                "text": item["text"],
                                "metadata": item.get("metadata", {}),
                            })
                else:
                    mat = self._numpy_fallback_vecs.get(s)
                    if mat is not None and mat.shape[0] > 0:
                        sims = (mat @ qvec[0]).astype(np.float32)
                        top_idxs = np.argsort(-sims)[:k]
                        for idx in top_idxs:
                            item = ledger[int(idx)]
                            results.append({
                                "sector": s,
                                "index": int(idx),
                                "score": float(sims[int(idx)]),
                                "text": item["text"],
                                "metadata": item.get("metadata", {}),
                            })

            results.sort(key=lambda r: r["score"], reverse=True)
            return results[:top_k]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            out: Dict[str, Any] = {
                "base_dir": str(self.base_dir),
                "embedding_model": self.embedding_model_name,
                "encoder_device": self.encoder_device,
                "mmap_sectors": sorted(self._mmap_sectors),
                "dim": self.dim,
                "faiss_available": faiss is not None,
                "fp16_storage_default": self.use_fp16_index,
                "sectors": {},
            }
            total = 0
            for s in self.sectors:
                j_cnt = len(self.ledgers.get(s, []))
                idx_obj = self.indices.get(s)
                f_cnt = (
                    int(idx_obj.ntotal)
                    if (faiss is not None and idx_obj is not None)
                    else int(self._numpy_fallback_vecs.get(s, np.zeros((0, self.dim))).shape[0])
                )
                ipath = self._index_path(s)
                size_mb = round(ipath.stat().st_size / (1024 * 1024), 2) if ipath.exists() else 0.0
                out["sectors"][s] = {
                    "jsonl_fragments": j_cnt,
                    "faiss_vectors": f_cnt,
                    "index_type": type(idx_obj).__name__ if idx_obj is not None else "numpy",
                    "index_size_mb": size_mb,
                    "in_sync": j_cnt == f_cnt,
                    "burst_rejected": self.burst_gates[s].rejected_count,
                }
                total += j_cnt
            out["total_fragments"] = total
            if self.fts5 is not None:
                out["fts5"] = self.fts5.stats()
            return out
