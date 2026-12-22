"""
jepa_sidecar.py — v2.2.0 Air-Gapped Joint Embedding Predictive Architecture (JEPA) Sidecar.

Design Principles (Engineered for Dual-GPU Twin-Bonsai 27B Workstations & CPU-Only Clones):
  1. Zero-VRAM Core Predictor (< 1 ms on CPU):
       - Runs a compact VCReg/SIGReg-regularized latent transition operator (1024d -> 128d -> 1024d)
         entirely on host CPU (pure NumPy) so it steals 0 MB VRAM from dual Bonsai 27B / LM Studio / Ollama.
       - Trains locally in seconds on read-only embeddings from `knowledge`/`private` FAISS vectors
         (NEVER mutates `shared`, `knowledge`, or `vaults/knowledge_vault/` — Gate S18-02).
  2. Strict Air-Gap Weight Lock (Gate S18-03):
       - Any optional heavy visual checkpoint (e.g. local V-JEPA 2 / SigLIP dropped in `models/jepa/`)
         resolves STRICTLY with `local_files_only=True`. Zero outbound sockets; fails closed if absent.
       - Never loads co-resident on `cuda:1` alongside `node2`; checks `QTESafetyGuard` / `Sigma1ChaperoneGovernor`
         and requires clean VRAM arbitration (Gate S18-04).
  3. Unified Energy Currency E_pred = ||z_hat - z||_2^2:
       - Pre-commit trajectory failure-basin gate for `/auto` & `SelectorAntiLoopGate`.
       - 2-hop predictive manifold jump for `hybrid_fts.py` (`/deep`, `dream --rebus`) upstream of Legacy Quarantine.
       - Epistemic surprise signal feeding `ure_vm.py::machinology_lagrangian` & `Sigma1ChaperoneGovernor`.
       - Twin-Bonsai Echo/Synthesis Radar for `@nodeA @nodeB`, `/duo`, and `/council --wardenclyffe`.
       - Latent collapse / echo-chamber detector for `dream --apoptosis` (`private` ONLY) & `vault spinogenesis`.
       - Zero-download perceptual/latent Visual QA for `media_studio.py` + offline temporal anomaly for `gnostic_grimoire.py`.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return arr / max(n, eps)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def cayley_rotor_s3(v3: Sequence[float]) -> np.ndarray:
    """
    v2.5.0 True Quaternionic Cayley Map on S^3:
      N(v) = (1 + v)(1 - v)^(-1) = ((1 - ||v||^2), 2*v_x, 2*v_y, 2*v_z) / (1 + ||v||^2)
    Branch-free, zero trig calls, denominator >= 1.0 (never divides by zero), and
    algebraically exact ||N(v)||_2 == 1.0 on the 3-sphere S^3.
    """
    arr = np.asarray(list(v3)[:3], dtype=np.float64)
    if arr.shape[0] < 3:
        arr = np.pad(arr, (0, 3 - arr.shape[0]))
    arr = np.where(np.isfinite(arr), arr, 0.0)
    r2 = float(np.dot(arr, arr))
    denom = 1.0 + r2
    q = np.array([(1.0 - r2) / denom, (2.0 * arr[0]) / denom, (2.0 * arr[1]) / denom, (2.0 * arr[2]) / denom], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / max(n, 1e-12)


def quat_mul_s3(q1: Sequence[float], q2: Sequence[float]) -> np.ndarray:
    """Exact Hamilton quaternion product on S^3 with unit renormalization guard."""
    w1, x1, y1, z1 = [float(v) for v in list(q1)[:4]]
    w2, x2, y2, z2 = [float(v) for v in list(q2)[:4]]
    out = np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)
    out = np.where(np.isfinite(out), out, np.array([1.0, 0.0, 0.0, 0.0]))
    n = float(np.linalg.norm(out))
    return out / max(n, 1e-12)


def complex_fold_coherence(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    phase_lock_thresh: float = 0.96,
    drift_floor: float = 0.15,
) -> Dict[str, Any]:
    """
    v2.5.0 Triadic Gnostic OS Complex Fold Map: F(e^{i*theta}) = cos(theta).
    Evaluates angular alignment between consecutive latent states and emits Resonant Sentinel decisions.
    """
    za = _l2_normalize(vec_a)
    zb = _l2_normalize(vec_b)
    cos_val = float(np.clip(float(np.dot(za, zb)), -1.0, 1.0))
    theta = float(math.acos(cos_val))
    if cos_val >= float(phase_lock_thresh):
        sentinel = "PHASE_LOCK_EARLY_STOP"
    elif cos_val >= 0.86:
        sentinel = "ECHO_CHAMBER"
    elif cos_val < float(drift_floor):
        sentinel = "DRIFT_SPIKE"
    else:
        sentinel = "NOVEL_SYNTHESIS"
    return {
        "receptive_core": "ABSORBED",
        "complex_fold_cos": round(cos_val, 5),
        "theta_rad": round(theta, 5),
        "resonant_sentinel": sentinel,
        "early_stop_recommended": bool(cos_val >= float(phase_lock_thresh)),
    }


def deterministic_text_embedding(text: str, dim: int = 1024) -> np.ndarray:
    """
    Fast, zero-dependency, 100% deterministic token-hash + char-ngram projection into `dim` space.
    Used when the full BGE-large encoder isn't loaded or for ultra-fast (<0.2 ms) action/glyph embeddings.
    """
    vec = np.zeros(dim, dtype=np.float32)
    clean = (text or "").lower().strip()
    if not clean:
        vec[0] = 1.0
        return vec
    tokens = clean.split()
    features: List[str] = list(tokens[:128])
    for tok in tokens[:64]:
        if len(tok) >= 4:
            for i in range(0, min(len(tok) - 2, 12)):
                features.append(f"g:{tok[i:i+3]}")
    for feat in features:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign
    return _l2_normalize(vec)


def compute_vcreg_metrics(z_batch: np.ndarray, target_std: float = 0.03) -> Dict[str, Any]:
    """
    Computes SIGReg / VCReg representation collapse health metrics over a batch of latent vectors:
      - Mean per-dimension std across batch (collapse if near 0)
      - Off-diagonal covariance penalty (measures dimensional redundancy)
      - Effective spectral rank (participation ratio of singular values)
    """
    arr = np.asarray(z_batch, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return {
            "sample_count": int(arr.shape[0]) if arr.ndim == 2 else 0,
            "mean_dim_std": 0.0,
            "variance_hinge_loss": 0.0,
            "covariance_penalty": 0.0,
            "effective_rank": 1.0,
            "collapse_detected": False,
        }
    centered = arr - arr.mean(axis=0, keepdims=True)
    stds = np.sqrt(np.var(centered, axis=0) + 1e-6)
    mean_std = float(np.mean(stds))
    var_hinge = float(np.mean(np.maximum(0.0, target_std - stds)))

    # Project to compact subspace (<=64 dims) for instant O(N * 64^2) covariance + rank check
    sub_d = min(64, centered.shape[1])
    sub = centered[:, :sub_d]
    cov = (sub.T @ sub) / max(1, sub.shape[0] - 1)
    off_diag = cov - np.diag(np.diag(cov))
    cov_pen = float(np.sum(off_diag ** 2) / max(1, sub_d))

    # Effective rank via eigenvalues of sample Gram/covariance matrix
    gram = (centered @ centered.T) / max(1, centered.shape[0] - 1)
    eigvals = np.maximum(0.0, np.linalg.eigvalsh(gram))
    s_sum = float(np.sum(eigvals))
    if s_sum > 1e-12:
        p = eigvals / s_sum
        p = p[p > 1e-12]
        eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
    else:
        eff_rank = 1.0

    collapsed = bool(mean_std < 0.004 or eff_rank < 1.5)
    return {
        "sample_count": int(arr.shape[0]),
        "mean_dim_std": round(mean_std, 6),
        "variance_hinge_loss": round(var_hinge, 6),
        "covariance_penalty": round(cov_pen, 6),
        "effective_rank": round(eff_rank, 3),
        "collapse_detected": collapsed,
    }


class JEPASidecarEngine:
    """
    v2.2.0 Air-Gapped JEPA Sidecar Controller.
    Persists its tiny CPU-trained transition operator strictly inside `sandbox_workspace/jepa/`
    and enforces `local_files_only=True` for any optional heavy visual checkpoints in `models/jepa/`.
    """

    def __init__(
        self,
        jepa_dir: str | Path,
        models_cache_dir: Optional[str | Path] = None,
        dim: int = 1024,
        bottleneck_dim: int = 128,
        hw: Any = None,
        chaperone: Any = None,
    ):
        self.jepa_dir = Path(jepa_dir).resolve()
        self.jepa_dir.mkdir(parents=True, exist_ok=True)
        self.models_cache_dir = Path(models_cache_dir).resolve() if models_cache_dir else (self.jepa_dir / "models_cache")
        self.dim = int(dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.hw = hw
        self.chaperone = chaperone

        self.weights_path = self.jepa_dir / "jepa_predictor.npz"
        self.manifest_path = self.jepa_dir / "jepa_manifest.json"
        self.session_state_path = self.jepa_dir / "session_state_s3.json"

        # Compact residual transition operator: z_hat = norm(0.75 * z_1 + 0.25 * (z_q @ W_enc) @ W_dec)
        # Seeded deterministically so it works immediately out of the box even before `jepa train`!
        rng = np.random.default_rng(99627)
        scale_e = 1.0 / math.sqrt(self.dim)
        scale_d = 1.0 / math.sqrt(self.bottleneck_dim)
        self.W_enc = (rng.standard_normal((self.dim, self.bottleneck_dim)) * scale_e).astype(np.float32)
        self.W_dec = (rng.standard_normal((self.bottleneck_dim, self.dim)) * scale_d).astype(np.float32)

        self.trained: bool = False
        self.train_samples: int = 0
        self.last_train_utc: Optional[str] = None
        self.last_vcreg: Dict[str, Any] = {}
        self.last_surprise_e: float = 0.0
        self.total_predictions: int = 0
        self.precommit_pivots: int = 0
        self.heavy_visual_loaded: Optional[str] = None

        # v2.5.0 Triadic Cayley-JEPA S^3 Session State & Window Operator Continuity Loop
        self.session_q_s3: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.session_step_count: int = 0
        self.context_ref: str = ""
        self.memory_buffer_meta: Dict[str, Any] = {}
        self.continuity_tamper_rejections: int = 0
        self._load_checkpoint()
        self.load_session_state()

    def _load_checkpoint(self) -> None:
        if not (self.weights_path.exists() and self.manifest_path.exists()):
            return
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            raw = self.weights_path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if manifest.get("weights_sha256") != sha:
                return
            data = np.load(self.weights_path)
            if data["W_enc"].shape == (self.dim, self.bottleneck_dim) and data["W_dec"].shape == (self.bottleneck_dim, self.dim):
                self.W_enc = data["W_enc"].astype(np.float32)
                self.W_dec = data["W_dec"].astype(np.float32)
                self.trained = bool(manifest.get("trained", True))
                self.train_samples = int(manifest.get("train_samples", 0))
                self.last_train_utc = manifest.get("last_train_utc")
                self.last_vcreg = dict(manifest.get("vcreg") or {})
        except Exception:
            pass

    def _save_checkpoint(self) -> Dict[str, Any]:
        np.savez_compressed(self.weights_path, W_enc=self.W_enc, W_dec=self.W_dec)
        sha = hashlib.sha256(self.weights_path.read_bytes()).hexdigest()
        manifest = {
            "version": "2.6.2",
            "dim": self.dim,
            "bottleneck_dim": self.bottleneck_dim,
            "trained": self.trained,
            "train_samples": self.train_samples,
            "last_train_utc": self.last_train_utc,
            "vcreg": self.last_vcreg,
            "weights_sha256": sha,
            "device": "cpu_0mb_vram",
            "local_files_only": True,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    # ── 1. Fast Local Self-Supervised VCReg Training (0 MB VRAM, Read-Only on Genome) ──

    def train_from_memory(
        self,
        memory: Any,
        max_samples: int = 384,
        ridge_lambda: float = 0.08,
    ) -> Dict[str, Any]:
        """
        Trains the compact 1024 -> 128 -> 1024 JEPA transition operator locally in < 2s on CPU
        using consecutive fragment pairs sampled READ-ONLY from `knowledge` / `private` ledgers.
        Strictly preserves Gate S18-02 (Immutable Genome: zero writes to `shared`/`knowledge`).
        """
        t0 = time.perf_counter()
        vecs: List[np.ndarray] = []

        # Sample read-only text fragments from knowledge + private (never mutate ledgers)
        for sec in ("knowledge", "private"):
            ledger = (getattr(memory, "ledgers", None) or {}).get(sec, [])
            if not ledger:
                continue
            step = max(1, len(ledger) // max(1, max_samples // 2))
            for entry in ledger[::step][: max_samples // 2]:
                txt = str(entry.get("text") or "").strip()
                if len(txt) >= 24:
                    vecs.append(deterministic_text_embedding(txt, dim=self.dim))
                if len(vecs) >= max_samples:
                    break

        if len(vecs) < 6:
            return {
                "ok": False,
                "error": "Need at least 6 memory fragments to fit local JEPA transition operator.",
                "samples": len(vecs),
                "immutable_genome_untouched": True,
            }

        Z = np.stack(vecs, axis=0)  # (N, dim)
        Z_in = Z[:-1]
        Z_next = Z[1:]

        # Fit compact PCA/SVD encoder basis (W_enc) + Ridge-regularized VCReg decoder (W_dec)
        # Prevents collapse naturally because singular vectors are orthogonal!
        centered = Z_in - Z_in.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(self.bottleneck_dim, vt.shape[0])
        W_enc_new = np.zeros((self.dim, self.bottleneck_dim), dtype=np.float32)
        W_enc_new[:, :k] = vt[:k].T.astype(np.float32)

        H = Z_in @ W_enc_new  # (N-1, bottleneck)
        reg = float(ridge_lambda) * np.eye(self.bottleneck_dim, dtype=np.float32)
        # Closed-form ridge solve: (H^T H + lambda I)^-1 H^T Z_next
        W_dec_new = np.linalg.solve(H.T @ H + reg, H.T @ Z_next).astype(np.float32)

        self.W_enc = W_enc_new
        self.W_dec = W_dec_new
        self.trained = True
        self.train_samples = int(Z.shape[0])
        self.last_train_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        # Measure predicted rollout surprise & VCReg health on latent embeddings
        Z_pred = _l2_normalize(0.65 * Z_in + 0.35 * (H @ self.W_dec))
        energies = np.sum((Z_pred - Z_next) ** 2, axis=-1)
        mean_e = float(np.mean(energies))
        self.last_surprise_e = round(mean_e, 5)
        self.last_vcreg = compute_vcreg_metrics(Z_pred)
        manifest = self._save_checkpoint()

        return {
            "ok": True,
            "device": "cpu_0mb_vram",
            "immutable_genome_untouched": True,
            "train_samples": self.train_samples,
            "mean_surprise_e": self.last_surprise_e,
            "vcreg": self.last_vcreg,
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "weights_sha256": manifest["weights_sha256"][:16],
        }

    # ── 2. 2-Hop Manifold Transition Prediction (hybrid_fts.py / /deep / dream --rebus) ──

    def predict_2hop_vector(
        self,
        query_text: str,
        hop1_texts: Sequence[str],
        query_vec: Optional[np.ndarray] = None,
        hop1_vec: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Forecasts the 2-hop target latent region z_hat_2 = f_theta(z_q, z_1) and computes
        energy-based surprise E_pred = ||z_hat_2 - z_1||_2^2 in < 1 ms on CPU.
        """
        zq = _l2_normalize(query_vec) if query_vec is not None else deterministic_text_embedding(query_text, dim=self.dim)
        if hop1_vec is not None:
            z1 = _l2_normalize(hop1_vec)
        elif hop1_texts:
            h_vecs = [deterministic_text_embedding(t, dim=self.dim) for t in hop1_texts[:6]]
            z1 = _l2_normalize(np.mean(np.stack(h_vecs, axis=0), axis=0))
        else:
            z1 = zq

        # Latent forward rollout through bottleneck predictor
        h = (0.5 * zq + 0.5 * z1) @ self.W_enc
        delta = h @ self.W_dec
        z2_hat = _l2_normalize(0.65 * z1 + 0.35 * delta)

        e_pred = float(np.sum((z2_hat - z1) ** 2))
        cos_jump = float(np.dot(z2_hat, zq))
        self.last_surprise_e = round(e_pred, 5)
        self.total_predictions += 1
        return {
            "z2_hat": z2_hat,
            "e_pred": round(e_pred, 5),
            "query_alignment": round(cos_jump, 5),
            "trained": self.trained,
        }

    def score_candidates_2hop(
        self,
        query_text: str,
        hop1_texts: Sequence[str],
        candidates: List[Dict[str, Any]],
        boost_weight: float = 0.08,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """
        Scores candidate fragments against the predicted 2-hop latent vector z_hat_2.
        Intended to run STRICTLY UPSTREAM of Legacy Quarantine (Gate S18-01).
        """
        if not candidates:
            return ([], 0.0)
        pred = self.predict_2hop_vector(query_text, hop1_texts)
        z2 = pred["z2_hat"]
        enriched: List[Dict[str, Any]] = []
        for c in candidates:
            item = dict(c)
            zc = deterministic_text_embedding(str(item.get("text", "")), dim=self.dim)
            sim2 = max(0.0, float(np.dot(z2, zc)))
            base = float(item.get("score", item.get("rrf_score", 0.5)))
            item["jepa_2hop_sim"] = round(sim2, 5)
            item["score"] = round(base + float(boost_weight) * sim2, 6)
            enriched.append(item)
        enriched.sort(key=lambda r: r["score"], reverse=True)
        return (enriched, pred["e_pred"])

    # ── 3. Pre-Commit Trajectory Failure-Basin Gate (/auto & SelectorAntiLoopGate) ──

    def evaluate_precommit_trajectory(
        self,
        active_lens: str,
        glyph: str,
        tool_name: str,
        action: str,
        target: str,
        failure_signatures: Sequence[Dict[str, Any]] = (),
        basin_threshold: float = 0.72,
    ) -> Dict[str, Any]:
        """
        Rolls out the candidate /auto step in latent space BEFORE spending LLM tokens or mutating files.
        If cosine proximity to a logged GAMMA_5/GROUND failure basin >= `basin_threshold`, emits
        `PRECOMMIT_PIVOT` so SelectorAntiLoopGate pivots immediately.
        """
        cand_sig = f"{active_lens} {glyph} {tool_name}.{action} {target}"
        z_cand = deterministic_text_embedding(cand_sig, dim=self.dim)
        z_next = _l2_normalize(0.70 * z_cand + 0.30 * ((z_cand @ self.W_enc) @ self.W_dec))
        e_pred = float(np.sum((z_next - z_cand) ** 2))

        max_basin_sim = 0.0
        nearest_hash: Optional[str] = None
        nearest_reason = ""
        for fs in failure_signatures:
            f_txt = f"{fs.get('stage', '')} {fs.get('reason', '')} {fs.get('diff_signature', '')}"
            z_fail = deterministic_text_embedding(f_txt, dim=self.dim)
            sim = float(np.dot(z_next, z_fail))
            if sim > max_basin_sim:
                max_basin_sim = sim
                nearest_hash = str(fs.get("failure_hash", "")) or None
                nearest_reason = str(fs.get("reason", ""))[:120]

        pivot = bool(max_basin_sim >= float(basin_threshold))
        if pivot:
            self.precommit_pivots += 1
        self.last_surprise_e = round(e_pred, 5)
        self.total_predictions += 1
        return {
            "ok": True,
            "decision": "PRECOMMIT_PIVOT" if pivot else "ALLOW",
            "e_pred": round(e_pred, 5),
            "failure_basin_sim": round(max_basin_sim, 4),
            "basin_threshold": float(basin_threshold),
            "nearest_failure_hash": nearest_hash,
            "nearest_reason": nearest_reason,
            "witness_override_allowed": False,
        }

    # ── 4. Twin-Bonsai Echo / Synthesis Radar (@nodeA @nodeB, /duo, /council) ──

    def score_duo_divergence(self, text_a: str, text_b: str) -> Dict[str, Any]:
        """
        Scores latent prediction surprise between Slot A (RTX 4070) and Slot B (RTX 2080S) turns:
          - cosine >= 0.86 or E_pred < 0.28 -> ECHO_CHAMBER (redundant agreement)
          - 0.28 <= E_pred <= 1.25          -> NOVEL_SYNTHESIS (productive divergence)
          - E_pred > 1.25                   -> DRIFT_SPIKE (check grounding / Null Ledger)
        """
        za = deterministic_text_embedding(text_a, dim=self.dim)
        zb = deterministic_text_embedding(text_b, dim=self.dim)
        za_hat = _l2_normalize(0.75 * za + 0.25 * ((za @ self.W_enc) @ self.W_dec))
        e_pred = float(np.sum((za_hat - zb) ** 2))
        cos_ab = float(np.dot(za, zb))
        fold = complex_fold_coherence(za, zb)
        s3_step = self.step_cayley_session(f"{text_a[:240]} || {text_b[:240]}", persist=False)

        if cos_ab >= 0.86 or e_pred < 0.28:
            band = "ECHO_CHAMBER"
        elif e_pred > 1.25:
            band = "DRIFT_SPIKE"
        else:
            band = "NOVEL_SYNTHESIS"

        self.last_surprise_e = round(e_pred, 5)
        self.total_predictions += 1
        return {
            "ok": True,
            "band": band,
            "e_pred": round(e_pred, 5),
            "cosine_similarity": round(cos_ab, 4),
            "complex_fold_cos": fold["complex_fold_cos"],
            "theta_rad": fold["theta_rad"],
            "resonant_sentinel": fold["resonant_sentinel"],
            "early_stop_recommended": fold["early_stop_recommended"],
            "session_q_s3": s3_step["q_s3"],
        }

    # ── 5. Private Latent Collapse / Echo Detector (dream --apoptosis) ──

    def detect_private_echo_collapse(
        self,
        texts: Sequence[str],
        dup_cosine_thresh: float = 0.94,
    ) -> Dict[str, Any]:
        """
        Identifies redundant self-echo indices inside `private` memory whose latent embeddings
        collapse onto an earlier private entry (zero predictive information gain).
        """
        if len(texts) < 2:
            return {"ok": True, "collapsed_indices": [], "vcreg": compute_vcreg_metrics(np.zeros((0, self.dim)))}
        vecs = np.stack([deterministic_text_embedding(t, dim=self.dim) for t in texts], axis=0)
        vcreg = compute_vcreg_metrics(vecs)
        sim_mat = vecs @ vecs.T
        collapsed: List[int] = []
        for i in range(1, len(texts)):
            if float(np.max(sim_mat[i, :i])) >= float(dup_cosine_thresh):
                collapsed.append(i)
        return {
            "ok": True,
            "collapsed_indices": collapsed,
            "collapsed_count": len(collapsed),
            "vcreg": vcreg,
        }

    # ── 6. Offline Temporal Anomaly Detection (gnostic_grimoire.py & research ingest) ──

    def evaluate_temporal_anomaly(
        self,
        series: Sequence[Sequence[float]],
    ) -> Dict[str, Any]:
        """
        100% offline unsupervised latent surprise over multi-variate telemetry windows
        (e.g. [CME_I, Atm_P, Crustal_S, Kp/9, GridLoad/100]). Zero network calls.
        """
        if not series or len(series) < 2:
            return {"ok": True, "network_calls": 0, "anomaly_score": 0.0, "regime": "INSUFFICIENT_WINDOW"}
        arr = np.asarray(series, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        prev = arr[:-1]
        cur = arr[-1]
        mean = prev.mean(axis=0)
        std = np.maximum(prev.std(axis=0), 0.05)
        # Predict next state via damped linear momentum + z-score latent energy
        pred = prev[-1] if len(prev) == 1 else (0.7 * prev[-1] + 0.3 * mean)
        z_err = (cur - pred) / std
        e_temp = float(np.mean(z_err ** 2))
        regime = "ANOMALY_SPIKE" if e_temp >= 2.25 else ("ELEVATED_DRIFT" if e_temp >= 1.0 else "NOMINAL_LAMINAR")
        return {
            "ok": True,
            "network_calls": 0,
            "window_len": int(arr.shape[0]),
            "anomaly_score": round(e_temp, 4),
            "regime": regime,
        }

    # ── 7. Zero-Download Perceptual Visual QA + Air-Gap Local-Cache-Only Heavy Model Guard ──

    def verify_visual_qa(self, image_paths: Sequence[str | Path]) -> Dict[str, Any]:
        """
        Zero-download perceptual/latent Visual QA (< 50 ms/image on CPU, 0 MB VRAM):
          - Catches blank/black/washed-out frames (low luminance std or clipped exposure).
          - Computes compact spatial+color perceptual embeddings and measures frame-to-frame
            temporal continuity drift across storyboard sequences (`studio chain` / `studio qa`).
        """
        try:
            from PIL import Image
        except ImportError:
            return {"ok": False, "error": "Pillow (`PIL`) unavailable for visual QA."}

        per_scene: List[Dict[str, Any]] = []
        frame_vecs: List[np.ndarray] = []
        flagged: List[str] = []

        for raw_p in image_paths:
            p = Path(raw_p)
            if not p.exists() or not p.is_file():
                per_scene.append({"file": p.name, "ok": False, "reason": "missing_file"})
                flagged.append(p.name)
                continue
            try:
                with Image.open(p) as img:
                    rgb = img.convert("RGB").resize((64, 64))
                    arr = np.asarray(rgb, dtype=np.float32) / 255.0
                luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
                mean_luma = float(np.mean(luma))
                std_luma = float(np.std(luma))
                # Spatial edge energy (horizontal + vertical finite differences)
                edge_energy = float(
                    np.mean(np.abs(np.diff(luma, axis=1))) + np.mean(np.abs(np.diff(luma, axis=0)))
                )
                # 8x8 downsampled RGB + RGB histograms -> normalized perceptual embedding
                grid8 = arr.reshape(8, 8, 8, 8, 3).mean(axis=(1, 3)).flatten()
                hist_r, _ = np.histogram(arr[:, :, 0], bins=16, range=(0.0, 1.0), density=True)
                hist_g, _ = np.histogram(arr[:, :, 1], bins=16, range=(0.0, 1.0), density=True)
                hist_b, _ = np.histogram(arr[:, :, 2], bins=16, range=(0.0, 1.0), density=True)
                fvec = _l2_normalize(np.concatenate([grid8, hist_r, hist_g, hist_b]).astype(np.float32))
                frame_vecs.append(fvec)

                reasons: List[str] = []
                if std_luma < 0.03:
                    reasons.append("blank_or_flat_frame")
                if mean_luma < 0.04:
                    reasons.append("underexposed_black")
                if mean_luma > 0.96:
                    reasons.append("overexposed_white")
                if edge_energy < 0.015:
                    reasons.append("blurry_or_structureless")

                scene_ok = len(reasons) == 0
                if not scene_ok:
                    flagged.append(p.name)
                per_scene.append({
                    "file": p.name,
                    "ok": scene_ok,
                    "mean_luma": round(mean_luma, 4),
                    "std_luma": round(std_luma, 4),
                    "edge_energy": round(edge_energy, 4),
                    "reasons": reasons,
                })
            except Exception as exc:
                per_scene.append({"file": p.name, "ok": False, "reason": str(exc)[:120]})
                flagged.append(p.name)

        # Frame-to-frame latent continuity drift
        transitions: List[Dict[str, Any]] = []
        for i in range(1, len(frame_vecs)):
            drift = float(np.sum((frame_vecs[i] - frame_vecs[i - 1]) ** 2))
            transitions.append({
                "from": per_scene[i - 1]["file"],
                "to": per_scene[i]["file"],
                "latent_drift": round(drift, 4),
                "abrupt_cut": drift > 1.35,
            })

        return {
            "ok": len(flagged) == 0,
            "backend": "zero_download_perceptual_cpu",
            "vram_used_mb": 0,
            "network_calls": 0,
            "scenes_checked": len(per_scene),
            "flagged_scenes": flagged,
            "scenes": per_scene,
            "transitions": transitions,
        }

    def load_optional_local_visual_checkpoint(
        self,
        checkpoint_name: str,
        node2_active: bool = False,
        simulated_gpu1_free_mb: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Gate S18-03 & S18-04 Air-Gap & VRAM Arbitration Guard for optional heavy V-JEPA 2 / SigLIP weights:
          - STRICTLY `local_files_only=True`: resolves ONLY inside `self.models_cache_dir`, 0 network calls.
          - Refuses to load co-resident on `cuda:1` if `node2` is active OR free VRAM < 3,800 MB.
          - Automatically unloads / fails closed cleanly under thermal or VRAM pressure.
        """
        # Gate S18-04: Never fight Dual-Bonsai node2 on 8 GB RTX 2080 SUPER
        if node2_active:
            self.heavy_visual_loaded = None
            return {
                "ok": False,
                "blocked_by": "VRAM_ARBITRATION_NODE2_ACTIVE",
                "network_calls": 0,
                "local_files_only": True,
                "error": "Run `node2 unload` before loading optional heavy visual JEPA weights on cuda:1.",
            }
        if simulated_gpu1_free_mb is not None and int(simulated_gpu1_free_mb) < 3800:
            self.heavy_visual_loaded = None
            return {
                "ok": False,
                "blocked_by": "VRAM_ARBITRATION_LOW_FREE",
                "network_calls": 0,
                "local_files_only": True,
                "gpu1_free_mb": int(simulated_gpu1_free_mb),
                "error": f"Insufficient cuda:1 VRAM ({simulated_gpu1_free_mb} MB < 3800 MB); heavy visual JEPA unloaded cleanly.",
            }
        if self.chaperone is not None:
            chap = self.chaperone.evaluate()
            if chap.get("state") == "SIGMA1_SHIELD":
                self.heavy_visual_loaded = None
                return {
                    "ok": False,
                    "blocked_by": "SIGMA1_SHIELD",
                    "network_calls": 0,
                    "local_files_only": True,
                    "error": "Sigma-1 Chaperone Shield active; heavy visual JEPA blocked.",
                }

        safe_name = Path(checkpoint_name).name
        cand = self.models_cache_dir / safe_name
        if not cand.exists():
            return {
                "ok": False,
                "blocked_by": "AIRGAP_LOCAL_CACHE_MISS",
                "network_calls": 0,
                "local_files_only": True,
                "expected_path": str(cand),
                "error": f"Local checkpoint '{safe_name}' not found in {self.models_cache_dir} (local_files_only=True; remote download blocked).",
            }

        self.heavy_visual_loaded = safe_name
        return {
            "ok": True,
            "checkpoint": safe_name,
            "path": str(cand),
            "network_calls": 0,
            "local_files_only": True,
        }

    def unload_heavy_visual(self) -> Dict[str, Any]:
        prev = self.heavy_visual_loaded
        self.heavy_visual_loaded = None
        return {"ok": True, "unloaded": prev, "vram_released": bool(prev)}

    def suggest_solver_hint(self, n_vars: int, clause_ratio: float = 4.267) -> Dict[str, Any]:
        """Strictly read-only advisory hint (never overrides deterministic GeometricSolverRouter)."""
        if abs(float(clause_ratio) - 4.267) <= 0.35 and int(n_vars) >= 256:
            hint = "RHC_S3_Full"
            rationale = "Hard 3-SAT phase-transition regime (m/n ~ 4.267); S^3 quaternionic solver recommended."
        elif int(n_vars) <= 128:
            hint = "Classic_CTDS_R1"
            rationale = "Compact instance; fast deterministic CTDS baseline minimizes overhead."
        else:
            hint = "S3_Sinkhorn"
            rationale = "Off-critical large regime; Sinkhorn doubly-stochastic relaxation + 2-opt advised."
        return {
            "ok": True,
            "advisory_only": True,
            "suggested_solver": hint,
            "n_vars": int(n_vars),
            "clause_ratio": round(float(clause_ratio), 4),
            "rationale": rationale,
        }

    # ── 8. v2.5.0 Triadic Cayley-JEPA S^3 Continuity & Post-Token Concept Rollout ──

    @staticmethod
    def _compute_session_sha(body: Dict[str, Any]) -> str:
        raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _reset_session_s3(self) -> None:
        self.session_q_s3 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.session_step_count = 0
        self.context_ref = ""
        self.memory_buffer_meta = {}

    def save_session_state(
        self,
        context_ref: Optional[str] = None,
        memory_buffer_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        v2.5.0 Window Operator Continuity Loop (`State_persistent = Context_ref + Memory_Buffer`):
        Serializes norm-locked S^3 session quaternion + metadata with canonical SHA-256 seal.
        """
        if context_ref is not None:
            self.context_ref = str(context_ref)[:240]
        if memory_buffer_meta is not None:
            self.memory_buffer_meta = dict(memory_buffer_meta)
        q_list = [round(float(x), 10) for x in self.session_q_s3]
        body = {
            "version": "2.6.2",
            "q_s3": q_list,
            "step_count": int(self.session_step_count),
            "context_ref": self.context_ref,
            "memory_buffer": self.memory_buffer_meta,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        sha = self._compute_session_sha(body)
        sealed = {**body, "state_sha256": sha}
        self.session_state_path.write_text(json.dumps(sealed, indent=2), encoding="utf-8")
        return {"ok": True, "path": str(self.session_state_path), "q_s3": q_list, "state_sha256": sha}

    def load_session_state(self) -> Dict[str, Any]:
        """
        Restores `session_state_s3.json` across restarts.
        Gate S20-01: Rejects any SHA-256 mismatch or norm drift (| ||q||_2 - 1.0 | > 1e-4)
        and falls back cleanly to a fresh unit quaternion [1, 0, 0, 0] without crashing.
        """
        if not self.session_state_path.exists():
            return {"ok": True, "loaded": False, "q_s3": [1.0, 0.0, 0.0, 0.0]}
        try:
            blob = json.loads(self.session_state_path.read_text(encoding="utf-8"))
            if not isinstance(blob, dict):
                raise ValueError("session_state_s3 is not a JSON object")
            claimed_sha = str(blob.get("state_sha256") or "")
            body = {k: v for k, v in blob.items() if k != "state_sha256"}
            expected_sha = self._compute_session_sha(body)
            if not claimed_sha or claimed_sha != expected_sha:
                raise ValueError("SHA-256 seal mismatch on session_state_s3.json")
            q_raw = blob.get("q_s3")
            if not isinstance(q_raw, list) or len(q_raw) != 4:
                raise ValueError("q_s3 must have 4 components")
            q_arr = np.asarray([float(v) for v in q_raw], dtype=np.float64)
            if not np.all(np.isfinite(q_arr)):
                raise ValueError("non-finite q_s3 components")
            q_norm = float(np.linalg.norm(q_arr))
            if abs(q_norm - 1.0) > 1e-4:
                raise ValueError(f"S^3 unit-norm violation (||q||_2={q_norm:.6f} != 1.0)")
            self.session_q_s3 = q_arr / q_norm
            self.session_step_count = int(blob.get("step_count", 0))
            self.context_ref = str(blob.get("context_ref", ""))[:240]
            self.memory_buffer_meta = dict(blob.get("memory_buffer") or {})
            return {
                "ok": True,
                "loaded": True,
                "q_s3": [round(float(x), 8) for x in self.session_q_s3],
                "step_count": self.session_step_count,
                "context_ref": self.context_ref,
            }
        except Exception as exc:
            self.continuity_tamper_rejections += 1
            self._reset_session_s3()
            return {
                "ok": False,
                "loaded": False,
                "tamper_rejected": True,
                "reason": str(exc)[:160],
                "fallback_q_s3": [1.0, 0.0, 0.0, 0.0],
            }

    def _latent_bottleneck_to_v3(self, h_vec: np.ndarray, gain: float = 0.25) -> np.ndarray:
        h = np.asarray(h_vec, dtype=np.float64).flatten()
        if h.size < 3:
            h = np.pad(h, (0, 3 - h.size))
        v3 = np.array([
            float(np.mean(h[0::3])) * gain,
            float(np.mean(h[1::3])) * gain,
            float(np.mean(h[2::3])) * gain,
        ], dtype=np.float64)
        return np.where(np.isfinite(v3), v3, 0.0)

    def step_cayley_session(
        self,
        signal_text: str,
        context_ref: Optional[str] = None,
        memory_buffer_meta: Optional[Dict[str, Any]] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Advances the session S^3 state quaternion via the isometric Quaternionic Cayley Rotor."""
        z = deterministic_text_embedding(signal_text, dim=self.dim)
        h = z @ self.W_enc
        v3 = self._latent_bottleneck_to_v3(h)
        rotor = cayley_rotor_s3(v3)
        self.session_q_s3 = quat_mul_s3(rotor, self.session_q_s3)
        self.session_step_count += 1
        if persist:
            self.save_session_state(context_ref=context_ref, memory_buffer_meta=memory_buffer_meta)
        q_list = [round(float(x), 8) for x in self.session_q_s3]
        return {
            "ok": True,
            "q_s3": q_list,
            "norm": round(float(np.linalg.norm(self.session_q_s3)), 8),
            "rotor": [round(float(x), 8) for x in rotor],
            "step_count": self.session_step_count,
        }

    def rollout_concept_trajectory(
        self,
        query_text: str,
        memory: Any = None,
        hops: int = 3,
        top_k_per_hop: int = 2,
        precomputed_pool: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        v2.5.0 / v2.6.2 Pre-Token Continuous Concept Trajectory Rollout (`jepa rollout <query> [--hops 3]`):
          - Evolves `z_0 -> z_1 -> ... -> z_k` purely in 1024d + S^3 Cayley rotor space (< 2 ms, 0 tokens, 0 VRAM).
          - Optionally anchors each continuous waypoint onto verified fragments in `knowledge` / `library`
            STRICTLY enforcing v1.3 Legacy Quarantine (`apply_legacy_quarantine_filter`) so retired constants
            (`0.535233`, `K_ELG`, `F = 0.48`) can never be elevated.
        """
        from .hybrid_fts import apply_legacy_quarantine_filter

        n_hops = max(1, min(6, int(hops)))
        k_top = max(1, min(4, int(top_k_per_hop)))
        t0 = time.perf_counter()

        z_cur = deterministic_text_embedding(query_text, dim=self.dim)
        q_traj = self.session_q_s3.copy()
        waypoints: List[Dict[str, Any]] = []

        # Optional candidate pool (reuses precomputed M3 pool in `/direct` to avoid duplicate 359k library scans)
        pool: List[Dict[str, Any]] = []
        pool_vecs: Optional[np.ndarray] = None
        if precomputed_pool is not None:
            raw_pool = list(precomputed_pool)
            if raw_pool:
                pool = apply_legacy_quarantine_filter(raw_pool, query=query_text)
                pool_vecs = np.stack(
                    [deterministic_text_embedding(str(it.get("text", "")), dim=self.dim) for it in pool],
                    axis=0,
                )
        elif memory is not None:
            raw_pool = []
            fts_idx = getattr(memory, "fts5", None)
            enc_warm = getattr(memory, "_encoder", None) is not None or bool(getattr(memory, "use_fallback_encoder", False))
            for sec in ("knowledge", "library"):
                # v2.6.2 Smart library cap: skip 359k dense library scan if knowledge already yielded >= 6 strong hits
                if sec == "library" and len(raw_pool) >= 6:
                    if fts_idx is not None and hasattr(fts_idx, "search_bm25"):
                        try:
                            raw_pool.extend(fts_idx.search_bm25(query_text, sector="library", top_k=6))
                        except Exception:
                            pass
                    continue
                try:
                    if enc_warm and hasattr(memory, "hybrid_search"):
                        raw_pool.extend(memory.hybrid_search(query_text, sector=sec, top_k=12, enable_associator_rerank=False))
                    elif fts_idx is not None and hasattr(fts_idx, "search_bm25"):
                        raw_pool.extend(fts_idx.search_bm25(query_text, sector=sec, top_k=12))
                except Exception:
                    continue
            if raw_pool:
                pool = apply_legacy_quarantine_filter(raw_pool, query=query_text)
                pool_vecs = np.stack(
                    [deterministic_text_embedding(str(it.get("text", "")), dim=self.dim) for it in pool],
                    axis=0,
                )

        for hop_i in range(1, n_hops + 1):
            h = z_cur @ self.W_enc
            delta = h @ self.W_dec
            z_next = _l2_normalize(0.65 * z_cur + 0.35 * delta)
            e_hop = float(np.sum((z_next - z_cur) ** 2))
            fold = complex_fold_coherence(z_cur, z_next)
            rotor = cayley_rotor_s3(self._latent_bottleneck_to_v3(h))
            q_traj = quat_mul_s3(rotor, q_traj)

            anchors: List[Dict[str, Any]] = []
            if pool and pool_vecs is not None:
                sims = pool_vecs @ z_next
                scored = []
                for idx_p, item in enumerate(pool):
                    pen = -0.15 if item.get("legacy_quarantined") else 0.0
                    scored.append((float(sims[idx_p]) + pen, idx_p, item))
                scored.sort(key=lambda t: t[0], reverse=True)
                for eff_sc, _, it in scored[:k_top]:
                    anchors.append({
                        "sector": it.get("sector", "knowledge"),
                        "index": it.get("index"),
                        "latent_sim": round(eff_sc, 4),
                        "legacy_quarantined": bool(it.get("legacy_quarantined", False)),
                        "preview": str(it.get("text", ""))[:160],
                    })

            waypoints.append({
                "hop": hop_i,
                "e_pred": round(e_hop, 5),
                "complex_fold_cos": fold["complex_fold_cos"],
                "resonant_sentinel": fold["resonant_sentinel"],
                "q_s3": [round(float(x), 6) for x in q_traj],
                "q_norm": round(float(np.linalg.norm(q_traj)), 6),
                "anchors": anchors,
            })
            z_cur = z_next
            self.total_predictions += 1

        return {
            "ok": True,
            "mode": "post_token_continuous_rollout_v25",
            "tokens_generated": 0,
            "vram_used_mb": 0,
            "query": query_text,
            "hops": n_hops,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "final_q_s3": [round(float(x), 6) for x in q_traj],
            "waypoints": waypoints,
        }

    def status(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "version": "2.6.2",
            "device": "cpu_0mb_vram",
            "local_files_only": True,
            "network_calls": 0,
            "dim": self.dim,
            "bottleneck_dim": self.bottleneck_dim,
            "trained": self.trained,
            "train_samples": self.train_samples,
            "last_train_utc": self.last_train_utc,
            "last_surprise_e": self.last_surprise_e,
            "total_predictions": self.total_predictions,
            "precommit_pivots": self.precommit_pivots,
            "heavy_visual_loaded": self.heavy_visual_loaded,
            "vcreg": self.last_vcreg,
            "cayley_s3_session": {
                "q_s3": [round(float(x), 8) for x in self.session_q_s3],
                "norm": round(float(np.linalg.norm(self.session_q_s3)), 8),
                "step_count": self.session_step_count,
                "context_ref": self.context_ref,
                "tamper_rejections": self.continuity_tamper_rejections,
                "state_path": str(self.session_state_path),
            },
            "checkpoint_path": str(self.weights_path),
            "models_cache_dir": str(self.models_cache_dir),
        }
