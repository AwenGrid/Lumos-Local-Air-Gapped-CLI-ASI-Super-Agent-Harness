"""
phase5_proofs.py — HoRPC Tensor-Train Proof Compression, SPCS Merkle Accumulator & TFQS Scheduler.

Implements Phase 5 Sections 3.3 and 5.3:
  1. Higher-Order Recursive Proof Compressor (HoRPC):
     Factorizes smooth/sparse harmonic invariant proof arrays into bounded-rank tensor-train
     cores G_1..G_k via truncated SVD, reducing O(n) audit storage toward O(log n) / O(k*d*r^2).
  2. Sparse Polynomial Commitment Scheme (SPCS):
     Commits HoRPC cores or provenance records into a SHA-256 Merkle tree (`MerkleRoot`)
     supporting O(1) commitment verification and O(log k) inclusion proofs.
  3. Ten-Fold Quaternionic Shuffle (TFQS) Scheduler:
     Embeds queued tool/RAG tasks into the 10D hyperbolic ball B^10 via 5 real + 5 imaginary
     half-arctan rotations and minimizes:
       L({n_k}) = sum n_k - sum Omega(I_a, I_b)*min(n_a, n_b) + sum D_ab * n_a
     merging duplicate calls and freezing deterministic dependency-safe execution order.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# --- SPCS Merkle Commitment Accumulator ---

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class SPCSMerkleAccumulator:
    """Sparse Polynomial Commitment Scheme (SPCS) SHA-256 Merkle accumulator."""

    def __init__(self, leaf_payloads: Sequence[bytes]):
        self.leaf_hashes: List[str] = [_sha256_bytes(b"\x00" + p) for p in leaf_payloads]
        if not self.leaf_hashes:
            self.leaf_hashes = [_sha256_bytes(b"\x00EMPTY")]
        self.levels: List[List[str]] = self._build_tree(self.leaf_hashes)

    @staticmethod
    def _build_tree(leaves: List[str]) -> List[List[str]]:
        levels = [list(leaves)]
        cur = list(leaves)
        while len(cur) > 1:
            if len(cur) % 2 == 1:
                cur.append(cur[-1])
            nxt: List[str] = []
            for i in range(0, len(cur), 2):
                combined = b"\x01" + bytes.fromhex(cur[i]) + bytes.fromhex(cur[i + 1])
                nxt.append(_sha256_bytes(combined))
            levels.append(nxt)
            cur = nxt
        return levels

    @property
    def root(self) -> str:
        return self.levels[-1][0]

    def inclusion_proof(self, leaf_index: int) -> List[Tuple[str, str]]:
        """Returns list of (sibling_hash, 'L'|'R') for O(log k) inclusion verification."""
        if leaf_index < 0 or leaf_index >= len(self.leaf_hashes):
            raise IndexError("Leaf index out of bounds.")
        proof: List[Tuple[str, str]] = []
        idx = leaf_index
        for lvl in self.levels[:-1]:
            padded = lvl if len(lvl) % 2 == 0 else (lvl + [lvl[-1]])
            if idx % 2 == 0:
                proof.append((padded[idx + 1], "R"))
            else:
                proof.append((padded[idx - 1], "L"))
            idx //= 2
        return proof

    @staticmethod
    def verify_inclusion(leaf_payload: bytes, proof: List[Tuple[str, str]], expected_root: str) -> bool:
        h = _sha256_bytes(b"\x00" + leaf_payload)
        for sib, side in proof:
            if side == "R":
                h = _sha256_bytes(b"\x01" + bytes.fromhex(h) + bytes.fromhex(sib))
            else:
                h = _sha256_bytes(b"\x01" + bytes.fromhex(sib) + bytes.fromhex(h))
        return h == expected_root


# --- HoRPC Tensor-Train Proof Compressor ---

class HoRPCCompressor:
    """
    Higher-Order Recursive Proof Compressor (HoRPC):
    Reshapes a length-2^k harmonic invariant vector into a k-mode (2, 2, ..., 2) tensor,
    applies TT-SVD with bounded rank `max_rank`, and commits cores into an SPCS Merkle root.
    """

    @staticmethod
    def compress(values: Sequence[float], max_rank: int = 4) -> Dict[str, Any]:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        orig_len = int(arr.size)
        if orig_len == 0:
            return {"ok": False, "error": "Empty proof sequence"}

        # Pad to power-of-two length 2^k (k >= 2)
        k = max(2, int(math.ceil(math.log2(max(4, orig_len)))))
        padded_len = 1 << k
        if padded_len > orig_len:
            arr = np.pad(arr, (0, padded_len - orig_len), mode="edge")

        # TT-SVD across k modes of dimension d=2
        cores: List[np.ndarray] = []
        r_prev = 1
        rem = arr.copy()
        for mode in range(k - 1):
            mat = rem.reshape(r_prev * 2, -1)
            u, s, vt = np.linalg.svd(mat, full_matrices=False)
            r_new = min(max_rank, int(s.size))
            u_r = u[:, :r_new]
            s_r = s[:r_new]
            vt_r = vt[:r_new, :]
            cores.append(u_r.reshape(r_prev, 2, r_new))
            rem = (s_r[:, None] * vt_r)
            r_prev = r_new
        cores.append(rem.reshape(r_prev, 2, 1))

        # Reconstruct to measure relative approximation error
        rec = cores[0]
        for c in cores[1:]:
            rec = np.tensordot(rec, c, axes=([-1], [0]))
        rec_flat = rec.reshape(-1)[:orig_len]
        denom = float(np.linalg.norm(arr[:orig_len])) + 1e-12
        rel_err = float(np.linalg.norm(rec_flat - arr[:orig_len]) / denom)

        core_params = sum(int(c.size) for c in cores)
        leaf_bytes = [c.astype(np.float32).tobytes() for c in cores]
        spcs = SPCSMerkleAccumulator(leaf_bytes)

        return {
            "ok": True,
            "orig_len": orig_len,
            "modes_k": k,
            "max_rank": max_rank,
            "compressed_params": core_params,
            "compression_ratio": round(orig_len / max(1, core_params), 3),
            "relative_error": round(rel_err, 9),
            "spcs_merkle_root": spcs.root,
            "core_count": len(cores),
            "cores": cores,
            "spcs": spcs,
        }


# --- Ten-Fold Quaternionic Shuffle (TFQS) Hyperbolic Scheduler ---

@dataclass
class ScheduledTask:
    task_id: str
    tool_name: str
    action: str
    target: str
    cost: float = 1.0
    depends_on: List[str] = field(default_factory=list)


class TFQSScheduler:
    """
    Ten-Fold Quaternionic Shuffle (TFQS) Scheduler in 10D hyperbolic ball B^10.
    Embeds task descriptors via 5 real + 5 imaginary half-arctan rotations, merges
    redundant calls, respects dependencies, and minimizes:
      L({n_k}) = sum n_k - sum Omega(I_a, I_b)*min(n_a, n_b) + sum D_ab * n_a
    """

    @staticmethod
    def embed_b10(task: ScheduledTask) -> np.ndarray:
        """Maps task signature deterministically into the open 10D Poincaré ball B^10 (||v|| < 1)."""
        digest = hashlib.sha256(f"{task.tool_name}|{task.action}|{task.target}".encode("utf-8")).digest()
        raw = [((digest[i] / 255.0) * 2.0 - 1.0) * 2.0 for i in range(10)]
        # 5 real + 5 imaginary half-arctan rotations bounded strictly inside unit B^10
        vec = np.array([math.atan(v) / math.pi for v in raw], dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm >= 0.99:
            vec *= (0.95 / norm)
        return vec

    @staticmethod
    def synergy_omega(v_a: np.ndarray, v_b: np.ndarray) -> float:
        """Hyperbolic proximity synergy Omega(I_a, I_b) in [0, 1]."""
        dist_sq = float(np.sum((v_a - v_b) ** 2))
        denom = max(1e-9, (1.0 - float(np.sum(v_a * v_a))) * (1.0 - float(np.sum(v_b * v_b))))
        hyp_dist = math.acosh(1.0 + 2.0 * dist_sq / denom)
        return math.exp(-hyp_dist)

    def schedule(self, tasks: Sequence[ScheduledTask]) -> Dict[str, Any]:
        """Deduplicates identical tasks and freezes a deterministic dependency-valid schedule."""
        # 1. Merge exact redundant tool/RAG calls
        deduped: List[ScheduledTask] = []
        seen_keys: Dict[Tuple[str, str, str], str] = {}
        merged_count = 0
        id_remap: Dict[str, str] = {}

        for t in tasks:
            key = (t.tool_name.lower(), t.action.lower(), t.target.strip())
            if key in seen_keys:
                merged_count += 1
                id_remap[t.task_id] = seen_keys[key]
                continue
            seen_keys[key] = t.task_id
            id_remap[t.task_id] = t.task_id
            deduped.append(t)

        # Remap dependencies to surviving task IDs
        task_map = {t.task_id: t for t in deduped}
        embeddings = {t.task_id: self.embed_b10(t) for t in deduped}

        # 2. Dependency-safe greedy minimization of L({n_k})
        ordered: List[ScheduledTask] = []
        done: set[str] = set()
        remaining = list(deduped)

        while remaining:
            ready = [
                t for t in remaining
                if all(id_remap.get(dep, dep) in done or id_remap.get(dep, dep) not in task_map for dep in t.depends_on)
            ]
            if not ready:
                # Cycle guard: break deterministically by lowest cost
                ready = [min(remaining, key=lambda x: (x.cost, x.task_id))]

            if ordered:
                prev_emb = embeddings[ordered[-1].task_id]
                # Maximize synergy with previous task while minimizing intrinsic cost
                chosen = min(
                    ready,
                    key=lambda t: (t.cost - self.synergy_omega(prev_emb, embeddings[t.task_id]) * t.cost, t.task_id),
                )
            else:
                chosen = min(ready, key=lambda t: (t.cost, t.task_id))

            ordered.append(chosen)
            done.add(chosen.task_id)
            remaining.remove(chosen)

        # Evaluate path-length functional L({n_k})
        intrinsic = sum(t.cost for t in ordered)
        synergy_bonus = sum(
            self.synergy_omega(embeddings[ordered[i].task_id], embeddings[ordered[i + 1].task_id])
            * min(ordered[i].cost, ordered[i + 1].cost)
            for i in range(len(ordered) - 1)
        )
        dep_penalty = sum(0.25 * len(t.depends_on) * t.cost for t in ordered)
        functional_l = intrinsic - synergy_bonus + dep_penalty

        return {
            "ok": True,
            "input_tasks": len(tasks),
            "scheduled_tasks": len(ordered),
            "merged_duplicates": merged_count,
            "functional_L": round(functional_l, 6),
            "execution_order": [
                {"id": t.task_id, "tool": t.tool_name, "action": t.action, "target": t.target}
                for t in ordered
            ],
        }
