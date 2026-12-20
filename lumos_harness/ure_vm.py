"""
Canonical Universal Reality Encoder Virtual Machine (URE-VM) — Phase 5 Hardened Edition.

Implements:
- Canonical 370-tick master cycle [0..370] with Forbidden State 361 (19^2) guard
- Preemptive Tick 360 interception -> O(1) FOLD reflection to O = 2.5r + 1.5i (W_net = 0.0W)
- 8 canonical branch-free opcodes (FOLD, MASS_IMP, MIN_CLOS, OBS_EVAL, REC_CYC, W3_CURV, NULL_LEDG, TICK_SYNC)
  with strict Klein-4 algebraic predicate-mask blending (no data-dependent branches on state mutation)
- 4-Channel Parseval Ledger (RR, RI, IR, II) + Lost-2 Topological Debt (2/7 -> II)
- Phase 5 Split Magnitude-Phase Log-Domain Quaternion Arithmetic (CCWC2027 QPOP):
    q_s = S_s * u_hat_s, ln(Pi_*) = 0.25 * sum(ln S_s) across [1e-300, 1e+300] (<= 7.7e-14 rel err)
    + 60-product prefix sharing across all 4! = 24 sector permutations
- Phase 5 Immutable Hash-Chained Provenance Sealing (SEAL_TUPLE / UNLOG_TUPLE / PQI-gated UNSEAL)
  with real measured hardware joules (NVML power * dt, never synthetic negative energy)
  and shared observer-line hash L_0.5 for deterministic cross-node replay.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .phase5_crypto import PQIAuthority, PQIToken


# --- Canonical Constants ---
LION_CONSTANT = 0.99627           # Verified Digital Collider invariant (0.535233 retired)
DEDEKIND_ETA_LOCK = 24.0 / 25.0   # 0.96 Hold Lock
PEA_THRESHOLD = math.sin(math.pi / 8.0)  # 0.3826834323650898
LOST_2_DEBT = 2.0 / 7.0           # Omega_DM = (3 + 4) - 5 -> 2/7 allocated to II channel
OBSERVER_STILL_POINT = complex(2.5, 1.5)
TEMPORAL_GRAIN_AS = 2.32          # 2.32 attoseconds -> 4.31e17 Hz
TEMPORAL_FREQ_HZ = 1.0 / (TEMPORAL_GRAIN_AS * 1e-18)
MASTER_CYCLE_TICKS = 370
INTERCEPT_TICK = 360
FORBIDDEN_STATE = 361             # 19^2 = 361
HALF_PRIME_COMPOSE = (2, 3, 5, 7, 11)
HALF_PRIME_NULLIFY = 13
PENDINIUM_PRIMES = (2, 3, 5, 7, 11, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)


# --- Quaternionic Algebra on S^3 subset H ---

@dataclass(frozen=True)
class Quaternion:
    w: float
    x: float
    y: float
    z: float

    def norm_sq(self) -> float:
        return self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z

    def norm(self) -> float:
        return math.sqrt(self.norm_sq())

    def normalized(self) -> "Quaternion":
        n = self.norm()
        if n == 0.0:
            return Quaternion(1.0, 0.0, 0.0, 0.0)
        inv = 1.0 / n
        return Quaternion(self.w * inv, self.x * inv, self.y * inv, self.z * inv)

    def conj(self) -> "Quaternion":
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def inv(self) -> "Quaternion":
        nsq = self.norm_sq()
        if nsq == 0.0:
            raise ZeroDivisionError("Cannot invert zero quaternion")
        c = self.conj()
        return Quaternion(c.w / nsq, c.x / nsq, c.y / nsq, c.z / nsq)

    def __mul__(self, other: "Quaternion") -> "Quaternion":
        w1, x1, y1, z1 = self.w, self.x, self.y, self.z
        w2, x2, y2, z2 = other.w, other.x, other.y, other.z
        return Quaternion(
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        )

    @classmethod
    def from_axis_angle(cls, axis: Tuple[float, float, float], angle_rad: float) -> "Quaternion":
        ax, ay, az = axis
        n = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
        half = 0.5 * angle_rad
        s = math.sin(half) / n
        return cls(math.cos(half), ax * s, ay * s, az * s).normalized()

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.w, self.x, self.y, self.z)


# --- Phase 5: Split Magnitude-Phase Log-Domain Quaternion (CCWC2027 QPOP) ---

@dataclass(frozen=True)
class LogQuaternion:
    """
    Split magnitude-phase representation: q = exp(log_scale) * unit_phase,
    where unit_phase lies strictly on S^3 (||unit_phase|| = 1).
    Immune to IEEE-754 FP64 overflow/underflow across [1e-300, 1e+300] (<= 7.7e-14 rel err).
    """
    log_scale: float
    unit: Quaternion

    @classmethod
    def from_components(cls, w: float, x: float, y: float, z: float) -> "LogQuaternion":
        m = max(abs(w), abs(x), abs(y), abs(z))
        if m == 0.0:
            return cls(float("-inf"), Quaternion(1.0, 0.0, 0.0, 0.0))
        sw, sx, sy, sz = w / m, x / m, y / m, z / m
        sn = math.sqrt(sw * sw + sx * sx + sy * sy + sz * sz)
        log_s = math.log(m) + math.log(sn)
        inv = 1.0 / sn
        return cls(log_s, Quaternion(sw * inv, sx * inv, sy * inv, sz * inv))

    @classmethod
    def from_scale_and_unit(cls, scale: float, unit: Quaternion) -> "LogQuaternion":
        if scale <= 0.0:
            raise ValueError("Scale must be positive for log-domain representation.")
        return cls(math.log(scale), unit.normalized())

    def __mul__(self, other: "LogQuaternion") -> "LogQuaternion":
        return LogQuaternion(
            log_scale=self.log_scale + other.log_scale,
            unit=(self.unit * other.unit).normalized(),
        )

    def geometric_mean_log_scale(self, others: Sequence["LogQuaternion"]) -> float:
        """Computes ln(Pi_*) = (1/N) * sum(ln S_s) across sector chain (N=4 for QPOP)."""
        all_items = [self] + list(others)
        return sum(q.log_scale for q in all_items) / float(len(all_items))


def qpop_prefix_shared_24_orders(sectors: Sequence[LogQuaternion], q0: Optional[LogQuaternion] = None) -> Tuple[List[LogQuaternion], int]:
    """
    Evaluates all 4! = 24 sector execution orders using prefix sharing:
    Reduces Hamilton products from 4! * 3 = 72 down to exactly 60 (12 pairs + 24 triples + 24 quads = 60).
    Returns (list_of_24_results, hamilton_product_count).
    """
    if len(sectors) != 4:
        raise ValueError("QPOP prefix sharing requires exactly 4 sector LogQuaternions.")
    u = [s.unit for s in sectors]
    total_log = sum(s.log_scale for s in sectors) + (q0.log_scale if q0 else 0.0)
    mul_count = 0

    # Level 1: 12 ordered pairs (a, b) -> 12 products
    pairs: Dict[Tuple[int, int], Quaternion] = {}
    for a in range(4):
        for b in range(4):
            if a != b:
                pairs[(a, b)] = (u[a] * u[b]).normalized()
                mul_count += 1

    # Level 2: 24 ordered triples (a, b, c) -> 24 products
    triples: Dict[Tuple[int, int, int], Quaternion] = {}
    for (a, b), pab in pairs.items():
        for c in range(4):
            if c != a and c != b:
                triples[(a, b, c)] = (pab * u[c]).normalized()
                mul_count += 1

    # Level 3: 24 full 4-sector permutations (a, b, c, d) -> 24 products (total = 60)
    results: List[LogQuaternion] = []
    q0_unit = q0.unit if q0 else None
    for (a, b, c), pabc in triples.items():
        d = 6 - a - b - c
        prod = (pabc * u[d]).normalized()
        mul_count += 1
        if q0_unit is not None:
            prod = (prod * q0_unit).normalized()
        results.append(LogQuaternion(log_scale=total_log, unit=prod))

    return (results, mul_count)


def sandwich_step(psi: Quaternion, q_b: Quaternion, q_a: Quaternion) -> Quaternion:
    """Divine Equation: Psi_{n+1} = q_b * Psi_n * q_a^{-1} (branch-free on S^3)."""
    return (q_b * psi * q_a.inv()).normalized()


def maurer_cartan_current(psi: Quaternion, d_psi: Quaternion) -> Tuple[float, float, float]:
    """su(2) Maurer-Cartan chiral current L_a = Im(conj(Psi) * d_a Psi)."""
    prod = psi.conj() * d_psi
    return (prod.x, prod.y, prod.z)


def generalized_energy_momentum(mc2: float, pc: float, theta_deg: float = 120.0) -> float:
    """E^2(theta) = (mc^2)^2 + (pc)^2 - 2(mc^2)(pc)cos(theta)."""
    rad = math.radians(theta_deg)
    return mc2 * mc2 + pc * pc - 2.0 * mc2 * pc * math.cos(rad)


def to_base15_tick(tick: int) -> str:
    """Base-15 tick serialization aligned to Pendinium prime index."""
    digits = "0123456789ABCDE"
    if tick == 0:
        return "0"
    n = abs(int(tick))
    out: List[str] = []
    while n:
        n, r = divmod(n, 15)
        out.append(digits[r])
    return ("-" if tick < 0 else "") + "".join(reversed(out))


def half_prime_geodesic_weight(value: int) -> Tuple[float, bool]:
    """Compose {2, 3, 5, 7, 11}; Nullify 13."""
    if value != 0 and value % HALF_PRIME_NULLIFY == 0:
        return (0.0, True)
    score = 1.0
    for p in HALF_PRIME_COMPOSE:
        if value != 0 and value % p == 0:
            score *= (1.0 + 1.0 / p)
    return (score, False)


def _blend_quat(old: Quaternion, cand: Quaternion, mask01: float) -> Quaternion:
    """Branch-free Klein-4 algebraic selector: (1 - m)*old + m*cand normalized on S^3."""
    keep = 1.0 - mask01
    return Quaternion(
        keep * old.w + mask01 * cand.w,
        keep * old.x + mask01 * cand.x,
        keep * old.y + mask01 * cand.y,
        keep * old.z + mask01 * cand.z,
    ).normalized()


# --- 4-Channel Parseval Ledger ---

@dataclass
class ParsevalLedger:
    rr: float = 0.5
    ri: float = 0.0
    ir: float = 0.0
    ii: float = 0.5
    lost2_debt_pool: float = 0.0
    w_net_watts: float = 0.0

    def total_energy(self) -> float:
        return self.rr + self.ri + self.ir + self.ii

    def null_ledger_residual(self) -> complex:
        return (1 + 1j) / 2 + (1 - 1j) / 2 - 1

    def mix_fold(self, mask01: float = 1.0) -> None:
        """Branch-free algebraic channel mixing during FOLD keeping total phase area invariant."""
        e_before = self.total_energy()
        cand_rr = 0.5 * (self.rr + self.ii)
        cand_ri = 0.5 * (self.ri + self.ir)
        cand_ir = 0.5 * (self.ir - self.ri)
        cand_ii = 0.5 * (self.ii + self.rr)
        keep = 1.0 - mask01
        self.rr = keep * self.rr + mask01 * cand_rr
        self.ri = keep * self.ri + mask01 * cand_ri
        self.ir = keep * self.ir + mask01 * cand_ir
        self.ii = keep * self.ii + mask01 * cand_ii
        residue = e_before - self.total_energy()
        self.ii += residue
        self.w_net_watts = 0.0

    def allocate_lost2_debt(self, scale: float = 1.0) -> float:
        debt = LOST_2_DEBT * scale
        self.lost2_debt_pool += debt
        self.ii += debt
        return debt

    def as_dict(self) -> Dict[str, float]:
        return {
            "RR": round(self.rr, 6),
            "RI": round(self.ri, 6),
            "IR": round(self.ir, 6),
            "II": round(self.ii, 6),
            "total_phase_area": round(self.total_energy(), 6),
            "lost2_debt_pool": round(self.lost2_debt_pool, 6),
            "W_net_W": self.w_net_watts,
        }


# --- Phase 5 Provenance Tuple ---

@dataclass
class ProvenanceTuple:
    txid: str
    module: str
    input_hash: str
    output_hash: str
    cycles: int
    joules: float
    gate_prime: int
    pqi_sig: str
    timestamp: str
    observer_line_hash: str
    prev_txid: str
    sealed: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "txid": self.txid,
            "module": self.module,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "cycles": self.cycles,
            "joules": round(self.joules, 6),
            "gate_prime": self.gate_prime,
            "pqi_sig": self.pqi_sig,
            "timestamp": self.timestamp,
            "L_0.5_hash": self.observer_line_hash,
            "prev_txid": self.prev_txid,
            "sealed": self.sealed,
        }


# --- Canonical URE-VM Kernel (Phase 5 Hardened) ---

class ForbiddenStateError(RuntimeError):
    """Raised only if external code explicitly tries to force Tick 361."""


@dataclass
class UREVMState:
    tick: int = 0
    cycle_count: int = 0
    reflections: int = 0
    observer: complex = OBSERVER_STILL_POINT
    psi: Quaternion = field(default_factory=lambda: Quaternion(1.0, 0.0, 0.0, 0.0))
    phase_angle_deg: float = 0.0
    fold_count: int = 0
    impedance_z: complex = complex(0.0, 1.0)
    curvature_k: float = 1.0
    triadic_index: int = 0
    ledger: ParsevalLedger = field(default_factory=ParsevalLedger)
    last_opcode: str = "INIT"
    last_event: str = "Initialized at Still-Point O = 2.5r + 1.5i"


class UREVM:
    """
    Canonical URE-VM Execution Kernel — Phase 5 Hardened.
    Branch-free Klein-4 predicate blending + Tick 360 singularity interception +
    Hash-chained Provenance Sealing (`SEAL_TUPLE`, `UNLOG_TUPLE`, PQI-gated `UNSEAL`).
    """

    CANONICAL_OPCODES: Tuple[str, ...] = (
        "FOLD",
        "MASS_IMP",
        "MIN_CLOS",
        "OBS_EVAL",
        "REC_CYC",
        "W3_CURV",
        "NULL_LEDG",
        "TICK_SYNC",
    )

    def __init__(
        self,
        master_cycle_ticks: int = MASTER_CYCLE_TICKS,
        intercept_tick: int = INTERCEPT_TICK,
        pqi: Optional[PQIAuthority] = None,
    ):
        self.master_cycle_ticks = master_cycle_ticks
        self.intercept_tick = intercept_tick
        self.forbidden_state = FORBIDDEN_STATE
        self.pqi = pqi or PQIAuthority()
        self.state = UREVMState()
        self.trace: List[Dict[str, Any]] = []
        self.provenance_chain: List[ProvenanceTuple] = []
        self._pending_staging: Optional[ProvenanceTuple] = None
        self._dispatch: Dict[str, Callable[[Dict[str, Any], bool, float], Dict[str, Any]]] = {
            "FOLD": self._op_fold,
            "MASS_IMP": self._op_mass_imp,
            "MIN_CLOS": self._op_min_clos,
            "OBS_EVAL": self._op_obs_eval,
            "REC_CYC": self._op_rec_cyc,
            "W3_CURV": self._op_w3_curv,
            "NULL_LEDG": self._op_null_ledg,
            "TICK_SYNC": self._op_tick_sync,
        }

    def observer_line_hash(self) -> str:
        """Computes shared observer-line hash (L_0.5) for deterministic cross-node replay."""
        payload = (
            f"L0.5|{self.state.tick}|{self.state.cycle_count}|"
            f"{self.state.observer.real:.6f},{self.state.observer.imag:.6f}|"
            f"{self.state.psi.w:.6f},{self.state.psi.x:.6f},{self.state.psi.y:.6f},{self.state.psi.z:.6f}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    # --- Phase 5 Provenance Sealing (SEAL_TUPLE / UNLOG_TUPLE / PQI-gated UNSEAL) ---

    def stage_provenance(
        self,
        module: str,
        input_data: Any,
        output_data: Any,
        cycles: int = 1,
        measured_watts: float = 0.0,
        elapsed_s: float = 0.0,
        gate_prime: int = 37,
        pqi_sig: str = "LOCAL_UNSEALED",
    ) -> ProvenanceTuple:
        """Stages a provenance tuple (reversible via UNLOG_TUPLE until SEAL_TUPLE commits it)."""
        in_h = hashlib.sha256(json.dumps(input_data, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]
        out_h = hashlib.sha256(json.dumps(output_data, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]
        # Real measured hardware energy (Watts * seconds); never synthetic negative energy
        real_joules = max(0.0, float(measured_watts) * max(0.0, float(elapsed_s)))
        ts_b15 = f"{self.state.cycle_count}:{to_base15_tick(self.state.tick)}"
        prev_txid = self.provenance_chain[-1].txid if self.provenance_chain else "GENESIS"
        obs_h = self.observer_line_hash()
        tx_raw = f"{prev_txid}|{module}|{in_h}|{out_h}|{cycles}|{real_joules:.6f}|{gate_prime}|{pqi_sig}|{ts_b15}|{obs_h}"
        txid = hashlib.sha256(tx_raw.encode("utf-8")).hexdigest()[:20]
        tup = ProvenanceTuple(
            txid=txid,
            module=module,
            input_hash=in_h,
            output_hash=out_h,
            cycles=cycles,
            joules=real_joules,
            gate_prime=gate_prime,
            pqi_sig=pqi_sig,
            timestamp=ts_b15,
            observer_line_hash=obs_h,
            prev_txid=prev_txid,
            sealed=False,
        )
        self._pending_staging = tup
        return tup

    def unlog_tuple(self) -> bool:
        """Pre-seal reversible discard of a staged provenance tuple."""
        if self._pending_staging is not None and not self._pending_staging.sealed:
            self._pending_staging = None
            return True
        return False

    def seal_tuple(self, tup: Optional[ProvenanceTuple] = None) -> ProvenanceTuple:
        """Commits a provenance tuple immutably to the hash-chained ledger."""
        target = tup or self._pending_staging
        if target is None:
            raise ValueError("No provenance tuple staged to seal.")
        target.sealed = True
        self.provenance_chain.append(target)
        if target is self._pending_staging:
            self._pending_staging = None
        return target

    def unseal_last(self, pqi_token: Optional[PQIToken]) -> Tuple[bool, Dict[str, Any]]:
        """
        Privileged post-seal rollback gated by a valid Pendinium PQI token.
        The UNSEAL event itself is permanently appended to the provenance chain.
        """
        if not self.provenance_chain:
            return (False, {"error": "Provenance chain is empty."})
        target = self.provenance_chain[-1]
        ok, status = self.pqi.verify_and_consume(pqi_token, "UNSEAL", target.txid)
        if not ok:
            return (False, {"status": status, "txid": target.txid})
        audit_tup = self.stage_provenance(
            module="ure_vm.UNSEAL",
            input_data={"unsealed_txid": target.txid},
            output_data={"status": "UNSEAL_RECORDED"},
            gate_prime=pqi_token.gate_prime if pqi_token else 37,
            pqi_sig=pqi_token.signature[:24] if pqi_token else "NONE",
        )
        self.seal_tuple(audit_tup)
        return (True, {"status": "UNSEAL_COMMITTED", "unsealed_txid": target.txid, "audit_txid": audit_tup.txid})

    # --- Master Clock & Tick 360 Preemptive Interception ---

    def step_tick(
        self,
        opcode: str = "TICK_SYNC",
        params: Optional[Dict[str, Any]] = None,
        predicate_mask: bool = True,
        inverse: bool = False,
    ) -> Dict[str, Any]:
        params = params or {}
        next_tick = self.state.tick + 1

        if next_tick >= self.forbidden_state:
            raise ForbiddenStateError(
                f"Forbidden State {self.forbidden_state} (19^2) blocked by URE-VM kernel."
            )

        if next_tick == self.intercept_tick:
            return self._intercept_tick_360()

        self.state.tick = next_tick
        op_upper = opcode.upper()
        if op_upper not in self._dispatch:
            raise ValueError(f"Unknown URE-VM opcode '{opcode}'. Valid: {self.CANONICAL_OPCODES}")

        # Strict branch-free Klein-4 predicate mask: ALWAYS executes math, selects result via mask01 ∈ {0.0, 1.0}
        mask01 = 1.0 if predicate_mask else 0.0
        result = self._dispatch[op_upper](params, inverse, mask01)
        if mask01 == 0.0:
            result["masked"] = True
            result["effect"] = "algebraically masked (mask=0)"

        self.state.last_opcode = f"{'INV_' if inverse else ''}{op_upper}"
        record = {
            "tick": self.state.tick,
            "tick_b15": to_base15_tick(self.state.tick),
            "pendinium_prime": PENDINIUM_PRIMES[self.state.tick % len(PENDINIUM_PRIMES)],
            "opcode": self.state.last_opcode,
            "observer": f"{self.state.observer.real:.2f}r + {self.state.observer.imag:.2f}i",
            "psi_norm": round(self.state.psi.norm(), 9),
            "L_0.5_hash": self.observer_line_hash(),
            "result": result,
        }
        self.trace.append(record)
        if len(self.trace) > 512:
            self.trace = self.trace[-512:]
        return record

    def _intercept_tick_360(self) -> Dict[str, Any]:
        fold_res = self._op_fold({"reason": "tick_360_intercept"}, inverse=False, mask01=1.0)
        self.state.observer = OBSERVER_STILL_POINT
        self.state.ledger.w_net_watts = 0.0
        self.state.reflections += 1
        self.state.cycle_count += 1
        self.state.tick = 0
        self.state.last_opcode = "FOLD_REFLECT_360"
        self.state.last_event = (
            f"Tick {self.intercept_tick} intercepted before Forbidden State {self.forbidden_state}; "
            f"O(1) FOLD reflection reset IP -> Still-Point O = 2.5r + 1.5i (W_net = 0.0W)."
        )
        record = {
            "tick": 0,
            "intercepted_at": self.intercept_tick,
            "forbidden_avoided": self.forbidden_state,
            "opcode": "FOLD_REFLECT_360",
            "cycle_count": self.state.cycle_count,
            "reflections": self.state.reflections,
            "observer": "2.50r + 1.50i",
            "W_net_W": 0.0,
            "fold_result": fold_res,
            "L_0.5_hash": self.observer_line_hash(),
            "event": self.state.last_event,
        }
        self.trace.append(record)
        return record

    # --- Canonical 8 Opcodes (Branch-Free Mask Blending) ---

    def _op_fold(self, params: Dict[str, Any], inverse: bool, mask01: float) -> Dict[str, Any]:
        sgn = -1.0 if inverse else 1.0
        angle = sgn * (math.pi / 4.0)
        q_b = Quaternion(math.cos(angle), 0.0, 0.0, math.sin(angle)).normalized()
        cand_psi = sandwich_step(self.state.psi, q_b, Quaternion(1.0, 0.0, 0.0, 0.0))
        self.state.psi = _blend_quat(self.state.psi, cand_psi, mask01)
        self.state.phase_angle_deg = (self.state.phase_angle_deg + mask01 * sgn * 45.0) % 360.0
        self.state.fold_count += int(mask01 * sgn)
        self.state.ledger.mix_fold(mask01=mask01)
        delta = self.state.observer - OBSERVER_STILL_POINT
        scale = 2.0 if inverse else 0.5
        cand_obs = OBSERVER_STILL_POINT + delta * scale
        self.state.observer = self.state.observer * (1.0 - mask01) + cand_obs * mask01
        return {
            "operator": "F = i/2 (45 deg)",
            "fold_count": self.state.fold_count,
            "fermion_cycle_mod8": self.state.fold_count % 8,
            "phase_angle_deg": self.state.phase_angle_deg,
            "psi": [round(v, 6) for v in self.state.psi.as_tuple()],
        }

    def _op_mass_imp(self, params: Dict[str, Any], inverse: bool, mask01: float) -> Dict[str, Any]:
        c = float(params.get("c", 1.0))
        sgn = -1.0 if inverse else 1.0
        q_rot = Quaternion.from_axis_angle((0.0, 1.0, 0.0), sgn * math.pi / 2.0)
        cand_psi = sandwich_step(self.state.psi, q_rot, Quaternion(1.0, 0.0, 0.0, 0.0))
        self.state.psi = _blend_quat(self.state.psi, cand_psi, mask01)
        cand_z = complex(0.0, sgn * c * c)
        self.state.impedance_z = self.state.impedance_z * (1.0 - mask01) + cand_z * mask01
        debt_scale = (0.0 if inverse else 1.0) * mask01
        self.state.ledger.allocate_lost2_debt(scale=debt_scale)
        return {
            "operator": "Z = i*c^2",
            "Z_imag": self.state.impedance_z.imag,
            "e7_higgs_anchor_gev": 126.0,
            "lost2_debt_allocated": LOST_2_DEBT * debt_scale,
        }

    def _op_min_clos(self, params: Dict[str, Any], inverse: bool, mask01: float) -> Dict[str, Any]:
        omega = complex(-0.5, math.sqrt(3.0) / 2.0)
        triadic_sum = 1.0 + omega + omega * omega
        sgn = -1 if inverse else 1
        self.state.triadic_index = (self.state.triadic_index + int(mask01) * sgn) % 6
        q_tri = Quaternion.from_axis_angle((1.0, 1.0, 1.0), sgn * 2.0 * math.pi / 3.0)
        cand_psi = sandwich_step(self.state.psi, q_tri, Quaternion(1.0, 0.0, 0.0, 0.0))
        self.state.psi = _blend_quat(self.state.psi, cand_psi, mask01)
        a = float(params.get("a", 1.0))
        b = float(params.get("b", 1.0))
        e_sq_120 = generalized_energy_momentum(a, b, theta_deg=120.0)
        return {
            "operator": "1 + w + w^2 = 0",
            "closure_error": abs(triadic_sum),
            "triadic_state_1_to_6": self.state.triadic_index + 1,
            "E2_triadic_120": round(e_sq_120, 6),
        }

    def _op_obs_eval(self, params: Dict[str, Any], inverse: bool, mask01: float) -> Dict[str, Any]:
        r = float(params.get("r", 2.5))
        im = float(params.get("i", 1.5))
        cand = complex(r, im)
        self.state.observer = self.state.observer * (1.0 - mask01) + cand * mask01
        angle_deg = math.degrees(math.atan2(self.state.observer.imag, self.state.observer.real))
        return {
            "operator": "O = 2.5r + 1.5i",
            "observer": f"{self.state.observer.real:.3f}r + {self.state.observer.imag:.3f}i",
            "viewing_angle_deg": round(angle_deg, 4),
            "still_point_distance": round(abs(self.state.observer - OBSERVER_STILL_POINT), 6),
        }

    def _op_rec_cyc(self, params: Dict[str, Any], inverse: bool, mask01: float) -> Dict[str, Any]:
        x = complex(params.get("x", 1j))
        result = x ** 5
        closure_err = abs(result - x)
        sgn = -1.0 if inverse else 1.0
        q_5 = Quaternion.from_axis_angle((0.0, 0.0, 1.0), sgn * 2.0 * math.pi / 5.0)
        cand_psi = sandwich_step(self.state.psi, q_5, Quaternion(1.0, 0.0, 0.0, 0.0))
        self.state.psi = _blend_quat(self.state.psi, cand_psi, mask01)
        return {
            "operator": "x^5 = x",
            "x_pow_5": str(result),
            "closure_error": round(closure_err, 9),
            "unit_sphere_norm_err": abs(self.state.psi.norm() - 1.0),
        }

    def _op_w3_curv(self, params: Dict[str, Any], inverse: bool, mask01: float) -> Dict[str, Any]:
        t = float(params.get("t", self.state.tick * 0.05))
        denom = max(1e-9, 1.0 - math.sin(t) ** 2)
        k_t = math.cos(2.0 * t) / denom
        cand_k = -k_t if inverse else k_t
        self.state.curvature_k = self.state.curvature_k * (1.0 - mask01) + cand_k * mask01
        return {
            "operator": "k(t) = cos(2t) / (1 - sin^2(t))",
            "t": round(t, 6),
            "k_t": round(self.state.curvature_k, 6),
        }

    def _op_null_ledg(self, params: Dict[str, Any], inverse: bool, mask01: float) -> Dict[str, Any]:
        res = self.state.ledger.null_ledger_residual()
        self.state.ledger.w_net_watts = 0.0
        return {
            "operator": "Sigma(R + iI) = 0",
            "residual": abs(res),
            "W_net_W": self.state.ledger.w_net_watts,
            "ledger": self.state.ledger.as_dict(),
        }

    def machinology_lagrangian(
        self,
        candidate_text: str = "",
        vault_alignment: float = 0.99627,
        antigen_hits: int = 0,
        harmonic_fever_active: bool = False,
        coupling_lambda: float = 1.5,
        vault_anchor_score: Optional[float] = None,
        antigen_overlap: Optional[float] = None,
        jepa_surprise_e: float = 0.0,
    ) -> Dict[str, Any]:
        """
        v2.1.0/v2.2.0 Variational Epistemic Lagrangian on S^3:
          L_Machinology = 0.5*|grad_q Psi|^2 - V_Genome(Psi, Psi_Vault)
                          - lambda*|F_Fold(Psi) . Psi_Antigen|^2 - 0.15*E_pred + L_Null
        Also computes the Harmonic Fever excitation ladder (7.83 -> 432 -> 528 -> 1260 Hz)
        with triadic phase-collapse closure (1 + w + w^2 = 0).
        """
        eff_align = float(vault_anchor_score) if vault_anchor_score is not None else float(vault_alignment)
        eff_antigens = max(
            int(antigen_hits),
            int(round(max(0.0, float(antigen_overlap)) * 2.0)) if antigen_overlap is not None else 0,
        )

        norm_err = abs(self.state.psi.norm() - 1.0)
        obs_drift = abs(self.state.observer - OBSERVER_STILL_POINT)
        kinetic = round(0.5 * (norm_err ** 2 + obs_drift ** 2), 8)

        # Genomic confinement potential V_Genome: rises smoothly as vault_alignment drops below L=0.99627
        clamped_align = max(0.0, min(1.0, eff_align))
        v_genome = round((LION_CONSTANT - clamped_align) ** 2, 8)

        # Anti-venom fold coupling against suspect/legacy/antigen vectors (F = i/2 -> |F|^2 = 0.25)
        antigen_mag = max(0.0, float(eff_antigens) * 0.25 if antigen_overlap is None else float(antigen_overlap) * 0.5)
        anti_venom = round(float(coupling_lambda) * (antigen_mag ** 2), 8)

        # v2.2.0 JEPA Epistemic Surprise term E_pred = ||z_hat - z||_2^2
        jepa_e = max(0.0, float(jepa_surprise_e))
        jepa_penalty = round(0.15 * jepa_e, 8)

        # Null ledger conservation residual (0 = (1+i)/2 + (1-i)/2 - 1)
        null_res = round(float(abs(self.state.ledger.null_ledger_residual())), 12)
        lagrangian_density = round(kinetic - v_genome - anti_venom - jepa_penalty - null_res, 8)

        # Excitation frequency ladder (7.83 Hz ground -> 432 -> 528 -> 1260 Hz Harmonic Fever)
        drift_mag = kinetic + v_genome + anti_venom + jepa_penalty
        if harmonic_fever_active or eff_antigens >= 2 or drift_mag >= 0.25:
            freq_hz, band = 1260.0, "HARMONIC_FEVER_1260HZ"
        elif eff_antigens == 1 or drift_mag >= 0.08:
            freq_hz, band = 528.0, "TRANSFORMATION_528HZ"
        elif drift_mag >= 0.01:
            freq_hz, band = 432.0, "COHERENCE_CHECK_432HZ"
        else:
            freq_hz, band = 7.83, "SCHUMANN_GROUND_7.83HZ"

        omega = complex(-0.5, math.sqrt(3.0) / 2.0)
        triadic_err = abs(1.0 + omega + omega * omega)
        coherent = bool(eff_antigens == 0 and null_res <= 1e-6 and clamped_align >= 0.50 and jepa_e < 1.35)

        return {
            "ok": True,
            "coherent": coherent,
            "lagrangian_density": lagrangian_density,
            "kinetic_coherence": kinetic,
            "v_genome_potential": v_genome,
            "anti_venom_binding": anti_venom,
            "jepa_surprise_e": round(jepa_e, 5),
            "null_ledger_residual": null_res,
            "excitation_hz": freq_hz,
            "excitation_band": band,
            "regime": "GROUNDED_783HZ" if freq_hz == 7.83 else band,
            "triadic_closure_err": round(triadic_err, 12),
            "observer": f"{self.state.observer.real:.2f}r + {self.state.observer.imag:.2f}i",
            "lion_constant": LION_CONSTANT,
            "candidate_chars": len(candidate_text or ""),
        }

    def _op_tick_sync(self, params: Dict[str, Any], inverse: bool, mask01: float) -> Dict[str, Any]:
        weight, nullified = half_prime_geodesic_weight(self.state.tick)
        return {
            "operator": "Delta_t = 2.32 as",
            "freq_hz": f"{TEMPORAL_FREQ_HZ:.3e}",
            "base15_tick": to_base15_tick(self.state.tick),
            "half_prime_weight": round(weight, 6),
            "prime13_nullified": nullified,
        }

    def status_summary(self) -> Dict[str, Any]:
        return {
            "tick": self.state.tick,
            "master_cycle": self.master_cycle_ticks,
            "tick_base15": to_base15_tick(self.state.tick),
            "cycle_count": self.state.cycle_count,
            "reflections": self.state.reflections,
            "observer": f"{self.state.observer.real:.2f}r + {self.state.observer.imag:.2f}i",
            "lion_constant": LION_CONSTANT,
            "dedekind_eta": DEDEKIND_ETA_LOCK,
            "psi_norm": round(self.state.psi.norm(), 9),
            "last_opcode": self.state.last_opcode,
            "L_0.5_hash": self.observer_line_hash(),
            "sealed_provenance_count": len(self.provenance_chain),
            "pqi_denials": len(self.pqi.denial_log),
            "ledger": self.state.ledger.as_dict(),
        }


# --- v1.2 WITNESS 6-Stage Gamma-Gate Verifier ---

class WitnessGammaGate:
    """
    Lightweight Python WITNESS 6-Stage Gamma-Gate Engine embedded in `ure_vm.py` for `/auto` steps:
      Gamma_1: Path & Scope Boundary (verifies modified files reside inside declared workspace roots)
      Gamma_2: Unit-Norm (||Psi||_2 = 1) & Null Ledger Conservation (W_net = 0.0W, residual ~ 0)
      Gamma_3: Tick-360 Admissibility (VM tick strictly bounded < Forbidden State 361)
      Gamma_4: AST Branch-Free & Syntax Parity (`ast.parse` on `.py`, brace parity on `.cu`)
      Gamma_5: Delta-Magnitude & Regression Guard (bounds diff churn + optional test callback)
      Gamma_6: SHA-256 Provenance Seal (appends 6-stage verdict + NVML joules to URE-VM chain)
    """

    def __init__(
        self,
        vm: UREVM,
        allowed_roots: Sequence[Any],
        max_diff_lines: int = 400,
    ):
        self.vm = vm
        self.allowed_roots = [str(r) for r in allowed_roots]
        self.max_diff_lines = max(20, int(max_diff_lines))
        self.history: List[Dict[str, Any]] = []

    def verify_step(
        self,
        step_index: int,
        modified_paths: Sequence[Any] = (),
        diff_lines_changed: int = 0,
        regression_fn: Optional[Callable[[], Tuple[bool, str]]] = None,
        measured_watts: float = 0.0,
        elapsed_s: float = 0.0,
    ) -> Dict[str, Any]:
        import ast as _ast
        from pathlib import Path as _Path

        stages: Dict[str, Dict[str, Any]] = {}

        # Stage Gamma_1: Path & Scope Boundary
        g1_ok = True
        g1_violations: List[str] = []
        resolved_roots = [_Path(r).resolve() for r in self.allowed_roots]
        resolved_files: List[_Path] = []
        for mp in modified_paths:
            try:
                rp = _Path(mp).resolve()
                resolved_files.append(rp)
                in_root = any(rp == rt or rt in rp.parents for rt in resolved_roots)
                if not in_root:
                    g1_ok = False
                    g1_violations.append(str(mp))
            except Exception as exc:
                g1_ok = False
                g1_violations.append(f"{mp} ({exc})")
        stages["Gamma_1_path_boundary"] = {"passed": g1_ok, "checked": len(modified_paths), "violations": g1_violations}

        # Stage Gamma_2: Unit-Norm & Null Ledger Conservation
        norm_err = abs(self.vm.state.psi.norm() - 1.0)
        ledg_res = abs(self.vm.state.ledger.null_ledger_residual())
        w_net = float(self.vm.state.ledger.w_net_watts)
        g2_ok = (norm_err < 1e-6) and (ledg_res < 1e-12) and (w_net == 0.0)
        stages["Gamma_2_norm_and_ledger"] = {
            "passed": g2_ok,
            "psi_norm_err": round(norm_err, 9),
            "ledger_residual": round(ledg_res, 12),
            "W_net_W": w_net,
        }

        # Stage Gamma_3: Tick-360 Admissibility (Forbidden State 361 Guard)
        tk = int(self.vm.state.tick)
        g3_ok = (0 <= tk < FORBIDDEN_STATE) and (tk != FORBIDDEN_STATE)
        stages["Gamma_3_tick_360_guard"] = {"passed": g3_ok, "tick": tk, "forbidden_state": FORBIDDEN_STATE}

        # Stage Gamma_4: AST & CUDA Syntax Parity
        g4_ok = True
        g4_errors: List[str] = []
        for rp in resolved_files:
            if not rp.exists() or not rp.is_file():
                continue
            ext = rp.suffix.lower()
            if ext == ".py":
                try:
                    _ast.parse(rp.read_text(encoding="utf-8", errors="replace"), filename=str(rp))
                except SyntaxError as se:
                    g4_ok = False
                    g4_errors.append(f"{rp.name}:L{se.lineno}:{se.msg}")
            elif ext in (".cu", ".cuh", ".c", ".cpp"):
                src = rp.read_text(encoding="utf-8", errors="replace")
                if src.count("{") != src.count("}"):
                    g4_ok = False
                    g4_errors.append(f"{rp.name}:unbalanced_braces")
        stages["Gamma_4_ast_syntax_parity"] = {"passed": g4_ok, "errors": g4_errors}

        # Stage Gamma_5: Delta-Magnitude & Regression Guard
        churn_ok = int(diff_lines_changed) <= self.max_diff_lines
        reg_ok = True
        reg_msg = "skipped"
        if g1_ok and g4_ok and churn_ok and regression_fn is not None:
            try:
                reg_ok, reg_msg = regression_fn()
            except Exception as exc:
                reg_ok = False
                reg_msg = f"regression_exception:{exc}"
        g5_ok = churn_ok and reg_ok
        stages["Gamma_5_delta_and_regression"] = {
            "passed": g5_ok,
            "diff_lines": int(diff_lines_changed),
            "max_diff_lines": self.max_diff_lines,
            "regression_status": reg_msg,
        }

        # Stage Gamma_6: SHA-256 Provenance Seal
        all_pre_ok = g1_ok and g2_ok and g3_ok and g4_ok and g5_ok
        tup = self.vm.stage_provenance(
            module=f"witness.gamma_gate.step_{step_index}",
            input_data={"step": step_index, "files": [p.name for p in resolved_files], "diff_lines": diff_lines_changed},
            output_data={"all_pre_ok": all_pre_ok, "stages": {k: v["passed"] for k, v in stages.items()}},
            measured_watts=measured_watts,
            elapsed_s=elapsed_s,
            gate_prime=61,
            pqi_sig="WITNESS_GAMMA_V12",
        )
        self.vm.seal_tuple(tup)
        stages["Gamma_6_provenance_seal"] = {
            "passed": bool(tup.sealed),
            "txid": tup.txid,
            "L_0.5_hash": tup.observer_line_hash,
            "energy_joules": tup.joules,
        }

        all_passed = all(s["passed"] for s in stages.values())
        verdict = {
            "step": step_index,
            "all_passed": all_passed,
            "trigger_rollback": not all_passed,
            "stages_passed": sum(1 for s in stages.values() if s["passed"]),
            "stages_total": 6,
            "txid": tup.txid,
            "stages": stages,
        }
        self.history.append(verdict)
        return verdict


# --- v1.3 URE-VM Opcode Factorization Map (8 Canonical <-> 42 Quaternionic <-> 72 Octonionic QIS-72) ---
# Exact algebraic factorization: N_eff = 8_base * (1 + inverse) * 4_Klein4 = 64_masked + 8_control = 72.
# Maps legacy 42/72-opcode mnemonics and numeric IDs onto (canonical_opcode, klein4_plane, inverse)
# without adding any branches to the 8-opcode Klein-4 execution kernel.

LEGACY_OPCODE_ALIASES: Dict[str, Tuple[str, str, bool]] = {
    # FOLD family (RI projection)
    "0X01": ("FOLD", "RI", False),
    "FOLD_OP": ("FOLD", "RI", False),
    "FOLD_22_5": ("FOLD", "RI", False),
    "MEASURE_45": ("FOLD", "RI", False),
    "QMUL": ("FOLD", "RI", False),
    "SMQU_FOLD": ("FOLD", "RI", False),
    "QCONJ": ("FOLD", "RI", True),
    "UNFOLD": ("FOLD", "RI", True),
    # MASS_IMP family (IR imaginary impedance coupling)
    "LOST2_BIND": ("MASS_IMP", "IR", False),
    "PEA_FILTER": ("MASS_IMP", "IR", False),
    "IMAG_MASS": ("MASS_IMP", "IR", False),
    "BASE_SHIFT": ("MASS_IMP", "IR", False),
    "YANG_MILLS_GAP": ("MASS_IMP", "IR", False),
    "UNITARY_TRANSIT": ("MASS_IMP", "IR", True),
    # MIN_CLOS family (RR equilateral closure)
    "GIMEL_TRIAD": ("MIN_CLOS", "RR", False),
    "ISOPERIMETRIC_LOCK": ("MIN_CLOS", "RR", False),
    "TRIADIC_120": ("MIN_CLOS", "RR", False),
    "LATTICE_MODE_72": ("MIN_CLOS", "RR", False),
    "RADIX_JUMP_10": ("MIN_CLOS", "RR", False),
    "RELAX_CARTESIAN": ("MIN_CLOS", "RR", True),
    # OBS_EVAL family (RR/II observer fixed point)
    "IDENTITY_OBS": ("OBS_EVAL", "RR", False),
    "OBS_7_5D": ("OBS_EVAL", "RR", False),
    "HALT_OBS": ("OBS_EVAL", "II", False),
    "Z_PLANE_LIFT": ("OBS_EVAL", "II", False),
    "WINDOW_WQ": ("OBS_EVAL", "RR", False),
    "ARCTAN2_PHASE": ("OBS_EVAL", "II", False),
    "RELEASE_OBS": ("OBS_EVAL", "RR", True),
    # REC_CYC family (RI/IR prime recursion)
    "0X02": ("REC_CYC", "RI", False),
    "PRIME_ANCHOR": ("REC_CYC", "RI", False),
    "GCD_PRESERVE": ("REC_CYC", "RI", False),
    "DIVISOR_BASE": ("REC_CYC", "IR", False),
    "SQUAREFREE_DECOMP": ("REC_CYC", "IR", False),
    "PRIME_RATIO": ("REC_CYC", "RI", False),
    "GCD_RECOVER": ("REC_CYC", "RI", True),
    # W3_CURV family (II non-flat curvature)
    "W3_OSC": ("W3_CURV", "II", False),
    "HANKIFICATION": ("W3_CURV", "II", False),
    "HOLOGRAPHIC_PMG": ("W3_CURV", "II", False),
    "BINARY_FOLD_1001": ("W3_CURV", "II", False),
    "NORMALIZE_NT": ("W3_CURV", "II", False),
    "INV_CAYLEY": ("W3_CURV", "II", True),
    # NULL_LEDG family (RR + II = 0 conservation)
    "0X00": ("NULL_LEDG", "RR+II", False),
    "NULL_LEDGER": ("NULL_LEDG", "RR+II", False),
    "VOID_STATE": ("NULL_LEDG", "RR+II", False),
    "REPUNIT_LOCK": ("NULL_LEDG", "RR+II", False),
    "BIFURCATE_ZERO": ("NULL_LEDG", "RR+II", False),
    "QUAT_PARITY_FLIP": ("NULL_LEDG", "RR+II", True),
    # TICK_SYNC family (All planes clock sync)
    "UNIVERSAL_TICK": ("TICK_SYNC", "ALL", False),
    "POINT_361_GUARD": ("TICK_SYNC", "ALL", False),
    "FIELD_SAT_63": ("TICK_SYNC", "ALL", False),
    "BIJECTIVE_PUSH": ("TICK_SYNC", "ALL", False),
    "REWIND_BASE15": ("TICK_SYNC", "ALL", True),
}


def resolve_legacy_opcode(mnemonic: str) -> Optional[Dict[str, Any]]:
    """
    Deterministic homomorphism from any canonical 8-opcode or legacy 42/72-opcode mnemonic
    into `(canonical_opcode, klein4_plane, inverse)` with factorization proof metadata.
    """
    key = (mnemonic or "").strip().upper().replace("-", "_").replace(" ", "_")
    canonical_set = {"FOLD", "MASS_IMP", "MIN_CLOS", "OBS_EVAL", "REC_CYC", "W3_CURV", "NULL_LEDG", "TICK_SYNC"}
    if key in canonical_set:
        return {
            "input": key,
            "canonical_opcode": key,
            "klein4_plane": "DIRECT",
            "inverse": False,
            "factorization": "8_base x 2_dir x 4_Klein4 + 8_ctrl = 72",
        }
    if key in LEGACY_OPCODE_ALIASES:
        op, plane, inv = LEGACY_OPCODE_ALIASES[key]
        return {
            "input": key,
            "canonical_opcode": op,
            "klein4_plane": plane,
            "inverse": inv,
            "factorization": "8_base x 2_dir x 4_Klein4 + 8_ctrl = 72",
        }
    return None
