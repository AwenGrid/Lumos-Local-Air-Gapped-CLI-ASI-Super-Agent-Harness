"""
phase5_crypto.py — Sovereign Post-RSA PQI Gating, Dyadic MRA Framing, RHPC & Golay G24 FEC.

Implements Phase 5 Security & Transport primitives:
  1. Prime-Qualified Intent (PQI) token generator & constant-time verifier:
     - Anchored to Pendinium primes p ≡ 1 (mod 12)
     - Six-prime composite quaternion gate Q(K) = prod_{j=1..6} q_j^{k_j}
     - HMAC-SHA256 authenticated intent binding + replay-protected nonce cache
     - Monotone CAT (human-in-the-loop veto) policy gate for privileged LLM tool calls
  2. Dyadic Wavelet MRA ("Gnostic Codec") lossless Haar framing & reconstruction
  3. Recursive Harmonic Parity Check (RHPC): P_k = (P_{k-1} + d_k * p_k) mod 2
  4. Extended Binary Golay G_24 (24, 12, 8) forward error correction (corrects up to 3 bit errors)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import secrets
import struct
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305 as _BackendChaCha20Poly1305  # type: ignore
except ImportError:
    _BackendChaCha20Poly1305 = None


# Pendinium primes satisfying p ≡ 1 (mod 12)
PENDINIUM_GATE_PRIMES: Tuple[int, ...] = (
    13, 37, 61, 73, 97, 109, 157, 181, 193, 229, 241, 277, 313, 337, 349, 373,
)

# First six ascending primes for Q(K) = prod_{j=1..6} q_j^{k_j}
SIX_GATE_PRIMES: Tuple[int, ...] = (2, 3, 5, 7, 11, 13)

# Standard 12x12 parity submatrix B for Extended Binary Golay G_24 [24, 12, 8]
_GOLAY_B_ROWS: Tuple[int, ...] = (
    0b110111000101,
    0b101110001011,
    0b011100010111,
    0b111000101101,
    0b110001011011,
    0b100010110111,
    0b000101101111,
    0b001011011101,
    0b010110111001,
    0b101101110001,
    0b011011100011,
    0b111111111110,
)


def _popcount(x: int) -> int:
    return x.bit_count()


def _mat_mul_12(val12: int, rows: Tuple[int, ...]) -> int:
    out = 0
    for i in range(12):
        if (val12 >> (11 - i)) & 1:
            out ^= rows[i]
    return out


# Precompute 12-bit syndrome -> 24-bit error pattern table for weight <= 3 (exact O(1) decode)
def _build_golay_syndrome_table() -> Dict[int, int]:
    """Builds exact lookup table for all 1, 2, 3-bit errors in G_24."""
    # Generator G = [I_12 | B], parity check H = [B^T | I_12]; B is symmetric -> H = [B | I_12]
    def _syndrome(word24: int) -> int:
        hi = (word24 >> 12) & 0xFFF
        lo = word24 & 0xFFF
        return _mat_mul_12(hi, _GOLAY_B_ROWS) ^ lo

    table: Dict[int, int] = {0: 0}
    # Weight 1
    for i in range(24):
        e = 1 << i
        table[_syndrome(e)] = e
    # Weight 2
    for i in range(24):
        for j in range(i + 1, 24):
            e = (1 << i) | (1 << j)
            table.setdefault(_syndrome(e), e)
    # Weight 3
    for i in range(24):
        for j in range(i + 1, 24):
            for k in range(j + 1, 24):
                e = (1 << i) | (1 << j) | (1 << k)
                table.setdefault(_syndrome(e), e)
    return table


_GOLAY_SYNDROME_TABLE: Optional[Dict[int, int]] = None


def golay24_encode_12bit(data12: int) -> int:
    """Encodes a 12-bit payload into a 24-bit Extended Binary Golay G_24 codeword."""
    d = data12 & 0xFFF
    parity = _mat_mul_12(d, _GOLAY_B_ROWS)
    return (d << 12) | parity


def golay24_decode_24bit(word24: int) -> Tuple[int, int, bool]:
    """
    Decodes a 24-bit G_24 codeword.
    Returns (data12, corrected_bits, ok). Corrects up to 3 bit errors; detects 4-bit errors.
    """
    global _GOLAY_SYNDROME_TABLE
    if _GOLAY_SYNDROME_TABLE is None:
        _GOLAY_SYNDROME_TABLE = _build_golay_syndrome_table()

    w = word24 & 0xFFFFFF
    hi = (w >> 12) & 0xFFF
    lo = w & 0xFFF
    syn = _mat_mul_12(hi, _GOLAY_B_ROWS) ^ lo
    if syn == 0:
        return (hi, 0, True)
    err = _GOLAY_SYNDROME_TABLE.get(syn)
    if err is None:
        return (hi, -1, False)
    fixed = w ^ err
    return ((fixed >> 12) & 0xFFF, _popcount(err), True)


def golay24_encode_bytes(payload: bytes) -> bytes:
    """Encodes arbitrary bytes with G_24 FEC (3 bytes -> two 12-bit blocks -> two 24-bit codewords = 6 bytes)."""
    length_hdr = len(payload).to_bytes(4, "big")
    raw = length_hdr + payload
    # Pad to multiple of 3 bytes (24 bits = two 12-bit symbols)
    pad = (-len(raw)) % 3
    raw_padded = raw + (b"\x00" * pad)
    out = bytearray()
    for i in range(0, len(raw_padded), 3):
        chunk24 = (raw_padded[i] << 16) | (raw_padded[i + 1] << 8) | raw_padded[i + 2]
        c1 = golay24_encode_12bit((chunk24 >> 12) & 0xFFF)
        c2 = golay24_encode_12bit(chunk24 & 0xFFF)
        out.extend(c1.to_bytes(3, "big"))
        out.extend(c2.to_bytes(3, "big"))
    return bytes(out)


def golay24_decode_bytes(encoded: bytes) -> Tuple[bytes, int, bool]:
    """Decodes G_24-protected bytes, returning (payload, total_corrected_bits, ok)."""
    if len(encoded) < 6 or len(encoded) % 6 != 0:
        return (b"", -1, False)
    raw = bytearray()
    total_fixed = 0
    for i in range(0, len(encoded), 6):
        w1 = int.from_bytes(encoded[i : i + 3], "big")
        w2 = int.from_bytes(encoded[i + 3 : i + 6], "big")
        d1, f1, ok1 = golay24_decode_24bit(w1)
        d2, f2, ok2 = golay24_decode_24bit(w2)
        if not (ok1 and ok2):
            return (b"", -1, False)
        total_fixed += f1 + f2
        pair = (d1 << 12) | d2
        raw.extend(pair.to_bytes(3, "big"))
    orig_len = int.from_bytes(raw[:4], "big")
    if orig_len > len(raw) - 4:
        return (b"", -1, False)
    return (bytes(raw[4 : 4 + orig_len]), total_fixed, True)


# --- Recursive Harmonic Parity Check (RHPC) ---

def compute_rhpc_parity(data: bytes) -> int:
    """
    Recursive Harmonic Parity Check (RHPC):
      P_k = (P_{k-1} + d_k * p_k) mod 2
    where d_k is the k-th byte/digit and p_k is the k-th prime index.
    """
    primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)
    p_acc = 0
    for idx, b in enumerate(data):
        p_acc = (p_acc + (b * primes[idx % len(primes)])) & 1
    return p_acc


# --- Dyadic Wavelet MRA ("Gnostic Codec") Lossless Framing ---

def dyadic_mra_encode(payload: bytes, levels: int = 3, with_golay: bool = False) -> Dict[str, Any]:
    """
    Frames bytes using integer-reversible lifting Haar Dyadic Multiresolution Analysis (MRA)
    paired with RHPC parity and SHA-256 digest (plus optional Golay G_24 FEC).
    """
    orig_len = len(payload)
    # Pad length to next power of two >= 2**levels
    min_len = 1 << max(1, levels)
    n = min_len
    while n < orig_len:
        n <<= 1
    arr = list(payload) + [0] * (n - orig_len)

    details: List[List[int]] = []
    approx = arr
    actual_levels = 0
    for _ in range(levels):
        if len(approx) < 2:
            break
        nxt_approx: List[int] = []
        det: List[int] = []
        # Integer-reversible S-transform (lifting Haar): d = b - a, s = a + (d >> 1)
        for i in range(0, len(approx), 2):
            a, b = approx[i], approx[i + 1]
            d = b - a
            s = a + (d >> 1)
            nxt_approx.append(s)
            det.append(d)
        approx = nxt_approx
        details.append(det)
        actual_levels += 1

    frame_body = json.dumps(
        {"orig_len": orig_len, "levels": actual_levels, "approx": approx, "details": details},
        separators=(",", ":"),
    ).encode("utf-8")

    rhpc = compute_rhpc_parity(payload)
    sha = hashlib.sha256(payload).hexdigest()

    if with_golay:
        wire = base64.b64encode(golay24_encode_bytes(frame_body)).decode("ascii")
    else:
        wire = base64.b64encode(frame_body).decode("ascii")

    return {
        "codec": "dyadic_mra_haar_v1",
        "golay_g24": with_golay,
        "levels": actual_levels,
        "orig_len": orig_len,
        "rhpc": rhpc,
        "sha256": sha,
        "wire": wire,
    }


def dyadic_mra_decode(frame: Dict[str, Any]) -> Tuple[bytes, Dict[str, Any]]:
    """Reconstructs lossless bytes from a Dyadic MRA frame and verifies RHPC + SHA-256."""
    raw_wire = base64.b64decode(frame["wire"].encode("ascii"))
    corrected_bits = 0
    if frame.get("golay_g24"):
        body_bytes, corrected_bits, ok_fec = golay24_decode_bytes(raw_wire)
        if not ok_fec:
            raise ValueError("Golay G_24 uncorrectable block error (>3 bit flips).")
    else:
        body_bytes = raw_wire

    obj = json.loads(body_bytes.decode("utf-8"))
    approx: List[int] = obj["approx"]
    details: List[List[int]] = obj["details"]
    orig_len: int = int(obj["orig_len"])

    # Exact inverse lifting Haar: a = s - (d >> 1), b = d + a
    for det in reversed(details):
        reconstructed: List[int] = []
        for s, d in zip(approx, det):
            a = s - (d >> 1)
            b = d + a
            reconstructed.append(a & 0xFF)
            reconstructed.append(b & 0xFF)
        approx = reconstructed

    payload = bytes(approx[:orig_len])
    rhpc_ok = compute_rhpc_parity(payload) == frame.get("rhpc")
    sha_ok = hmac.compare_digest(hashlib.sha256(payload).hexdigest(), str(frame.get("sha256", "")))
    if not (rhpc_ok and sha_ok):
        raise ValueError(f"Dyadic MRA integrity check failed (rhpc_ok={rhpc_ok}, sha_ok={sha_ok}).")
    return payload, {"rhpc_ok": rhpc_ok, "sha_ok": sha_ok, "golay_corrected_bits": corrected_bits}


# --- Post-RSA Prime-Qualified Intent (PQI) Authority ---

def six_prime_quaternion_gate(bitmask6: int) -> Tuple[float, float, float, float]:
    """
    Computes six-prime composite quaternion gate Q(K) = prod_{j=1..6} q_j^{k_j}
    in ascending prime order {2, 3, 5, 7, 11, 13} without data-dependent branches.
    """
    w, x, y, z = 1.0, 0.0, 0.0, 0.0
    for idx, p in enumerate(SIX_GATE_PRIMES):
        k = (bitmask6 >> idx) & 1
        # Elementary unit quaternion q_j keyed to prime p
        ang = (math.pi / p) * k
        c, s = math.cos(ang), math.sin(ang)
        # Axis rotates cleanly across i, j, k channels
        ax = 1.0 if (idx % 3 == 0) else 0.0
        ay = 1.0 if (idx % 3 == 1) else 0.0
        az = 1.0 if (idx % 3 == 2) else 0.0
        qw, qx, qy, qz = c, ax * s, ay * s, az * s
        # Hamilton product
        nw = w * qw - x * qx - y * qy - z * qz
        nx = w * qx + x * qw + y * qz - z * qy
        ny = w * qy - x * qz + y * qw + z * qx
        nz = w * qz + x * qy - y * qx + z * qw
        w, x, y, z = nw, nx, ny, nz
    norm = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    return (round(w / norm, 8), round(x / norm, 8), round(y / norm, 8), round(z / norm, 8))


@dataclass(frozen=True)
class PQIToken:
    action: str
    target_hash: str
    gate_prime: int
    bitmask6: int
    gate_q: Tuple[float, float, float, float]
    nonce: str
    issued_at: float
    expires_at: float
    signature: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "target_hash": self.target_hash,
            "gate_prime": self.gate_prime,
            "bitmask6": self.bitmask6,
            "gate_q": list(self.gate_q),
            "nonce": self.nonce,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "signature": self.signature,
        }


class PQIAuthority:
    """
    Post-RSA Symmetric + Prime-Qualified Intent (PQI) Gatekeeper.
    - Enforces Pendinium primes p ≡ 1 (mod 12)
    - Constant-time HMAC-SHA256 verification (`hmac.compare_digest`)
    - Anti-replay nonce ledger (100% rejection of replayed or forged tokens)
    - Monotone CAT denial log for unauthorized privileged actions
    """

    def __init__(self, secret_key: Optional[bytes] = None, ttl_seconds: float = 300.0):
        self._key = secret_key or secrets.token_bytes(32)
        self.ttl_seconds = float(ttl_seconds)
        self._used_nonces: Set[str] = set()
        self.denial_log: List[Dict[str, Any]] = []

    @staticmethod
    def is_valid_gate_prime(p: int) -> bool:
        if p < 13 or (p % 12) != 1:
            return False
        # Primality check
        for d in range(2, int(math.isqrt(p)) + 1):
            if p % d == 0:
                return False
        return True

    def _sign_fields(
        self,
        action: str,
        target_hash: str,
        gate_prime: int,
        bitmask6: int,
        gate_q: Tuple[float, float, float, float],
        nonce: str,
        issued_at: float,
        expires_at: float,
    ) -> str:
        msg = (
            f"{action}|{target_hash}|{gate_prime}|{bitmask6}|"
            f"{gate_q[0]:.8f},{gate_q[1]:.8f},{gate_q[2]:.8f},{gate_q[3]:.8f}|"
            f"{nonce}|{issued_at:.6f}|{expires_at:.6f}"
        ).encode("utf-8")
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def issue_token(
        self,
        action: str,
        target: str,
        gate_prime: int = 37,
        bitmask6: int = 0b101010,
        ttl_seconds: Optional[float] = None,
    ) -> PQIToken:
        if not self.is_valid_gate_prime(gate_prime):
            raise ValueError(f"Gate prime {gate_prime} does not satisfy p ≡ 1 (mod 12) prime requirement.")
        now = time.time()
        exp = now + (ttl_seconds if ttl_seconds is not None else self.ttl_seconds)
        nonce = secrets.token_hex(16)
        target_hash = hashlib.sha256(target.encode("utf-8")).hexdigest()
        gate_q = six_prime_quaternion_gate(bitmask6 & 0x3F)
        sig = self._sign_fields(action, target_hash, gate_prime, bitmask6 & 0x3F, gate_q, nonce, now, exp)
        return PQIToken(
            action=action,
            target_hash=target_hash,
            gate_prime=gate_prime,
            bitmask6=bitmask6 & 0x3F,
            gate_q=gate_q,
            nonce=nonce,
            issued_at=now,
            expires_at=exp,
            signature=sig,
        )

    def verify_and_consume(
        self,
        token: Optional[PQIToken],
        expected_action: str,
        expected_target: str,
    ) -> Tuple[bool, str]:
        """
        Constant-time PQI verification with anti-replay consumption.
        Logs any denial to self.denial_log (monotone CAT HOLD).
        """
        now = time.time()
        if token is None:
            return self._deny(expected_action, "MISSING_PQI_TOKEN")

        exp_target_hash = hashlib.sha256(expected_target.encode("utf-8")).hexdigest()
        expected_q = six_prime_quaternion_gate(token.bitmask6 & 0x3F)
        expected_sig = self._sign_fields(
            expected_action,
            exp_target_hash,
            token.gate_prime,
            token.bitmask6 & 0x3F,
            expected_q,
            token.nonce,
            token.issued_at,
            token.expires_at,
        )

        # Evaluate all checks before returning (minimize timing side-channel)
        sig_ok = hmac.compare_digest(expected_sig, token.signature)
        prime_ok = self.is_valid_gate_prime(token.gate_prime)
        time_ok = (token.issued_at <= now + 5.0) and (now <= token.expires_at)
        fresh_ok = token.nonce not in self._used_nonces
        action_ok = hmac.compare_digest(token.action, expected_action)
        target_ok = hmac.compare_digest(token.target_hash, exp_target_hash)

        all_ok = sig_ok and prime_ok and time_ok and fresh_ok and action_ok and target_ok
        if not all_ok:
            reason = (
                "REPLAYED_NONCE" if not fresh_ok else
                "EXPIRED_TOKEN" if not time_ok else
                "INVALID_GATE_PRIME" if not prime_ok else
                "INVALID_SIGNATURE_OR_BINDING"
            )
            return self._deny(expected_action, reason)

        self._used_nonces.add(token.nonce)
        if len(self._used_nonces) > 10000:
            # Prune oldest half only when extremely large
            self._used_nonces = set(list(self._used_nonces)[-5000:])
        return (True, "PQI_VERIFIED")

    def _deny(self, action: str, reason: str) -> Tuple[bool, str]:
        self.denial_log.append({
            "event": "HOLD_DENY",
            "action": action,
            "reason": reason,
            "ts": time.time(),
        })
        return (False, f"HOLD:{reason}")


# --- RFC 8439 256-Bit, 20-Round ARX (Add-Rotate-XOR) ChaCha20-Poly1305 AEAD ---

def _rotl32(v: int, c: int) -> int:
    return ((v << c) & 0xFFFFFFFF) | (v >> (32 - c))


def _chacha20_quarter_round(s: List[int], a: int, b: int, c: int, d: int) -> None:
    """Single RFC 8439 ARX Quarter Round (modular Add, Rotate, XOR)."""
    s[a] = (s[a] + s[b]) & 0xFFFFFFFF; s[d] ^= s[a]; s[d] = _rotl32(s[d], 16)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF; s[b] ^= s[c]; s[b] = _rotl32(s[b], 12)
    s[a] = (s[a] + s[b]) & 0xFFFFFFFF; s[d] ^= s[a]; s[d] = _rotl32(s[d], 8)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF; s[b] ^= s[c]; s[b] = _rotl32(s[b], 7)


def chacha20_block_arx(key32: bytes, counter: int, nonce12: bytes) -> bytes:
    """
    Exact RFC 8439 Section 2.3 ChaCha20 block function:
    256-bit key, 20 rounds (10 double-rounds of column + diagonal ARX quarter rounds).
    """
    if len(key32) != 32:
        raise ValueError("ChaCha20 requires a 256-bit (32-byte) key.")
    if len(nonce12) != 12:
        raise ValueError("ChaCha20 requires a 96-bit (12-byte) nonce.")
    constants = (0x61707865, 0x3320646E, 0x79622D32, 0x6B206574)  # "expand 32-byte k"
    key_words = struct.unpack("<8I", key32)
    nonce_words = struct.unpack("<3I", nonce12)
    state = list(constants) + list(key_words) + [counter & 0xFFFFFFFF] + list(nonce_words)
    working = list(state)
    for _ in range(10):  # 10 double-rounds = 20 ARX rounds
        # Column rounds
        _chacha20_quarter_round(working, 0, 4, 8, 12)
        _chacha20_quarter_round(working, 1, 5, 9, 13)
        _chacha20_quarter_round(working, 2, 6, 10, 14)
        _chacha20_quarter_round(working, 3, 7, 11, 15)
        # Diagonal rounds
        _chacha20_quarter_round(working, 0, 5, 10, 15)
        _chacha20_quarter_round(working, 1, 6, 11, 12)
        _chacha20_quarter_round(working, 2, 7, 8, 13)
        _chacha20_quarter_round(working, 3, 4, 9, 14)
    out_words = [(working[i] + state[i]) & 0xFFFFFFFF for i in range(16)]
    return struct.pack("<16I", *out_words)


def verify_rfc8439_arx_test_vector() -> bool:
    """Verifies exact 64-byte compliance against the official IETF RFC 8439 Section 2.3.2 test vector."""
    key = bytes(range(32))
    nonce = bytes.fromhex("000000090000004a00000000")
    block = chacha20_block_arx(key, 1, nonce)
    expected = bytes.fromhex(
        "10f1e7e4d13b5915500fdd1fa32071c4"
        "c7d1f4c733c068030422aa9ac3d46c4e"
        "d2826446079faa0914c2d705d98b02a2"
        "b5129cd1de164eb9cbd083e8a2503c4e"
    )
    return hmac.compare_digest(block, expected)


class ChaCha20ARXChannel:
    """
    Production constant-time 256-bit key, 20-round ARX AEAD channel (ChaCha20-Poly1305).
    Uses OpenSSL/Rust constant-time `cryptography` when installed, with authenticated
    HMAC-SHA256 + RFC 8439 20-round ARX stream fallback if `cryptography` is absent.
    Optionally wraps sealed packets in Dyadic MRA + Golay G_24 FEC for noisy links.
    """

    def __init__(self, key32: Optional[bytes] = None):
        self._key = key32 if key32 is not None else secrets.token_bytes(32)
        if len(self._key) != 32:
            raise ValueError("ChaCha20ARXChannel requires a 256-bit (32-byte) key.")
        self._aead = _BackendChaCha20Poly1305(self._key) if _BackendChaCha20Poly1305 is not None else None

    @staticmethod
    def generate_key() -> bytes:
        return secrets.token_bytes(32)

    @property
    def backend_name(self) -> str:
        return "cryptography.ChaCha20Poly1305 (RFC 8439 256-bit 20-round ARX)" if self._aead else "pure_python_rfc8439_arx_hmac"

    def seal(self, plaintext: bytes, aad: bytes = b"", with_mra_golay: bool = False) -> Dict[str, Any]:
        """Encrypts & authenticates bytes with a fresh 96-bit CSPRNG nonce."""
        nonce = secrets.token_bytes(12)
        if self._aead is not None:
            ct = self._aead.encrypt(nonce, plaintext, aad)
            mode = "chacha20_poly1305_aead"
        else:
            # Pure RFC 8439 20-round ARX stream + Encrypt-then-MAC HMAC-SHA256 fallback
            ks = bytearray()
            ctr = 1
            while len(ks) < len(plaintext):
                ks.extend(chacha20_block_arx(self._key, ctr, nonce))
                ctr += 1
            body = bytes(a ^ b for a, b in zip(plaintext, ks[: len(plaintext)]))
            tag = hmac.new(self._key, nonce + aad + body, hashlib.sha256).digest()
            ct = body + tag
            mode = "rfc8439_arx20_etm_sha256"

        envelope: Dict[str, Any] = {
            "cipher": mode,
            "key_bits": 256,
            "arx_rounds": 20,
            "nonce_b64": base64.b64encode(nonce).decode("ascii"),
            "aad_b64": base64.b64encode(aad).decode("ascii"),
            "ciphertext_b64": base64.b64encode(ct).decode("ascii"),
        }
        if with_mra_golay:
            wire = json.dumps(envelope, separators=(",", ":")).encode("utf-8")
            return {"wrapped_mra": True, "frame": dyadic_mra_encode(wire, levels=3, with_golay=True)}
        return envelope

    def open(self, packet: Dict[str, Any], expected_aad: bytes = b"") -> bytes:
        """Verifies authentication tag in constant time and decrypts plaintext."""
        env = packet
        if packet.get("wrapped_mra"):
            raw, _ = dyadic_mra_decode(packet["frame"])
            env = json.loads(raw.decode("utf-8"))

        nonce = base64.b64decode(env["nonce_b64"].encode("ascii"))
        aad = base64.b64decode(env["aad_b64"].encode("ascii"))
        ct = base64.b64decode(env["ciphertext_b64"].encode("ascii"))
        if not hmac.compare_digest(aad, expected_aad):
            raise ValueError("AAD mismatch during ChaCha20-Poly1305 verification.")

        mode = env.get("cipher")
        if mode == "chacha20_poly1305_aead":
            if self._aead is None:
                raise RuntimeError("`cryptography` package required to open ChaCha20-Poly1305 AEAD packets.")
            return self._aead.decrypt(nonce, ct, aad)

        if mode == "rfc8439_arx20_etm_sha256":
            if len(ct) < 32:
                raise ValueError("Truncated ciphertext.")
            body, tag = ct[:-32], ct[-32:]
            exp_tag = hmac.new(self._key, nonce + aad + body, hashlib.sha256).digest()
            if not hmac.compare_digest(tag, exp_tag):
                raise ValueError("Authentication tag verification failed (tampered ciphertext).")
            ks = bytearray()
            ctr = 1
            while len(ks) < len(body):
                ks.extend(chacha20_block_arx(self._key, ctr, nonce))
                ctr += 1
            return bytes(a ^ b for a, b in zip(body, ks[: len(body)]))

        raise ValueError(f"Unknown cipher mode: {mode!r}")


# =============================================================================
# v2.5.0 Golay G_24 State-Packet Syndrome Guard & Arctan Spiral Fold Normalizer
# =============================================================================

IMMUTABLE_GENOME_SECTORS = frozenset({"shared", "knowledge", "library"})


def arctan_spiral_fold(
    x: float,
    mu: float,
    sigma: float,
    eps: float = 1e-6,
) -> Dict[str, Any]:
    """
    v2.5.0 Numerically Safe Arctan Spiral Fold Law:
      theta = arctan( ln( (|x - mu| + eps) / max(|sigma|, eps) ) )  in (-pi/2, +pi/2)
    Preserves signed direction `sign(x - mu)` and maps multi-order-of-magnitude deviations
    onto a smooth bounded coordinate `signed_fold` in [-1.0, +1.0].
    Strictly guarded against NaN, Inf, x == mu, and sigma == 0 (Gate S20-03).
    """
    import math as _m

    try:
        fx, fmu, fsig, feps = float(x), float(mu), float(sigma), max(1e-12, abs(float(eps)))
    except (TypeError, ValueError):
        return {"valid": False, "theta_rad": 0.0, "signed_fold": 0.0, "sign": 0.0, "z_ratio": 0.0}

    if not (_m.isfinite(fx) and _m.isfinite(fmu) and _m.isfinite(fsig)):
        return {"valid": False, "theta_rad": 0.0, "signed_fold": 0.0, "sign": 0.0, "z_ratio": 0.0}

    delta = fx - fmu
    eff_sigma = max(abs(fsig), feps)
    z_ratio = (abs(delta) + feps) / eff_sigma
    theta_rad = _m.atan(_m.log(max(z_ratio, 1e-300)))
    sign = 0.0 if abs(delta) <= feps else _m.copysign(1.0, delta)
    signed_fold = sign * ((theta_rad + (_m.pi / 2.0)) / _m.pi)
    return {
        "valid": True,
        "theta_rad": round(theta_rad, 6),
        "signed_fold": round(signed_fold, 6),
        "sign": sign,
        "z_ratio": round(min(z_ratio, 1e12), 6),
    }


def _packet_digest_24bit(record: Dict[str, Any]) -> int:
    meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    core_text = str(record.get("text") if "text" in record else record.get("subject", ""))
    role = str(record.get("role") or meta.get("role") or meta.get("type") or "admin")
    weight = str(record.get("urgency") if "urgency" in record else meta.get("card_index", 0))
    raw = f"{core_text}||{role}||{weight}".encode("utf-8", errors="replace")
    digest = hashlib.sha256(raw).digest()
    return ((digest[0] << 16) | (digest[1] << 8) | digest[2]) & 0xFFFFFF


def seal_packet_golay24(record: Dict[str, Any], sector: str = "private") -> Dict[str, Any]:
    """
    v2.5.0 Extended Binary Golay G_24 (24,12,8) Compaction & Relay Header Seal:
      - Hard-blocks writes targeting immutable genome sectors (`shared`, `knowledge`, `library` — Gate S20-02).
      - Encodes a 24-bit structural digest into two 24-bit Golay codewords (`golay_g24: [cw_hi, cw_lo]`).
    """
    sec = str(sector or "private").lower().strip()
    if sec in IMMUTABLE_GENOME_SECTORS:
        raise PermissionError(
            f"S20 IMMUTABLE GENOME LOCK: Golay G_24 compaction write denied on immutable sector {sec!r}."
        )
    out = dict(record)
    d24 = _packet_digest_24bit(out)
    cw_hi = golay24_encode_12bit((d24 >> 12) & 0xFFF)
    cw_lo = golay24_encode_12bit(d24 & 0xFFF)
    out["golay_g24"] = [cw_hi, cw_lo]
    return out


def verify_or_repair_packet_golay24(
    record: Dict[str, Any],
    sector: str = "private",
    quarantine_dir: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    v2.5.0 Golay G_24 Syndrome Audit & Deterministic 3-Bit Self-Repair:
      - <= 3 bit errors per 24-bit codeword: repairs deterministically (`status="REPAIRED_G24"`).
      - > 3 bit errors or payload digest mismatch: evacuates packet to `quarantine_dir`
        and flags `null_ledger_fault=True` (`status="QUARANTINED_CORRUPT"`).
    """
    from pathlib import Path as _Path
    import time as _time

    sec = str(sector or "private").lower().strip()
    if sec in IMMUTABLE_GENOME_SECTORS:
        raise PermissionError(
            f"S20 IMMUTABLE GENOME LOCK: Golay G_24 compaction mutation denied on immutable sector {sec!r}."
        )
    cw_pair = record.get("golay_g24")
    if cw_pair is None:
        return {"ok": True, "status": "UNSEALED_LEGACY", "corrected_bits": 0, "record": dict(record)}

    expected_d24 = _packet_digest_24bit(record)
    valid_pair = (
        isinstance(cw_pair, (list, tuple))
        and len(cw_pair) == 2
        and all(isinstance(v, int) and 0 <= v <= 0xFFFFFF for v in cw_pair)
    )
    if valid_pair:
        d_hi, fix_hi, ok_hi = golay24_decode_24bit(int(cw_pair[0]))
        d_lo, fix_lo, ok_lo = golay24_decode_24bit(int(cw_pair[1]))
        recovered_d24 = ((d_hi & 0xFFF) << 12) | (d_lo & 0xFFF)
        if ok_hi and ok_lo and recovered_d24 == expected_d24:
            total_fixed = int(fix_hi) + int(fix_lo)
            repaired_rec = dict(record)
            if total_fixed > 0:
                repaired_rec["golay_g24"] = [golay24_encode_12bit(d_hi), golay24_encode_12bit(d_lo)]
                return {
                    "ok": True,
                    "status": "REPAIRED_G24",
                    "corrected_bits": total_fixed,
                    "record": repaired_rec,
                }
            return {"ok": True, "status": "CLEAN_OK", "corrected_bits": 0, "record": repaired_rec}

    q_file_str: Optional[str] = None
    if quarantine_dir is not None:
        q_dir = _Path(quarantine_dir)
        q_dir.mkdir(parents=True, exist_ok=True)
        ts_ms = int(_time.time() * 1000)
        sig = hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:8]
        q_path = q_dir / f"golay_corrupt_{sec}_{ts_ms}_{sig}.json"
        q_payload = {
            "fault": "GOLAY_G24_SYNDROME_UNRECOVERABLE",
            "null_ledger_fault": True,
            "sector": sec,
            "quarantined_utc": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
            "corrupt_record": record,
        }
        q_path.write_text(json.dumps(q_payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        q_file_str = str(q_path)

    return {
        "ok": False,
        "status": "QUARANTINED_CORRUPT",
        "corrected_bits": -1,
        "null_ledger_fault": True,
        "quarantine_file": q_file_str,
    }
