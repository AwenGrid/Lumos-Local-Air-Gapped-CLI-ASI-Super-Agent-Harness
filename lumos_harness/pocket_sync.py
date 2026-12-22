"""
pocket_sync.py — Native Workstation-to-Pocket Synchronization & Encrypted RFC 1918 LAN Sync (v1.2).

Bridges the desktop Lumos ASI CLI Harness with Lumos Pocket (Android APK / Termux Edition):
  1. Native `export_pocket_pack()`:
     - Builds portable, read-optimized, single-file `.sqlite` FTS5 packs (journal_mode=DELETE, VACUUM).
     - Supports `--delta-since YYYY-MM-DD` incremental delta exports.
     - Emits companion `.manifest.json` with SPCS SHA-256 Merkle root + Golay G_24 parity header.
  2. `validate_pocket_manifest()`:
     - Verifies SPCS Merkle root, Golay G_24 parity header, and file SHA-256 integrity.
  3. Opt-in `PocketLanSyncServer` (`--pocket-sync`, OFF by default):
     - Enforces strict RFC 1918 private LAN / loopback client & bind IP guard (Air-Gap SSRF Lock).
     - Requires constant-time PSK (`X-Lumos-Sync-Token`) authentication on every request.
     - Downlink: serves latest delta `.sqlite` pack, manifest, and local sentinel JSON.
     - Uplink: accepts SPCS-verified mobile field notes / Dream Hops into PC `private` memory.
"""

from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import hmac
import ipaddress
import json
import secrets
import socket
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .memory_bridge import MemoryBridgeDaemon
from .phase5_crypto import (
    PENDINIUM_GATE_PRIMES,
    ChaCha20ARXChannel,
    golay24_decode_bytes,
    golay24_encode_bytes,
)
from .phase5_proofs import SPCSMerkleAccumulator
from .ure_vm import FORBIDDEN_STATE, to_base15_tick


def is_rfc1918_or_loopback(ip_str: str) -> bool:
    """Returns True ONLY for loopback (127/8, ::1) or RFC 1918 private LAN IPv4 addresses."""
    host = (ip_str or "").strip().lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip.is_loopback:
        return True
    if ip.version == 4 and ip.is_private and not ip.is_link_local and not ip.is_multicast:
        return True
    return False


def detect_lan_ipv4() -> str:
    """Best-effort local RFC 1918 LAN IPv4 detection without making external requests."""
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if is_rfc1918_or_loopback(ip) and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    return "127.0.0.1"


def _parse_since_epoch(delta_since: Optional[str]) -> Optional[float]:
    if not delta_since:
        return None
    s = delta_since.strip()
    try:
        return float(s)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = _dt.datetime.strptime(s, fmt).replace(tzinfo=_dt.timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    raise ValueError(f"Invalid --delta-since format: {delta_since!r} (expected YYYY-MM-DD or epoch).")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_pocket_pack(
    memory: MemoryBridgeDaemon,
    out_dir: str | Path,
    profile: str = "knowledge",
    delta_since: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Native v1.2 `memory export-pocket` exporter:
      - `profile`: `pdfs` | `knowledge` | `shared` | `all`
      - `delta_since`: optional `YYYY-MM-DD` (only rows with metadata `ts >= epoch`)
      - Emits portable `.sqlite` + `.manifest.json` with SPCS Merkle root + Golay G_24 FEC header.
    """
    t0 = time.perf_counter()
    since_epoch = _parse_since_epoch(delta_since)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Ensure desktop FTS5 is up to date (zero re-embedding)
    memory.sync_fts5_all()
    if memory.fts5 is None or not memory.fts5.db_path.exists():
        return {"ok": False, "error": "SQLite FTS5 index not available."}

    prof = profile.strip().lower()
    if prof not in ("pdfs", "knowledge", "shared", "all"):
        return {"ok": False, "error": f"Unknown profile '{profile}'. Use pdfs|knowledge|shared|all."}

    tag = f"{prof}_delta" if since_epoch is not None else prof
    dst_db = out_path / f"pocket_{tag}_fts5.sqlite"
    if dst_db.exists():
        dst_db.unlink()

    src = sqlite3.connect(f"file:{memory.fts5.db_path}?mode=ro", uri=True)
    dst = sqlite3.connect(str(dst_db))
    sector_totals: Dict[str, int] = {}
    total_rows = 0
    try:
        dst.execute("PRAGMA journal_mode=DELETE;")
        dst.execute("PRAGMA synchronous=OFF;")
        dst.execute(
            "CREATE VIRTUAL TABLE memory_fts USING fts5(sector UNINDEXED, ledger_idx UNINDEXED, text, meta_json UNINDEXED, tokenize='unicode61');"
        )
        dst.execute("CREATE TABLE sector_counts (sector TEXT PRIMARY KEY, indexed_count INTEGER NOT NULL DEFAULT 0);")
        dst.execute("CREATE TABLE pack_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
        dst.execute(
            "CREATE VIRTUAL TABLE private_mobile_fts USING fts5(note_id UNINDEXED, created_ts UNINDEXED, lens UNINDEXED, text, meta_json UNINDEXED, tokenize='unicode61');"
        )

        if prof == "pdfs":
            where_sql = "sector = 'knowledge' AND (meta_json LIKE '%monograph_pdf%' OR meta_json LIKE '%.pdf%')"
        elif prof == "knowledge":
            where_sql = "sector = 'knowledge'"
        elif prof == "shared":
            where_sql = "sector = 'shared'"
        else:
            where_sql = "sector IN ('shared', 'knowledge')"

        cur = src.execute(f"SELECT sector, ledger_idx, text, meta_json FROM memory_fts WHERE {where_sql}")
        batch: List[Tuple[str, int, str, str]] = []
        for sec, lidx, txt, mjson in cur:
            if since_epoch is not None:
                try:
                    meta = json.loads(mjson) if mjson else {}
                    ts_val = float(meta.get("ts", 0.0))
                except Exception:
                    ts_val = 0.0
                if ts_val < since_epoch:
                    continue
            batch.append((sec, lidx, txt, mjson))
            sector_totals[sec] = sector_totals.get(sec, 0) + 1
            total_rows += 1
            if len(batch) >= 4000:
                dst.executemany(
                    "INSERT INTO memory_fts (sector, ledger_idx, text, meta_json) VALUES (?, ?, ?, ?)",
                    batch,
                )
                batch.clear()
        if batch:
            dst.executemany(
                "INSERT INTO memory_fts (sector, ledger_idx, text, meta_json) VALUES (?, ?, ?, ?)",
                batch,
            )

        for sec, cnt in sector_totals.items():
            dst.execute("INSERT INTO sector_counts (sector, indexed_count) VALUES (?, ?)", (sec, cnt))
        dst.execute("INSERT INTO pack_metadata (key, value) VALUES (?, ?)", ("profile", prof))
        dst.execute("INSERT INTO pack_metadata (key, value) VALUES (?, ?)", ("delta_since", str(delta_since or "")))
        dst.execute("INSERT INTO pack_metadata (key, value) VALUES (?, ?)", ("schema_version", "lumos_pocket_fts5_v1"))
        dst.execute("INSERT INTO pack_metadata (key, value) VALUES (?, ?)", ("exported_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        dst.commit()
        dst.execute("INSERT INTO memory_fts(memory_fts) VALUES('optimize');")
        dst.commit()
        dst.execute("VACUUM;")
        dst.commit()
    finally:
        src.close()
        dst.close()

    sha256_hex = _sha256_file(dst_db)
    leaves = [f"{dst_db.name}:{sha256_hex}".encode("utf-8")]
    spcs_root = SPCSMerkleAccumulator(leaves).root
    golay_header = base64.b64encode(golay24_encode_bytes(bytes.fromhex(spcs_root))).decode("ascii")

    manifest = {
        "format": "lumos_pocket_manifest_v1.2",
        "profile": prof,
        "delta_since": delta_since,
        "exported_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pack_file": dst_db.name,
        "rows": total_rows,
        "sector_counts": sector_totals,
        "size_mb": round(dst_db.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_hex,
        "spcs_merkle_root": spcs_root,
        "spcs_leaves": [f"{dst_db.name}:{sha256_hex}"],
        "golay_g24_root_b64": golay_header,
        "export_sec": round(time.perf_counter() - t0, 3),
    }
    manifest_path = dst_db.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "ok": True,
        "pack_path": str(dst_db),
        "manifest_path": str(manifest_path),
        **manifest,
    }


def validate_pocket_manifest(manifest_path: str | Path) -> Tuple[bool, str]:
    """Strictly verifies a Pocket `.manifest.json` SPCS Merkle root, Golay G_24 parity header, and SHA-256."""
    mp = Path(manifest_path)
    if not mp.exists():
        return (False, "MANIFEST_NOT_FOUND")
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return (False, "MALFORMED_JSON")

    required = ("pack_file", "sha256", "spcs_merkle_root", "spcs_leaves", "golay_g24_root_b64")
    if any(k not in data for k in required):
        return (False, "MISSING_REQUIRED_FIELDS")

    pack_name = str(data["pack_file"])
    if "/" in pack_name or "\\" in pack_name or ".." in pack_name:
        return (False, "PATH_TRAVERSAL_IN_MANIFEST")

    # 1. Verify Golay G_24 parity header matches spcs_merkle_root
    try:
        g_raw = base64.b64decode(str(data["golay_g24_root_b64"]).encode("ascii"))
        dec_bytes, _fixed, ok_g = golay24_decode_bytes(g_raw)
        if not ok_g or dec_bytes.hex() != str(data["spcs_merkle_root"]):
            return (False, "GOLAY_G24_ROOT_MISMATCH")
    except Exception:
        return (False, "INVALID_GOLAY_HEADER")

    # 2. Verify SPCS Merkle root over leaves
    leaves = [str(x).encode("utf-8") for x in data.get("spcs_leaves", [])]
    calc_root = SPCSMerkleAccumulator(leaves).root
    if not hmac.compare_digest(calc_root, str(data["spcs_merkle_root"])):
        return (False, "SPCS_MERKLE_MISMATCH")

    # 3. Verify pack file SHA-256 on disk
    pack_file = mp.parent / pack_name
    if not pack_file.exists():
        return (False, "PACK_FILE_MISSING")
    actual_sha = _sha256_file(pack_file)
    if not hmac.compare_digest(actual_sha, str(data["sha256"])):
        return (False, "PACK_SHA256_MISMATCH")

    return (True, f"VERIFIED (SPCS={calc_root[:16]}...)")


# --- v1.3 Four-Tuned Syntonic Combination Lock (Tesla U.S. Patents 645,576 & 649,621) ---

def current_base15_time_slot(now_utc: Optional[float] = None, slot_seconds: int = 30) -> Tuple[int, str]:
    """
    Shared UTC-derived Base-15 Time-Slot Window (0..359, never 361):
      Eliminates manual message-tick drift between offline phones and desktop workstations
      while enforcing strict bounded replay windows (+/-2 slots = +/-60s).
    """
    t = time.time() if now_utc is None else float(now_utc)
    slot = int(t // max(1, slot_seconds)) % 360
    return (slot, to_base15_tick(slot))


def _derive_syntonic_key(psk_token: str) -> bytes:
    return hashlib.sha256(f"LUMOS_SYNTONIC_V13:{psk_token.strip()}".encode("utf-8")).digest()


def build_syntonic_uplink_frame(
    notes: List[Dict[str, Any]],
    psk_token: str,
    gate_prime: int = 73,
    time_slot: Optional[int] = None,
    nonce: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Constructs a 4-Circuit Syntonic Combination Lock frame:
      Circuit 1: Pendinium prime p ≡ 1 (mod 12) + fresh single-use nonce
      Circuit 2: Shared UTC Base-15 time-slot window (0..359, rejects 361)
      Circuit 3: SPCS SHA-256 Merkle root + Extended Binary Golay G_24 FEC header
      Circuit 4: Constant-time RFC 8439 ChaCha20-Poly1305 / ARX-20 AEAD envelope bound via AAD
    """
    slot = current_base15_time_slot()[0] if time_slot is None else int(time_slot)
    slot_b15 = to_base15_tick(slot)
    nonce_hex = nonce or secrets.token_hex(12)

    clean_notes = [
        {"lens": str(n.get("lens", "pocket")), "note_id": str(n.get("note_id", "")), "text": str(n.get("text", ""))}
        for n in notes
    ]
    leaves = [json.dumps(n, sort_keys=True, separators=(",", ":")).encode("utf-8") for n in clean_notes]
    spcs_root = SPCSMerkleAccumulator(leaves).root
    golay_root_b64 = base64.b64encode(golay24_encode_bytes(bytes.fromhex(spcs_root))).decode("ascii")

    key32 = _derive_syntonic_key(psk_token)
    aad = f"SYNTONIC_V13|p={gate_prime}|slot={slot}|nonce={nonce_hex}|root={spcs_root}".encode("utf-8")
    plaintext = json.dumps({"notes": clean_notes}, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    aead_env = ChaCha20ARXChannel(key32).seal(plaintext, aad=aad, with_mra_golay=False)

    return {
        "protocol": "syntonic_4circuit_v1.3",
        "circuit1_pendinium_prime": int(gate_prime),
        "circuit1_nonce": nonce_hex,
        "circuit2_utc_slot": slot,
        "circuit2_base15_slot": slot_b15,
        "circuit3_spcs_root": spcs_root,
        "circuit3_golay_g24_b64": golay_root_b64,
        "circuit4_aead": aead_env,
    }


def verify_syntonic_uplink_frame(
    frame: Dict[str, Any],
    psk_token: str,
    used_nonces: set[str],
    now_utc: Optional[float] = None,
    max_slot_skew: int = 2,
) -> Tuple[bool, str, Optional[List[Dict[str, Any]]]]:
    """
    Simultaneously verifies all 4 syntonic circuits. Failure on ANY single circuit rejects the frame.
    """
    # Circuit 1: Pendinium prime p ≡ 1 (mod 12) & fresh nonce
    try:
        p = int(frame.get("circuit1_pendinium_prime", 0))
    except (TypeError, ValueError):
        return (False, "CIRCUIT1_INVALID_PRIME", None)
    nonce = str(frame.get("circuit1_nonce", "")).strip()
    if p not in PENDINIUM_GATE_PRIMES or (p % 12) != 1:
        return (False, f"CIRCUIT1_BAD_PENDINIUM_PRIME:{p}", None)
    if len(nonce) < 12 or nonce in used_nonces:
        return (False, "CIRCUIT1_REPLAYED_OR_BAD_NONCE", None)

    # Circuit 2: Shared UTC Base-15 Time-Slot Window (rejects Forbidden State 361)
    try:
        slot = int(frame.get("circuit2_utc_slot", -1))
    except (TypeError, ValueError):
        return (False, "CIRCUIT2_INVALID_SLOT", None)
    if slot == FORBIDDEN_STATE or slot < 0 or slot >= 360:
        return (False, f"CIRCUIT2_FORBIDDEN_OR_OUT_OF_RANGE_SLOT:{slot}", None)
    cur_slot, _ = current_base15_time_slot(now_utc)
    delta = min((slot - cur_slot) % 360, (cur_slot - slot) % 360)
    if delta > max_slot_skew:
        return (False, f"CIRCUIT2_SLOT_SKEW_EXCEEDED:delta={delta}", None)

    # Circuit 3: SPCS Merkle Root + Golay G_24 FEC header integrity
    spcs_root = str(frame.get("circuit3_spcs_root", "")).strip()
    golay_b64 = str(frame.get("circuit3_golay_g24_b64", "")).strip()
    if len(spcs_root) != 64:
        return (False, "CIRCUIT3_BAD_SPCS_ROOT", None)
    try:
        dec_root, _fixed, ok_g = golay24_decode_bytes(base64.b64decode(golay_b64.encode("ascii")))
        if not ok_g or not hmac.compare_digest(dec_root.hex(), spcs_root):
            return (False, "CIRCUIT3_GOLAY_G24_MISMATCH", None)
    except Exception:
        return (False, "CIRCUIT3_GOLAY_DECODE_ERROR", None)

    # Circuit 4: Constant-time RFC 8439 ChaCha20-Poly1305 / ARX-20 AEAD verification
    aead_env = frame.get("circuit4_aead")
    if not isinstance(aead_env, dict):
        return (False, "CIRCUIT4_MISSING_AEAD", None)
    key32 = _derive_syntonic_key(psk_token)
    expected_aad = f"SYNTONIC_V13|p={p}|slot={slot}|nonce={nonce}|root={spcs_root}".encode("utf-8")
    try:
        pt = ChaCha20ARXChannel(key32).open(aead_env, expected_aad=expected_aad)
        obj = json.loads(pt.decode("utf-8"))
        notes = obj.get("notes")
        if not isinstance(notes, list) or not notes:
            return (False, "CIRCUIT4_EMPTY_NOTES", None)
    except Exception as exc:
        return (False, f"CIRCUIT4_AEAD_REJECTED:{exc}", None)

    # Re-verify SPCS Merkle root over decrypted notes
    leaves = [json.dumps(n, sort_keys=True, separators=(",", ":")).encode("utf-8") for n in notes]
    calc_root = SPCSMerkleAccumulator(leaves).root
    if not hmac.compare_digest(calc_root, spcs_root):
        return (False, "CIRCUIT3_DECRYPTED_SPCS_MISMATCH", None)

    used_nonces.add(nonce)
    if len(used_nonces) > 5000:
        used_nonces.clear()
    return (True, "SYNTONIC_4CIRCUIT_VERIFIED", notes)


class PocketLanSyncServer:
    """
    Opt-in RFC 1918 Private-LAN Two-Way Sync Endpoint (`--pocket-sync`, disabled by default).
    Binds strictly to loopback or RFC 1918 LAN IPv4 and enforces PSK token auth + client IP check.
    """

    def __init__(
        self,
        memory: MemoryBridgeDaemon,
        export_dir: str | Path,
        bind_host: str = "127.0.0.1",
        port: int = 8765,
        psk_token: Optional[str] = None,
        sentinel_provider: Optional[Any] = None,
        obsidian_vault: Optional[Any] = None,
        mailbox: Optional[Any] = None,
        grimoire_provider: Optional[Any] = None,
        relay_queue: Optional[Any] = None,
        direct_provider: Optional[Any] = None,
    ):
        if not is_rfc1918_or_loopback(bind_host):
            raise PermissionError(f"S9 AIR-GAP LOCK: Refusing to bind Pocket Sync to non-RFC1918 host {bind_host!r}.")
        self.memory = memory
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.bind_host = bind_host
        self.port = int(port)
        self.psk_token = psk_token or secrets.token_hex(12)
        self.sentinel_provider = sentinel_provider
        self.obsidian_vault = obsidian_vault
        self.mailbox = mailbox
        self.grimoire_provider = grimoire_provider
        self.relay_queue = relay_queue
        self.direct_provider = direct_provider
        self._lazy_post_token: Optional[Any] = None
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.uplink_accepted: int = 0
        self.rejected_requests: int = 0
        self._syntonic_nonces: set[str] = set()

    def validate_sync_request(self, client_ip: str, token_header: str) -> Tuple[bool, str]:
        """Enforces strict RFC 1918 source IP + constant-time PSK authentication."""
        if not is_rfc1918_or_loopback(client_ip):
            self.rejected_requests += 1
            return (False, f"BLOCKED_NON_RFC1918_CLIENT:{client_ip}")
        if not token_header or not hmac.compare_digest(token_header.strip(), self.psk_token):
            self.rejected_requests += 1
            return (False, "INVALID_SYNC_TOKEN")
        return (True, "AUTHORIZED")

    def ingest_uplink_notes(self, payload: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        """Verifies SPCS Merkle signature on mobile field notes and ingests into `private` ledger."""
        notes = payload.get("notes")
        expected_root = str(payload.get("spcs_merkle_root", ""))
        if not isinstance(notes, list) or not notes:
            return (False, {"error": "No notes provided."})
        leaves = [json.dumps(n, sort_keys=True, separators=(",", ":")).encode("utf-8") for n in notes]
        calc_root = SPCSMerkleAccumulator(leaves).root
        if not hmac.compare_digest(calc_root, expected_root):
            self.rejected_requests += 1
            return (False, {"error": "SPCS_UPLINK_SIGNATURE_MISMATCH"})

        staging_path = self.export_dir / "pocket_uplink_staging.jsonl"
        ingested = 0
        for n in notes:
            txt = str(n.get("text", "")).strip()
            if not txt:
                continue
            meta = {
                "type": "pocket_uplink_note",
                "lens": str(n.get("lens", "pocket")),
                "device_note_id": str(n.get("note_id", "")),
                "spcs_batch_root": calc_root,
                "ts": time.time(),
            }
            with open(staging_path, "a", encoding="utf-8") as sf:
                sf.write(json.dumps({"text": txt, "metadata": meta}, ensure_ascii=False) + "\n")
            self.memory.append_entry("private", f"[POCKET UPLINK] {txt}", meta, flush_now=False)
            if self.obsidian_vault is not None:
                try:
                    self.obsidian_vault.write_curated_note(
                        vault="private",
                        title=f"Pocket_{meta['lens']}_{meta['device_note_id'] or ingested}",
                        body=f"**Source:** Lumos Pocket Wireless Sync\n**SPCS Batch Root:** `{calc_root[:16]}...`\n\n{txt}",
                        bank="private",
                        tags=["pocket-sync", meta["lens"]],
                        lens=meta["lens"],
                        note_id=meta["device_note_id"] or None,
                        subfolder="pocket",
                        caller_role="admin",
                    )
                except Exception:
                    pass
            # v2.0 Bi-Directional Pocket -> cognitive_relay/ seed for idle RTX 2080 SUPER (node2) cross-checks
            if self.relay_queue is not None:
                try:
                    self.relay_queue.enqueue_ping(
                        agent_name=meta["lens"],
                        urgency=16,
                        subject=f"Pocket Field Note ({meta['lens']})",
                        body_fragments=[txt],
                        source="pocket_lan_uplink",
                        role="admin",
                        charge=0.85,
                        sigil=meta["device_note_id"] or None,
                        seed_text=txt[:240],
                    )
                except Exception:
                    pass
            ingested += 1
        self.memory.flush("private")
        self.uplink_accepted += ingested
        return (True, {"ingested": ingested, "spcs_root": calc_root})

    def ingest_syntonic_frame(self, frame: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        """v1.3 Four-Tuned Syntonic Combination Lock uplink handler."""
        ok, status, notes = verify_syntonic_uplink_frame(frame, self.psk_token, self._syntonic_nonces)
        if not ok or notes is None:
            self.rejected_requests += 1
            return (False, {"error": status})
        return self.ingest_uplink_notes({"notes": notes, "spcs_merkle_root": frame["circuit3_spcs_root"]})

    def execute_direct_query(self, query: str, dense: bool = False) -> Tuple[bool, Dict[str, Any]]:
        """v1.6/v2.6 RFC 1918 LAN Post-Token Direct synthesis for Lumos Pocket (`0` LLM tokens, `0` VRAM)."""
        q_str = (query or "").strip()
        if not q_str:
            return (False, {"error": "Empty query."})
        if self.direct_provider is not None:
            return (True, self.direct_provider(q_str, bool(dense)))
        if self._lazy_post_token is None:
            from .jepa_sidecar import JEPASidecarEngine
            from .post_token_core import PostTokenCognitiveCore
            from .ure_vm import UREVM
            vm = UREVM()
            jepa = JEPASidecarEngine(
                jepa_dir=self.export_dir / "jepa",
                models_cache_dir=self.export_dir / "models_jepa",
            )
            self._lazy_post_token = PostTokenCognitiveCore(
                memory=self.memory,
                vm=vm,
                jepa=jepa,
                vaults=self.obsidian_vault,
            )
        from .post_token_core import PostTokenCognitiveCore
        st = self._lazy_post_token.execute_direct(q_str, caller_role="admin", force_dense=bool(dense))
        return (True, {**st.to_dict(), "rendered_text": PostTokenCognitiveCore.format_direct_report(st)})

    def start(self) -> Dict[str, Any]:
        if self._httpd is not None:
            return self.pairing_info()

        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return  # Keep CLI clean

            def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _auth(self) -> bool:
                ok, reason = server_ref.validate_sync_request(
                    self.client_address[0], self.headers.get("X-Lumos-Sync-Token", "")
                )
                if not ok:
                    self._send_json(403, {"ok": False, "error": reason})
                return ok

            def do_GET(self) -> None:
                if not self._auth():
                    return
                if self.path == "/status":
                    self._send_json(200, {"ok": True, **server_ref.pairing_info(include_token=False)})
                elif self.path == "/sentinel":
                    snap = server_ref.sentinel_provider() if server_ref.sentinel_provider else None
                    self._send_json(200, {"ok": True, "sentinel": snap})
                elif self.path == "/grimoire/latest":
                    snap = server_ref.grimoire_provider() if server_ref.grimoire_provider else None
                    self._send_json(200, {"ok": snap is not None, "grimoire": snap})
                elif self.path == "/pack/manifest":
                    manifests = sorted(server_ref.export_dir.glob("*.manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)
                    if not manifests:
                        self._send_json(404, {"ok": False, "error": "No exported pack yet."})
                        return
                    self._send_json(200, json.loads(manifests[0].read_text(encoding="utf-8")))
                elif self.path.startswith("/mailbox"):
                    if server_ref.mailbox is None:
                        self._send_json(200, {"ok": True, "messages": [], "count": 0})
                        return
                    from urllib.parse import parse_qs, urlparse
                    qs = parse_qs(urlparse(self.path).query)
                    to_filter = (qs.get("to", [""])[0] or "").strip().lower()
                    if to_filter:
                        msgs = server_ref.mailbox.inbox(to_filter, unread_only=False)
                    else:
                        msgs = server_ref.mailbox._load()[-50:]
                    self._send_json(200, {"ok": True, "recipient": to_filter or "all", "count": len(msgs), "messages": msgs})
                else:
                    self._send_json(404, {"ok": False, "error": "Unknown route"})

            def do_POST(self) -> None:
                if not self._auth():
                    return
                if self.path not in ("/uplink/notes", "/uplink/syntonic", "/mailbox", "/direct"):
                    self._send_json(404, {"ok": False, "error": "Unknown route"})
                    return
                clen = min(2 * 1024 * 1024, int(self.headers.get("Content-Length", "0") or 0))
                body = self.rfile.read(clen)
                try:
                    payload = json.loads(body.decode("utf-8"))
                except Exception:
                    self._send_json(400, {"ok": False, "error": "Invalid JSON"})
                    return
                if self.path == "/direct":
                    ok_d, res_d = server_ref.execute_direct_query(
                        str(payload.get("query", "")),
                        dense=bool(payload.get("dense", False)),
                    )
                    self._send_json(200 if ok_d else 400, {"ok": ok_d, **res_d})
                    return
                if self.path == "/mailbox":
                    if server_ref.mailbox is None:
                        self._send_json(503, {"ok": False, "error": "PC NodeMailbox not attached."})
                        return
                    sender = str(payload.get("from", "pocket")).strip() or "pocket"
                    recipient = str(payload.get("to", "lumos")).strip() or "lumos"
                    msg_body = str(payload.get("body", "")).strip()
                    if not msg_body:
                        self._send_json(400, {"ok": False, "error": "Empty mailbox message body."})
                        return
                    sent = server_ref.mailbox.send(sender, recipient, msg_body)
                    self._send_json(200, sent)
                    return
                if self.path == "/uplink/syntonic":
                    ok, res = server_ref.ingest_syntonic_frame(payload)
                else:
                    ok, res = server_ref.ingest_uplink_notes(payload)
                self._send_json(200 if ok else 400, {"ok": ok, **res})

        self._httpd = ThreadingHTTPServer((self.bind_host, self.port), _Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="LumosPocketSync", daemon=True)
        self._thread.start()
        return self.pairing_info()

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None

    def pairing_info(self, include_token: bool = True) -> Dict[str, Any]:
        manifests = sorted(self.export_dir.glob("*.manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        info: Dict[str, Any] = {
            "active": self._httpd is not None,
            "url": f"http://{self.bind_host}:{self.port}",
            "export_dir": str(self.export_dir),
            "latest_manifest": manifests[0].name if manifests else None,
            "uplink_accepted": self.uplink_accepted,
            "rejected_requests": self.rejected_requests,
        }
        if include_token:
            info["pairing_token"] = self.psk_token
        return info
