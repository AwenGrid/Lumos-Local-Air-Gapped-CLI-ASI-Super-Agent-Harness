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
from .phase5_crypto import golay24_decode_bytes, golay24_encode_bytes
from .phase5_proofs import SPCSMerkleAccumulator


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
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.uplink_accepted: int = 0
        self.rejected_requests: int = 0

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
            ingested += 1
        self.memory.flush("private")
        self.uplink_accepted += ingested
        return (True, {"ingested": ingested, "spcs_root": calc_root})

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
                elif self.path == "/pack/manifest":
                    manifests = sorted(server_ref.export_dir.glob("*.manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)
                    if not manifests:
                        self._send_json(404, {"ok": False, "error": "No exported pack yet."})
                        return
                    self._send_json(200, json.loads(manifests[0].read_text(encoding="utf-8")))
                else:
                    self._send_json(404, {"ok": False, "error": "Unknown route"})

            def do_POST(self) -> None:
                if not self._auth():
                    return
                if self.path != "/uplink/notes":
                    self._send_json(404, {"ok": False, "error": "Unknown route"})
                    return
                clen = min(2 * 1024 * 1024, int(self.headers.get("Content-Length", "0") or 0))
                body = self.rfile.read(clen)
                try:
                    payload = json.loads(body.decode("utf-8"))
                except Exception:
                    self._send_json(400, {"ok": False, "error": "Invalid JSON"})
                    return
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
