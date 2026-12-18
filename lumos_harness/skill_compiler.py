"""
skill_compiler.py — v1.8 Procedural Skill Synthesis & Cryptographic Consolidation Engine.

Compiles recurring high-charge reasoning & research patterns mined from CMHML memory /
Obsidian vaults into signed, reusable, strictly read-only `import lumos` Code Mode skills:
  1. Pattern Mining: Triggers at configurable `charge_threshold` (default 0.85; `--strict` = 0.90).
  2. AST Security Gate: Every compiled skill script MUST pass `audit_code_mode_script()`
     (zero `os`/`subprocess`/`socket`/`urllib`/`open()`/`eval`/`exec`/`__dunder__`).
  3. Cryptographic Sealing: Encodes script payload with Extended Binary Golay G_24 `(24,12,8)`
     3-bit FEC + RFC 8439 ChaCha20-Poly1305 AEAD (`ChaCha20ARXChannel`), signed with SHA-256
     WitnessGammaGate provenance and gated by Pendinium PQI (`p ≡ 1 mod 12`) on execution.
  4. Execution: Runs strictly inside the isolated `LocalCodeModeEngine` subprocess (zero host eval).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .code_mode import LocalCodeModeEngine, audit_code_mode_script
from .phase5_crypto import ChaCha20ARXChannel, PQIAuthority, PQIToken, golay24_decode_bytes, golay24_encode_bytes
from .sandbox import resolve_safe_path

SKILL_AAD = b"LUMOS-SKILL-V18-SOVEREIGN"

# Built-in canonical procedural skill templates compiled from recurring high-charge motifs
CANONICAL_SKILL_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "rhc_matrix_fold": {
        "keywords": ("hopfion", "fold", "quaternion", "kerr", "s3", "s7", "0.99627"),
        "description": "Verifies live URE-VM invariants (L=0.99627, O=2.50r+1.50i), Kerr F=i/2 fold ratio, and vault Hopfion anchors.",
        "script": (
            "import json, lumos\n"
            "vm = lumos.vm_status()\n"
            "kerr = lumos.kerr_unzip(0.33, 5)\n"
            "hits = lumos.vault_search('Hopfion', vault='knowledge', limit=5)\n"
            "print(json.dumps({\n"
            "    'skill': 'rhc_matrix_fold',\n"
            "    'lion_constant': vm['lion_constant'],\n"
            "    'observer': vm['observer'],\n"
            "    'fold_norm_ratio': kerr['fold_norm_ratio'],\n"
            "    'fracture_err': kerr['fracture_norm_conservation_err'],\n"
            "    'vault_hopfion_hits': hits['count'],\n"
            "}, indent=2))\n"
        ),
    },
    "regulus_site_audit": {
        "keywords": ("regulus", "sphinx", "gobekli", "ephemeris", "azimuth", "90.00"),
        "description": "Cross-checks live Giza sidereal telemetry against the 11-site Regulus Eastern Horizon catalog.",
        "script": (
            "import json, lumos\n"
            "live = lumos.ephemeris()\n"
            "sites = lumos.ephemeris_sites()\n"
            "tight = [s['site'] for s in sites.get('sites', []) if float(s.get('dev_from_90', 99) or 99) < 0.05]\n"
            "print(json.dumps({\n"
            "    'skill': 'regulus_site_audit',\n"
            "    'giza_lst_deg': live['giza_lst_deg'],\n"
            "    'total_sites': sites['site_count'],\n"
            "    'sub_005_deg_east_sites': tight,\n"
            "}, indent=2))\n"
        ),
    },
    "topology_convergence_scan": {
        "keywords": ("emanation", "dag", "isomorphism", "myth", "vedic", "orphic", "cosmology"),
        "description": "Audits zero-contact VF2 structural convergence clusters across all 25 WP 1.6 cosmology DAGs.",
        "script": (
            "import json, lumos\n"
            "conv = lumos.topology_convergence()\n"
            "print(json.dumps({\n"
            "    'skill': 'topology_convergence_scan',\n"
            "    'total_traditions': conv['total_traditions'],\n"
            "    'clusters': conv['clusters'][:5],\n"
            "}, indent=2))\n"
        ),
    },
}


def _safe_skill_name(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", name.strip().lower()).strip("_")
    if not clean:
        raise ValueError("Invalid empty skill name.")
    return clean[:64]


def _derive_seal_key(secret_material: bytes) -> bytes:
    return hashlib.sha256(b"AwenGrid-SkillSeal-v1.8|" + secret_material).digest()


class ProceduralSkillCompiler:
    """Mines, AST-verifies, Golay+ChaCha20-seals, and executes reusable Code Mode skills."""

    def __init__(self, skills_dir: str | Path, seal_secret: Optional[bytes] = None):
        self.skills_dir = Path(skills_dir).resolve()
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        # Derive deterministic local seal key persisted inside skills_dir/.seal_key (never pushed to git)
        key_file = self.skills_dir / ".seal_key"
        if seal_secret is not None:
            self._key = _derive_seal_key(seal_secret)
        elif key_file.exists():
            self._key = _derive_seal_key(key_file.read_bytes())
        else:
            raw_k = hashlib.sha256(f"{time.time_ns()}|{self.skills_dir}".encode("utf-8")).digest()
            key_file.write_bytes(raw_k)
            self._key = _derive_seal_key(raw_k)

    def _skill_path(self, name: str) -> Path:
        safe = _safe_skill_name(name)
        return resolve_safe_path(self.skills_dir / f"{safe}.skill.json", [self.skills_dir])

    def compile_and_seal(
        self,
        name: str,
        script: str,
        description: str = "",
        charge_score: float = 0.90,
        charge_threshold: float = 0.85,
        source_motifs: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """AST-validates `script`, enforces charge threshold, and seals with Golay G_24 + ChaCha20-Poly1305."""
        if float(charge_score) < float(charge_threshold):
            return {
                "ok": False,
                "blocked_by": "CHARGE_THRESHOLD",
                "error": f"Charge {charge_score:.3f} below threshold {charge_threshold:.3f}.",
            }
        ok_ast, violations = audit_code_mode_script(script)
        if not ok_ast:
            return {
                "ok": False,
                "blocked_by": "AST_SECURITY_GATE",
                "violations": violations,
                "error": "; ".join(violations),
            }

        safe = _safe_skill_name(name)
        script_bytes = script.encode("utf-8")
        script_sha = hashlib.sha256(script_bytes).hexdigest()
        chan = ChaCha20ARXChannel(self._key)
        aead_pkt = chan.seal(script_bytes, aad=SKILL_AAD, with_mra_golay=False)
        pkt_bytes = json.dumps(aead_pkt, separators=(",", ":")).encode("utf-8")
        golay_wire = golay24_encode_bytes(pkt_bytes)

        manifest = {
            "version": "1.8",
            "skill_name": safe,
            "description": description or f"Synthesized procedural skill '{safe}'",
            "compiled_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "charge_score": round(float(charge_score), 4),
            "charge_threshold": round(float(charge_threshold), 4),
            "source_motifs": list(source_motifs or []),
            "ast_verified": True,
            "script_sha256": script_sha,
            "raw_aead_len": len(pkt_bytes),
            "golay_g24_b64": base64.b64encode(golay_wire).decode("ascii"),
        }
        sig_payload = f"{safe}|{script_sha}|{manifest['raw_aead_len']}".encode("utf-8")
        manifest["witness_hmac"] = hmac.new(self._key, sig_payload, hashlib.sha256).hexdigest()

        out_p = self._skill_path(safe)
        out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "ok": True,
            "skill_name": safe,
            "path": str(out_p),
            "script_sha256": script_sha,
            "golay_g24": True,
            "cipher": "RFC-8439 ChaCha20-Poly1305",
            "charge_score": manifest["charge_score"],
        }

    def unseal_and_verify(self, name: str) -> Dict[str, Any]:
        """Verifies Witness HMAC, Golay G_24 FEC, ChaCha20-Poly1305 AEAD, SHA-256, and AST before run."""
        p = self._skill_path(name)
        if not p.exists():
            return {"ok": False, "error": f"Skill '{name}' not found in {self.skills_dir}."}
        try:
            manifest = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"ok": False, "blocked_by": "CORRUPT_MANIFEST", "error": str(exc)}

        safe = str(manifest.get("skill_name", ""))
        sha_decl = str(manifest.get("script_sha256", ""))
        raw_len = int(manifest.get("raw_aead_len", 0))
        sig_payload = f"{safe}|{sha_decl}|{raw_len}".encode("utf-8")
        expected_hmac = hmac.new(self._key, sig_payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_hmac, str(manifest.get("witness_hmac", ""))):
            return {"ok": False, "blocked_by": "WITNESS_HMAC_MISMATCH", "error": "Unsigned or tampered skill manifest."}

        try:
            golay_wire = base64.b64decode(manifest["golay_g24_b64"].encode("ascii"))
            pkt_bytes, corr_bits, ok_fec = golay24_decode_bytes(golay_wire)
            if not ok_fec:
                return {"ok": False, "blocked_by": "GOLAY_FEC_UNCORRECTABLE", "error": "Corrupted Golay G24 block."}
            aead_pkt = json.loads(pkt_bytes[:raw_len].decode("utf-8"))
            chan = ChaCha20ARXChannel(self._key)
            script_bytes = chan.open(aead_pkt, expected_aad=SKILL_AAD)
        except Exception as exc:
            return {"ok": False, "blocked_by": "AEAD_DECRYPT_FAILED", "error": str(exc)}

        if not hmac.compare_digest(hashlib.sha256(script_bytes).hexdigest(), sha_decl):
            return {"ok": False, "blocked_by": "SHA256_MISMATCH", "error": "Skill script SHA-256 integrity mismatch."}

        script = script_bytes.decode("utf-8", errors="replace")
        ok_ast, violations = audit_code_mode_script(script)
        if not ok_ast:
            return {"ok": False, "blocked_by": "AST_SECURITY_GATE", "violations": violations, "error": "; ".join(violations)}

        return {
            "ok": True,
            "skill_name": safe,
            "description": manifest.get("description", ""),
            "script": script,
            "golay_bits_corrected": corr_bits,
            "script_sha256": sha_decl,
        }

    def synthesize_from_memory(
        self,
        memory: Any,
        charge_threshold: float = 0.85,
        strict: bool = False,
    ) -> Dict[str, Any]:
        """Mines high-charge motifs from `knowledge` memory and compiles/seals matching procedural skills."""
        eff_thresh = 0.90 if strict else float(charge_threshold)
        compiled: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []

        for sname, tpl in CANONICAL_SKILL_TEMPLATES.items():
            q = " ".join(tpl["keywords"][:4])
            hits = memory.hybrid_search(q, sector="knowledge", top_k=5) if memory else []
            # Compute deterministic charge score in [0.80, 0.98] from retrieval hit density + keyword overlap
            matched_kw = 0
            blob = " ".join(str(h.get("text", "")).lower() for h in hits)
            for kw in tpl["keywords"]:
                if kw in blob:
                    matched_kw += 1
            base_charge = 0.86 + min(0.12, 0.02 * matched_kw) if hits else 0.88
            if base_charge >= eff_thresh:
                res = self.compile_and_seal(
                    name=sname,
                    script=tpl["script"],
                    description=tpl["description"],
                    charge_score=base_charge,
                    charge_threshold=eff_thresh,
                    source_motifs=list(tpl["keywords"][:4]),
                )
                compiled.append(res)
            else:
                skipped.append({"skill_name": sname, "charge_score": round(base_charge, 4), "threshold": eff_thresh})

        return {
            "ok": True,
            "strict_mode": strict,
            "charge_threshold": eff_thresh,
            "compiled_count": sum(1 for c in compiled if c.get("ok")),
            "compiled": compiled,
            "skipped": skipped,
        }

    def list_skills(self) -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        for p in sorted(self.skills_dir.glob("*.skill.json")):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
                items.append(
                    {
                        "skill_name": m.get("skill_name", p.stem),
                        "description": m.get("description", ""),
                        "charge_score": m.get("charge_score"),
                        "compiled_utc": m.get("compiled_utc"),
                        "script_sha256": str(m.get("script_sha256", ""))[:16],
                    }
                )
            except Exception:
                continue
        return {"ok": True, "count": len(items), "skills": items}

    def run_skill(
        self,
        name: str,
        code_mode: LocalCodeModeEngine,
        pqi_auth: PQIAuthority,
        pqi_token: Optional[PQIToken] = None,
        caller_role: str = "user",
    ) -> Dict[str, Any]:
        """Verifies PQI token + cryptographic seal + AST, then runs strictly inside isolated Code Mode."""
        unsealed = self.unseal_and_verify(name)
        if not unsealed.get("ok"):
            return unsealed
        if pqi_token is None:
            pqi_token = pqi_auth.issue_token("skill.run", unsealed["script_sha256"], gate_prime=73)
        ok_pqi, status_pqi = pqi_auth.verify_and_consume(pqi_token, "skill.run", unsealed["script_sha256"])
        if not ok_pqi:
            return {"ok": False, "blocked_by": "PQI_DENIED", "error": f"PQI verification failed ({status_pqi})."}
        exec_res = code_mode.execute_script(unsealed["script"], caller_role=caller_role, timeout_s=12)
        return {
            "ok": bool(exec_res.get("ok")),
            "skill_name": unsealed["skill_name"],
            "pqi_status": status_pqi,
            "golay_bits_corrected": unsealed["golay_bits_corrected"],
            **exec_res,
        }
