"""
mcp_server.py — Zero-Network Local `stdio` Model Context Protocol (MCP) Server Bridge (v1.1).

Allows local IDEs, LumOS HUD, Antigravity, or companion scripts to share the single
335 MB 16-bit FAISS + SQLite FTS5 memory core, Canonical URE-VM, and AST security scanner
strictly over stdin/stdout JSON-RPC 2.0 pipes (zero network sockets -> preserves S5 Air-Gap Guard).

Launch with:
  py -3.11 scripts/launch_lumos.py --mcp
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional

from .code_mode import LocalCodeModeEngine
from .cognitive_relay import CognitiveRelayQueue
from .config import HarnessConfig
from .emanation_lab import EmanationTopologyLab
from .gnostic_grimoire import GnosticGrimoireEngine
from .hybrid_fts import build_c1_probe_manifest
from .jepa_sidecar import JEPASidecarEngine
from .post_token_core import PostTokenCognitiveCore
from .memory_bridge import MemoryBridgeDaemon
from .node_registry import NodeRegistry
from .obsidian_vault import ObsidianVaultEngine
from .pocket_sync import export_pocket_pack
from .prompt_engine import compute_giza_sidereal_telemetry
from .purple_team import generate_offline_sbom, run_forensic_contradiction_audit
from .research_ephemeris import ResearchEngine
from .sandbox import resolve_safe_path
from .sandbox_files import SandboxFileTools
from .security_audit import static_code_security_scan
from .skill_compiler import ProceduralSkillCompiler
from .stego_engine import SovereignStegoEngine
from .ure_vm import UREVM, WitnessGammaGate


MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "search_shared",
        "description": "Hybrid (16-bit FAISS + SQLite FTS5 BM25 RRF) search across Conversation Memories (`shared`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 6},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_knowledge",
        "description": "Hybrid (16-bit FAISS + SQLite FTS5 BM25 RRF) search across Monograph PDFs, Research & Dream Pings (`knowledge`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 4},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_library",
        "description": "v2.3 Hybrid (16-bit MMAP FAISS + SQLite FTS5 BM25 RRF) search across the Awen Grid Ancient/Occult/Scripture Library (`library`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 4},
            },
            "required": ["query"],
        },
    },
    {
        "name": "hybrid_search_all",
        "description": "Dual-bank 6+6 Hybrid RRF search returning both Conversation Memories and Knowledge chunks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 6},
            },
            "required": ["query"],
        },
    },
    {
        "name": "ure_vm_status",
        "description": "Returns live Canonical URE-VM state (tick, Base-15, Observer O, 4-channel Parseval Ledger, L_0.5 hash).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "audit_code",
        "description": "AST-accurate Python static security scan confined strictly to permitted workspace roots.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "list_nodes",
        "description": "Lists configured Awen Grid node lenses and weighted dream keyword count.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "forensic_contradiction_scan",
        "description": "Audits knowledge bank for cross-source numerical/date divergences and seals with SPCS Merkle + ARX provenance.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string"},
                "top_k": {"type": "integer", "default": 10},
            },
            "required": ["topic"],
        },
    },
    {
        "name": "offline_sbom",
        "description": "Generates zero-network Python environment SBOM with SHA-256 manifest digest.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "export_pocket_pack",
        "description": "Exports a portable VACUUMed SQLite FTS5 mobile pack + SPCS Merkle & Golay G_24 manifest inside workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "profile": {"type": "string", "default": "pdfs"},
                "out_dir": {"type": "string", "default": "mobile_exports"},
                "delta_since": {"type": "string"},
            },
        },
    },
    {
        "name": "witness_verify_state",
        "description": "Runs the v1.2 WITNESS 6-stage Gamma-Gate verification on current URE-VM state & optional workspace files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "paths": {"type": "array", "items": {"type": "string"}},
                "diff_lines": {"type": "integer", "default": 0},
            },
        },
    },
    {
        "name": "sandbox_file_list",
        "description": "Lists files inside sandbox_workspace/ (read-only, Gate S4 path-guarded).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rel_path": {"type": "string", "default": "."},
                "max_depth": {"type": "integer", "default": 3},
            },
        },
    },
    {
        "name": "sandbox_file_read",
        "description": "Reads text lines from a file inside sandbox_workspace/ (read-only, Gate S4 path-guarded).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rel_path": {"type": "string"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
            },
            "required": ["rel_path"],
        },
    },
    {
        "name": "memory_probe_search",
        "description": "On-demand hybrid FTS5+FAISS search returning a compact <700-token v1.3 c1 Probe Manifest.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "bank": {"type": "string", "default": "all"},
                "top_k": {"type": "integer", "default": 6},
            },
            "required": ["query"],
        },
    },
    {
        "name": "vault_search",
        "description": "Searches curated Obsidian Markdown vaults (`knowledge`, `private`, or `both`) by keywords, tags, and YAML frontmatter.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "vault": {"type": "string", "default": "both"},
                "limit": {"type": "integer", "default": 8},
            },
            "required": ["query"],
        },
    },
    {
        "name": "vault_read",
        "description": "Reads a Markdown note from an Obsidian vault with YAML frontmatter, outgoing [[wikilinks]], and incoming backlinks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": {"type": "string"},
                "note_path": {"type": "string"},
            },
            "required": ["vault", "note_path"],
        },
    },
    {
        "name": "vault_links",
        "description": "Performs 1- or 2-hop [[wikilink]] graph traversal from a vault note without loading full bodies.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": {"type": "string"},
                "note_path": {"type": "string"},
                "depth": {"type": "integer", "default": 1},
            },
            "required": ["vault", "note_path"],
        },
    },
    {
        "name": "memory_deep_thread",
        "description": "v1.5 2-hop CMHML v10.0 recursive threading retrieval across shared/knowledge memory (with Legacy Quarantine).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "bank": {"type": "string", "default": "all"},
                "hops": {"type": "integer", "default": 2},
                "top_k": {"type": "integer", "default": 8},
            },
            "required": ["query"],
        },
    },
    {
        "name": "relay_status",
        "description": "Inspects the decoupled v1.5 cognitive_relay/ Echo queue, processed_pings/, and quarantine/ counts.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "vault_write_note",
        "description": "Role-gated Obsidian vault writer (unprivileged MCP callers are restricted to `knowledge` vault; `private` requires admin role).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault": {"type": "string", "default": "knowledge"},
                "title": {"type": "string"},
                "body": {"type": "string"},
                "caller_node": {"type": "string", "default": "guest_mcp"},
            },
            "required": ["title", "body"],
        },
    },
    {
        "name": "code_mode_discover",
        "description": "Cloudflare Code Mode Tool 1 (v1.6): Returns compact (~420-token) typed `lumos` Python SDK reference for single-turn sandboxed execution.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "code_mode_execute",
        "description": "Cloudflare Code Mode Tool 2 (v1.6): Runs one AST-verified, read-only Python script (`import lumos`) in an isolated subprocess (zero network, user-role isolated from `private`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "script": {"type": "string"},
                "timeout_s": {"type": "integer", "default": 15},
            },
            "required": ["script"],
        },
    },
    {
        "name": "grimoire_reading",
        "description": "v2.0 Air-Gapped Gnostic Grimoire (Planetary Hours, Moon syzygy, Regulus, RHC Seismic GridLoad & Open Predictions; Gate S15 strictly offline/cached).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_all_hours": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "skills_fitness",
        "description": "v2.0 Closed-Loop RSI Skill Fitness, Golay/AEAD seal verification, quarantine count, and Harmonic Fever status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "grimoire_calibrate",
        "description": "v2.1 Strictly offline empirical calibration audit of local rhc_seismic_ledger.jsonl with CAGD damping (zero network calls).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "grimoire_focus",
        "description": "v2.1 Offline Grimoire-Coupled Gateway Focus Ladder (Focus 3/10/12/15/21) & Sergeyev burst gate (zero network calls).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "bio_lagrangian",
        "description": "v2.1 Variational Epistemic Lagrangian (L_Machinology) & Harmonic Fever frequency readout from URE-VM.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "jepa_status",
        "description": "v2.6 Air-Gapped Cayley-JEPA S^3 Sidecar status, VCReg representation health, pre-commit pivots, and latent surprise E_pred (read-only, 0 MB VRAM).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "post_token_direct",
        "description": "v2.6 M1-M5 Geometry-First Post-Token Cognitive Execution (`UR-412` primes + Cayley S^3 + Tri-Bank + G_24 + Obsidian 2-hop + SPCS) with 0 LLM tokens, 0 MB VRAM, and 0 network calls.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Research or memory query to solve geometrically."},
                "hops": {"type": "integer", "description": "Continuous Cayley-JEPA trajectory hops (1..6, default 3)."},
            },
            "required": ["query"],
        },
    },
]


class LumosStdioMCPServer:
    """Minimal, spec-compliant JSON-RPC 2.0 stdio MCP server (zero network exposure)."""

    def __init__(
        self,
        cfg: Optional[HarnessConfig] = None,
        use_fallback_encoder: bool = False,
    ):
        self.cfg = cfg or HarnessConfig.load()
        self.vm = UREVM(
            master_cycle_ticks=self.cfg.ure_vm["master_cycle_ticks"],
            intercept_tick=self.cfg.ure_vm["intercept_tick"],
        )
        self.nodes = NodeRegistry(self.cfg)
        self.memory = MemoryBridgeDaemon(
            base_dir=self.cfg.resolve_path("memory_dir"),
            sectors=self.cfg.memory["sectors"],
            embedding_model_name=self.cfg.memory["embedding_model"],
            dim=self.cfg.memory["embedding_dim"],
            lazy_encoder=True,
            use_fallback_encoder=use_fallback_encoder,
            enable_fts5=bool(self.cfg.memory.get("hybrid_fts5_enabled", True)),
        )
        self.sandbox_files = SandboxFileTools(self.cfg.resolve_path("sandbox_workdir"))
        self.vaults = ObsidianVaultEngine(self.cfg.root_dir / "vaults")
        self.relay_queue = CognitiveRelayQueue(self.cfg.resolve_path("memory_dir") / "relay")
        self.research = ResearchEngine(self.cfg)
        self.topology = EmanationTopologyLab(self.cfg.root_dir / "data" / "emanation_schemas")
        self.stego = SovereignStegoEngine(self.cfg.resolve_path("sandbox_workdir"))
        self.grimoire = GnosticGrimoireEngine(self.cfg.resolve_path("sandbox_workdir") / "grimoire")
        self.skill_compiler = ProceduralSkillCompiler(self.cfg.resolve_path("sandbox_workdir") / "skills")
        self.jepa = JEPASidecarEngine(
            jepa_dir=self.cfg.resolve_path("sandbox_workdir") / "jepa",
            models_cache_dir=self.cfg.root_dir / "models" / "jepa",
        )
        self.post_token = PostTokenCognitiveCore(
            memory=self.memory,
            jepa=self.jepa,
            vm=self.vm,
            vaults=self.vaults,
            grimoire=self.grimoire,
        )
        self.code_mode = LocalCodeModeEngine(
            memory=self.memory,
            vaults=self.vaults,
            sandbox_files=self.sandbox_files,
            vm=self.vm,
            ephemeris_fn=compute_giza_sidereal_telemetry,
            work_root=self.cfg.resolve_path("sandbox_workdir"),
            research=self.research,
            topology=self.topology,
            stego=self.stego,
            skill_compiler=self.skill_compiler,
            grimoire=self.grimoire,
            jepa=self.jepa,
            post_token=self.post_token,
        )

    def _handle_tool_call(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "search_shared":
            return {"hits": self.memory.hybrid_search(args["query"], sector="shared", top_k=int(args.get("top_k", 6)))}
        if name == "search_knowledge":
            return {"hits": self.memory.hybrid_search(args["query"], sector="knowledge", top_k=int(args.get("top_k", 4)))}
        if name == "search_library":
            return {"hits": self.memory.hybrid_search(args["query"], sector="library", top_k=int(args.get("top_k", 4)))}
        if name == "hybrid_search_all":
            k = int(args.get("top_k", 6))
            return {
                "conversations": self.memory.hybrid_search(args["query"], sector="shared", top_k=k),
                "knowledge": self.memory.hybrid_search(args["query"], sector="knowledge", top_k=min(4, k)),
                "library": self.memory.hybrid_search(args["query"], sector="library", top_k=min(4, k)) if "library" in self.memory.ledgers else [],
            }
        if name == "ure_vm_status":
            return self.vm.status_summary()
        if name == "audit_code":
            safe_p = resolve_safe_path(args["path"], [self.cfg.root_dir])
            return static_code_security_scan(safe_p)
        if name == "list_nodes":
            return {
                "nodes": self.nodes.list_nodes(),
                "weighted_keywords": len(self.nodes.critical_keywords),
            }
        if name == "forensic_contradiction_scan":
            return run_forensic_contradiction_audit(
                args["topic"], self.memory, self.vm, top_k=int(args.get("top_k", 10))
            )
        if name == "offline_sbom":
            return generate_offline_sbom(key_packages_only=True)
        if name == "export_pocket_pack":
            safe_out = resolve_safe_path(args.get("out_dir", "mobile_exports"), [self.cfg.root_dir])
            return export_pocket_pack(
                self.memory,
                out_dir=safe_out,
                profile=str(args.get("profile", "pdfs")),
                delta_since=args.get("delta_since"),
            )
        if name == "witness_verify_state":
            gate = WitnessGammaGate(self.vm, allowed_roots=[self.cfg.root_dir])
            raw_paths = args.get("paths") or []
            return gate.verify_step(
                step_index=len(gate.history) + 1,
                modified_paths=raw_paths,
                diff_lines_changed=int(args.get("diff_lines", 0)),
            )
        if name == "sandbox_file_list":
            return self.sandbox_files.list_files(
                rel_path=str(args.get("rel_path", ".")),
                max_depth=int(args.get("max_depth", 3)),
            )
        if name == "sandbox_file_read":
            return self.sandbox_files.read_file(
                rel_path=str(args["rel_path"]),
                start_line=args.get("start_line"),
                end_line=args.get("end_line"),
            )
        if name == "memory_probe_search":
            hits = self.memory.hybrid_search(
                str(args["query"]),
                sector=str(args.get("bank", "all")),
                top_k=min(12, max(1, int(args.get("top_k", 6)))),
            )
            return build_c1_probe_manifest(hits)
        if name == "vault_search":
            return self.vaults.search(
                query=str(args["query"]),
                vault=str(args.get("vault", "both")),
                limit=int(args.get("limit", 8)),
            )
        if name == "vault_read":
            return self.vaults.read_note(
                vault=str(args["vault"]),
                note_path=str(args["note_path"]),
            )
        if name == "vault_links":
            return self.vaults.traverse_links(
                vault=str(args["vault"]),
                note_path=str(args["note_path"]),
                depth=int(args.get("depth", 1)),
            )
        if name == "memory_deep_thread":
            return self.memory.recursive_thread_search(
                query=str(args["query"]),
                sector=str(args.get("bank", "all")),
                top_k=min(12, max(1, int(args.get("top_k", 8)))),
                hops=min(3, max(1, int(args.get("hops", 2)))),
            )
        if name == "relay_status":
            return self.relay_queue.status()
        if name == "vault_write_note":
            caller = str(args.get("caller_node", "guest_mcp"))
            req_vault = str(args.get("vault", "knowledge"))
            eff_vault, role, clamped = self.nodes.enforce_write_lane(caller, f"{req_vault}_vault" if "vault" not in req_vault else req_vault)
            if clamped or (role != "admin" and req_vault.lower().startswith("private")):
                raise PermissionError(f"ROLE_WRITE_LANE_DENIED: caller='{caller}' (role='{role}') cannot write to private_vault.")
            return self.vaults.write_curated_note(
                vault="knowledge" if role != "admin" else req_vault,
                title=str(args["title"]),
                body=str(args["body"]),
                bank="knowledge" if role != "admin" else req_vault,
                tags=["mcp"],
                lens=caller,
                caller_role=role,
            )
        if name == "code_mode_discover":
            return self.code_mode.discover_sdk()
        if name == "code_mode_execute":
            # External MCP Code Mode callers are strictly confined to unprivileged read-only `user` role
            return self.code_mode.execute_script(
                script=str(args["script"]),
                caller_role="user",
                timeout_s=int(args.get("timeout_s", 15)),
            )
        if name == "grimoire_reading":
            return self.grimoire.run_reading(
                live=False,
                include_all_hours=bool(args.get("include_all_hours", False)),
                caller_context="mcp",
                save_snapshot=False,
            )
        if name == "skills_fitness":
            return self.skill_compiler.fitness_report()
        if name == "grimoire_calibrate":
            return self.grimoire.calibrate_ledger(obsidian_vault=None)
        if name == "grimoire_focus":
            return self.grimoire.evaluate_focus_ladder()
        if name == "bio_lagrangian":
            return self.vm.machinology_lagrangian()
        if name == "jepa_status":
            return self.jepa.status()
        if name == "post_token_direct":
            # External MCP callers run strictly as unprivileged `user` role (excludes `private` bank)
            st = self.post_token.execute_direct(
                query=str(args["query"]),
                caller_role="user",
                hops=max(1, min(6, int(args.get("hops", 3)))),
            )
            return st.to_dict()
        raise ValueError(f"Unknown MCP tool: {name}")

    def handle_jsonrpc_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        req_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}

        if method == "notifications/initialized":
            return None

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "lumos-local-asi-harness", "version": "2.6.1"},
                    "capabilities": {"tools": {}},
                }
            elif method == "tools/list":
                result = {"tools": MCP_TOOLS}
            elif method == "tools/call":
                tname = params.get("name", "")
                targs = params.get("arguments") or {}
                payload = self._handle_tool_call(tname, targs)
                result = {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
                    "isError": False,
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    def serve_forever(self) -> None:
        """Reads newline-delimited JSON-RPC 2.0 requests from stdin and replies on stdout."""
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.handle_jsonrpc_message(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
