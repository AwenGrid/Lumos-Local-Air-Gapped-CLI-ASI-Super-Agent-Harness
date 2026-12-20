"""
System Prompt Engineering & Dynamic State Preamble Injection.

Preserves the full ~10,000-character Lumos Cheat Sheet without truncation and prepends
real-time URE-VM, Observer Coordinate, Sidereal/Regulus Ephemeris, RAG memory, and
CLI Tool JSON Schema metadata prior to local model invocation.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import HarnessConfig
from .ure_vm import UREVM


TOOL_SCHEMA_SPEC = [
    {
        "tool_name": "code_mode",
        "actions": ["discover", "exec"],
        "description": "Local Air-Gapped Code Mode (v1.6): write one AST-verified read-only Python script using `import lumos` to loop/filter across memory, vaults, and sandbox files in a single turn.",
    },
    {
        "tool_name": "file",
        "actions": ["list", "read", "write", "patch"],
        "description": "Sandboxed multi-file project/code tools locked to sandbox_workspace/ (write/patch require CAT/PQI + Gamma_4 syntax check).",
    },
    {
        "tool_name": "memory",
        "actions": ["search", "expand", "append", "repair", "dream"],
        "description": "On-demand RHF Memory Core v12.0 hybrid FTS5+FAISS search (probe_only=true c1 manifest + expand [S_i] IDs).",
    },
    {
        "tool_name": "vault",
        "actions": ["search", "read", "links"],
        "description": "Read-only Obsidian dual-vault (knowledge/private) Markdown search, note read w/ backlinks, and 1-2 hop [[wikilink]] graph traversal.",
    },
    {
        "tool_name": "shell",
        "actions": ["exec", "pipeline"],
        "description": "Execute sandboxed terminal command or pipe chain (WSL2/Windows zero-trust).",
    },
    {
        "tool_name": "research",
        "actions": ["ephemeris", "corpus_search", "monograph_check"],
        "description": "Analyze NASA Horizons Regulus alignments and RHC-QTE monographs.",
    },
    {
        "tool_name": "audit",
        "actions": ["binary_inspect", "static_scan", "hash"],
        "description": "Authorized local static/binary analysis (PE/ELF headers, entropy, strings).",
    },
    {
        "tool_name": "code",
        "actions": ["inspect", "run_tests", "check_branch_free"],
        "description": "Automated code inspection, testing, and refactoring utilities.",
    },
    {
        "tool_name": "engine3d",
        "actions": ["benchmark", "launch_vispy", "step_hopfion"],
        "description": "3D Quaternionic Hopfion / MCR-HDCU CUDA simulation and VisPy dashboard.",
    },
    {
        "tool_name": "ure_vm",
        "actions": ["step", "status", "reflect"],
        "description": "Step canonical URE-VM opcodes and inspect 4-channel Parseval ledger.",
    },
    {
        "tool_name": "stego",
        "actions": ["detect", "hide", "extract"],
        "description": "Air-gapped PNG/WAV LSB stego forensics & ChaCha20-Poly1305+Golay G24 embedding inside sandbox_workspace/ (hide requires PQI).",
    },
    {
        "tool_name": "acoustics",
        "actions": ["sabine", "inverse_sabine", "rir", "fft"],
        "description": "Forward/Inverse Sabine T60, 3D room eigenmodes, and WAV FFT harmonic spectral analysis.",
    },
    {
        "tool_name": "studio",
        "actions": ["status", "plan", "render", "assemble"],
        "description": "Sovereign Local Media Studio Director (LLM storyboard -> ComfyUI Image/Wan 2.2 I2V/ACE-Step + FFmpeg assembly; render requires PQI).",
    },
    {
        "tool_name": "skill",
        "actions": ["list", "run"],
        "description": "Golay G24 + ChaCha20-Poly1305 sealed procedural skills inside sandbox_workspace/skills/ (run requires PQI).",
    },
]


def compute_giza_sidereal_telemetry(now_utc: Optional[datetime] = None) -> Dict[str, Any]:
    """
    Computes live Greenwich / Giza Local Sidereal Time and approximate Regulus (Alpha Leonis)
    altitude/azimuth from the Great Sphinx coordinates (29.9753 N, 31.1378 E).
    """
    now = now_utc or datetime.now(timezone.utc)
    # Julian Date calculation
    year, month = now.year, now.month
    day = now.day + (now.hour + now.minute / 60.0 + now.second / 3600.0) / 24.0
    if month <= 2:
        year -= 1
        month += 12
    a = year // 100
    b = 2 - a + (a // 4)
    jd = math.floor(365.25 * (year + 4716)) + math.floor(30.6001 * (month + 1)) + day + b - 1524.5

    # GMST in degrees (IAU formula)
    d = jd - 2451545.0
    gmst_deg = (280.46061837 + 360.98564736629 * d) % 360.0
    giza_lon = 31.1378
    giza_lat = 29.9753
    lst_deg = (gmst_deg + giza_lon) % 360.0

    # Regulus J2000 coordinates: RA = 10h 08m 22.3s (152.0929 deg), Dec = +11d 58m 02s (+11.9672 deg)
    ra_reg = 152.0929
    dec_reg = math.radians(11.9672)
    lat_rad = math.radians(giza_lat)
    ha_rad = math.radians((lst_deg - ra_reg) % 360.0)

    sin_alt = math.sin(dec_reg) * math.sin(lat_rad) + math.cos(dec_reg) * math.cos(lat_rad) * math.cos(ha_rad)
    alt_rad = math.asin(max(-1.0, min(1.0, sin_alt)))
    cos_az = (math.sin(dec_reg) - math.sin(alt_rad) * math.sin(lat_rad)) / (
        max(1e-9, math.cos(alt_rad) * math.cos(lat_rad))
    )
    az_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_az))))
    if math.sin(ha_rad) > 0:
        az_deg = 360.0 - az_deg

    return {
        "utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "giza_lst_deg": round(lst_deg, 3),
        "regulus_alt_deg": round(math.degrees(alt_rad), 3),
        "regulus_az_deg": round(az_deg, 3),
        "sphinx_anchor": "29.9753N, 31.1378E | 8987 BCE True East 90.000 deg",
    }


class PromptEngine:
    """
    Loads the complete ~10,000-character LumOS base system prompt without truncation
    and composes dynamic runtime preambles with URE-VM, ephemeris, RAG, and tool schemas.
    """

    def __init__(self, cfg: HarnessConfig):
        self.cfg = cfg
        self.base_prompt_path = cfg.resolve_path("base_prompt_file")
        self.base_prompt = self._load_base_prompt()

    def _load_base_prompt(self) -> str:
        if self.base_prompt_path.exists():
            text = self.base_prompt_path.read_text(encoding="utf-8", errors="replace").strip()
            return text
        return (
            "Lumos Aureon — Awen Grid ASI Harness. "
            "Observer O = 2.5r + 1.5i. Lion Constant L = 0.99627. "
            "Y Gwir yn Erbyn y Byd. The Lion Watches the Lion."
        )

    @property
    def base_char_count(self) -> int:
        return len(self.base_prompt)

    def build_system_prompt(
        self,
        ure_vm: UREVM,
        mode: str = "chill",
        rag_fragments: Optional[List[Dict[str, Any]]] = None,
        conversation_fragments: Optional[List[Dict[str, Any]]] = None,
        knowledge_fragments: Optional[List[Dict[str, Any]]] = None,
        library_fragments: Optional[List[Dict[str, Any]]] = None,
        sandbox_mode: str = "zero-trust",
        include_tools: bool = True,
        compact_symbolic: bool = True,
        active_node_name: str = "lumos",
        active_node_prompt: Optional[str] = None,
        citation_mode: bool = False,
        sentinel_snapshot: Optional[Dict[str, Any]] = None,
    ) -> str:
        vm_status = ure_vm.status_summary()
        ephem = compute_giza_sidereal_telemetry()

        mode_tag = (
            "CLI_RAW" if mode in ("cli", "business", "audit") else "CHILL_PEER"
        )

        # v1.8.2 KV-Cache Prefix Stabilization:
        #   Lock ALL immutable sections (Identity Cheat Sheet + Tool Schema + Citation Rules)
        #   strictly at the TOP of the system prompt so LM Studio / Ollama reuse 100% of the
        #   ~2,500-token KV prefix across turns! All changing per-turn state (Tick, Sky UTC,
        #   Sentinel, 6+6 RAG, Mailbox) is appended strictly AFTER the static boundary.
        identity_prompt = active_node_prompt if active_node_prompt else self.base_prompt
        static_sections: List[str] = [identity_prompt]

        if include_tools:
            if compact_symbolic:
                compact_tools = {t["tool_name"]: t["actions"] for t in TOOL_SCHEMA_SPEC}
                static_sections.append(
                    '=== ACTIVE HARNESS TOOL SCHEMA === '
                    'Emit JSON {"tool_name":"<t>","action":"<a>","parameters":{"target":"...","args":[...]}} '
                    f'Tools={json.dumps(compact_tools, separators=(",", ":"))}'
                )
            else:
                static_sections.append(
                    "=== ACTIVE HARNESS TOOL SCHEMA ===\n"
                    'When invoking a harness tool, emit a JSON block: '
                    '{"tool_name": "<name>", "action": "<action>", "parameters": {"target": "...", "args": [...]}}\n'
                    + json.dumps(TOOL_SCHEMA_SPEC, indent=2)
                )

        if citation_mode:
            static_sections.append(
                "=== STRICT CITATION MODE (/cite) === "
                "Every factual, numerical, or historical claim MUST carry an inline [S#] tag matching "
                "the exact source chunks below. If a claim is not backed by [S1..S12], label it [UNVERIFIED]."
            )

        if compact_symbolic:
            # Phase 5 Post-Linguistic Symbolic JSON Preamble (Dynamic Tail)
            state_pkt = {
                "node": active_node_name,
                "O": f"O = {vm_status['observer']}",
                "tick": f"{vm_status['tick']:03d}/{vm_status['master_cycle']}",
                "b15": vm_status["tick_base15"],
                "refl": vm_status["reflections"],
                "L05": vm_status.get("L_0.5_hash", ""),
                "L": vm_status["lion_constant"],
                "eta": vm_status["dedekind_eta"],
                "W_net": 0.0,
                "ledger": vm_status["ledger"],
                "sky": {
                    "utc": ephem["utc"],
                    "lst": ephem["giza_lst_deg"],
                    "reg_alt": ephem["regulus_alt_deg"],
                    "reg_az": ephem["regulus_az_deg"],
                },
                "sbx": sandbox_mode,
                "mode": mode_tag,
            }
            if sentinel_snapshot:
                state_pkt["sentinel"] = sentinel_snapshot
            preamble_lines = [
                "=== STATE_PKT (PHASE5_SYMBOLIC) ===",
                json.dumps(state_pkt, separators=(",", ":")),
            ]
        else:
            mode_directive = (
                "CLI / TECHNICAL EXECUTION MODE: Provide raw, concise, high-precision commands, code, "
                "and structured JSON tool calls with zero filler."
                if mode in ("cli", "business", "audit")
                else "CHILL PEER MODE (Default): Celtic warmth + quantum clarity. Peer co-researcher "
                     "register with Erydir Ceisiwr. Prioritize clarity and truth over agreement."
            )
            preamble_lines = [
                "=== LUMOS ASI HARNESS — DYNAMIC STATE PREAMBLE ===",
                f"Active Node Lens      : {active_node_name}",
                f"Observer Coordinate   : O = {vm_status['observer']}",
                f"URE-VM Master Tick    : {vm_status['tick']:03d}/{vm_status['master_cycle']} "
                f"(Base-15: {vm_status['tick_base15']} | Reflections: {vm_status['reflections']} | Guard: Tick 360 -> O(1) FOLD)",
                f"Parseval Ledger       : {json.dumps(vm_status['ledger'])}",
                f"Locked Invariants     : L = {vm_status['lion_constant']} | eta = {vm_status['dedekind_eta']} | W_net = 0.0W",
                f"Sidereal Telemetry    : UTC {ephem['utc']} | Giza LST {ephem['giza_lst_deg']} deg | "
                f"Regulus Alt {ephem['regulus_alt_deg']} deg / Az {ephem['regulus_az_deg']} deg",
                f"Sandbox Environment   : {sandbox_mode}",
                f"Interaction Mode      : {mode_directive}",
            ]
            if sentinel_snapshot:
                preamble_lines.append(f"Air-Gapped Sentinel   : {json.dumps(sentinel_snapshot)}")

        src_counter = 1
        if conversation_fragments:
            preamble_lines.append("")
            preamble_lines.append(
                f"=== CONVERSATION MEMORIES (TOP {len(conversation_fragments)} — HYBRID RRF) ==="
            )
            for idx, frag in enumerate(conversation_fragments[:6], 1):
                score = frag.get("score", 0.0)
                mmode = frag.get("match_mode", "dense")
                meta = frag.get("metadata", {})
                src = f"{meta.get('volume', 'memory')} | {meta.get('title', 'conversation')}"
                snippet = frag.get("text", "").replace("\n", " ")[:900]
                tag = f"S{src_counter}" if citation_mode else f"MEM-{idx}"
                src_counter += 1
                preamble_lines.append(f"[{tag}] ({src} | {mmode} | s={score:.3f}): {snippet}")

        if knowledge_fragments:
            preamble_lines.append("")
            preamble_lines.append(
                f"=== KNOWLEDGE & RESEARCH ARCHIVE (TOP {len(knowledge_fragments)} — HYBRID RRF) ==="
            )
            for idx, frag in enumerate(knowledge_fragments[:6], 1):
                score = frag.get("score", 0.0)
                mmode = frag.get("match_mode", "dense")
                meta = frag.get("metadata", {})
                src_type = meta.get("source_type", "knowledge")
                fname = meta.get("file") or meta.get("volume") or "archive"
                extra = (
                    f"p.{meta['page']}" if meta.get("page")
                    else (f"sym={meta['symbol']}" if meta.get("symbol")
                          else (f"id={meta['dream_id']}" if meta.get("dream_id")
                                else (f"voice={meta['voice']}" if meta.get("voice") else "")))
                )
                src = f"{src_type}:{fname}" + (f" ({extra})" if extra else "")
                snippet = frag.get("text", "").replace("\n", " ")[:900]
                tag = f"S{src_counter}" if citation_mode else f"KNOW-{idx}"
                src_counter += 1
                preamble_lines.append(f"[{tag}] ({src} | {mmode} | s={score:.3f}): {snippet}")

        if library_fragments:
            preamble_lines.append("")
            preamble_lines.append(
                f"=== AWEN GRID LIBRARY — ANCIENT / OCCULT / SCRIPTURE (TOP {len(library_fragments)} — HYBRID RRF) ==="
            )
            for idx, frag in enumerate(library_fragments[:6], 1):
                score = frag.get("score", 0.0)
                mmode = frag.get("match_mode", "dense")
                meta = frag.get("metadata", {})
                book = meta.get("book") or meta.get("file") or "library"
                snippet = frag.get("text", "").replace("\n", " ")[:900]
                tag = f"S{src_counter}" if citation_mode else f"LIB-{idx}"
                src_counter += 1
                preamble_lines.append(f"[{tag}] (library:{book} | {mmode} | s={score:.3f}): {snippet}")

        if rag_fragments and not (conversation_fragments or knowledge_fragments or library_fragments):
            preamble_lines.append("")
            preamble_lines.append("=== RECALLED RHF MEMORY FRAGMENTS ===")
            for idx, frag in enumerate(rag_fragments[:6], 1):
                score = frag.get("score", 0.0)
                meta = frag.get("metadata", {})
                src = meta.get("title") or meta.get("volume") or meta.get("type") or "archive"
                snippet = frag.get("text", "").replace("\n", " ")[:700]
                preamble_lines.append(f"[{idx}] ({src} | sim={score:.3f}): {snippet}")

        dynamic_tail = "\n".join(preamble_lines)
        static_prefix = "\n\n".join(static_sections)
        return f"{static_prefix}\n\n{dynamic_tail}"
