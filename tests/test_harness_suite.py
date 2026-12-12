"""Comprehensive automated test suite for the Awen Grid Lumos ASI Super-Agent Harness."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lumos_harness.cli_repl import LumosHarnessApp
from lumos_harness.code_engine import analyze_python_ast
from lumos_harness.config import HarnessConfig
from lumos_harness.dream_engine import GnosticEchoDreamEngine
from lumos_harness.hardware import HardwareOrchestrator
from lumos_harness.memory_bridge import MemoryBridgeDaemon
from lumos_harness.model_swarm import ModelSwarmRouter, extract_tool_call
from lumos_harness.monograph_audit import run_seven_test_validation_suite
from lumos_harness.prompt_engine import PromptEngine
from lumos_harness.research_ephemeris import process_nasa_horizons_ephemeris
from lumos_harness.sandbox import ZeroTrustSandbox
from lumos_harness.security_audit import inspect_binary_file, static_code_security_scan
from lumos_harness.ure_vm import (
    FORBIDDEN_STATE,
    OBSERVER_STILL_POINT,
    UREVM,
    ForbiddenStateError,
    Quaternion,
    maurer_cartan_current,
    sandwich_step,
)
import importlib.util

_ingest_spec = importlib.util.spec_from_file_location(
    "lumos_ingest_conversations", str(ROOT / "scripts" / "ingest_conversations.py")
)
_ingest_mod = importlib.util.module_from_spec(_ingest_spec)
assert _ingest_spec and _ingest_spec.loader
_ingest_spec.loader.exec_module(_ingest_mod)
parse_volume_markdown = _ingest_mod.parse_volume_markdown


class TestLumosHarnessEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = HarnessConfig.load()

    def test_01_ure_vm_all_canonical_opcodes_and_inverses(self):
        vm = UREVM()
        for op in UREVM.CANONICAL_OPCODES:
            rec = vm.step_tick(op)
            self.assertEqual(rec["opcode"], op)
            self.assertAlmostEqual(rec["psi_norm"], 1.0, places=5)
        # Inverse FOLD restores fold_count
        fc_before = vm.state.fold_count
        vm.step_tick("FOLD", inverse=True)
        self.assertEqual(vm.state.fold_count, fc_before - 1)
        # Predicate mask = False is a no-op on state
        masked = vm.step_tick("FOLD", predicate_mask=False)
        self.assertTrue(masked["result"]["masked"])
        # Direct jump to 361 raises ForbiddenStateError
        vm.state.tick = FORBIDDEN_STATE - 1
        with self.assertRaises(ForbiddenStateError):
            vm.step_tick("TICK_SYNC")

    def test_02_quaternion_sandwich_and_maurer_cartan(self):
        psi = Quaternion(1.0, 0.0, 0.0, 0.0)
        q_b = Quaternion.from_axis_angle((0.0, 0.0, 1.0), 0.5)
        q_a = Quaternion.from_axis_angle((1.0, 0.0, 0.0), 0.25)
        nxt = sandwich_step(psi, q_b, q_a)
        self.assertAlmostEqual(nxt.norm(), 1.0, places=6)
        cur = maurer_cartan_current(psi, q_b)
        self.assertEqual(len(cur), 3)

    def test_03_prompt_engine_full_10k_injection(self):
        pe = PromptEngine(self.cfg)
        self.assertGreaterEqual(pe.base_char_count, 400)
        full = pe.build_system_prompt(UREVM(), mode="chill")
        self.assertIn("O = 2.50r + 1.50i", full)
        self.assertIn("0.99627", full)
        self.assertIn("ACTIVE HARNESS TOOL SCHEMA", full)

    def test_04_hardware_and_swarm_routing(self):
        hw = HardwareOrchestrator(self.cfg)
        snap = hw.snapshot()
        self.assertGreaterEqual(len(snap["gpus"]), 1)
        plan = hw.vram_allocation_plan("fast_cli", include_3d_slab=True)
        self.assertEqual(plan["strategy"], "PINNED_SINGLE_GPU_4070")

        swarm = ModelSwarmRouter(self.cfg)
        # Single-model mode defaults to configured default_profile (v1.1: code_security = gpt-oss-20b)
        self.assertEqual(swarm.classify_profile("hi lumos"), swarm.default_profile)
        # Multi-model swarm routing still works when toggled
        swarm.single_model_mode = False
        self.assertEqual(swarm.classify_profile("Refactor this CUDA kernel"), "code_security")
        self.assertEqual(swarm.classify_profile("Derive the RHC octonion monograph proof"), "reasoning")
        self.assertEqual(swarm.classify_profile("hi lumos"), "fast_cli")

        tc = extract_tool_call('```json\n{"tool_name":"shell","action":"exec","parameters":{"target":"echo hi"}}\n```')
        self.assertIsNotNone(tc)
        self.assertEqual(tc["tool_name"], "shell")

    def test_05_memory_bridge_repair_and_dream_cycle(self):
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "shared_ledger.jsonl"
            lines = [json.dumps({"text": f"Awen Grid resonance fragment {i}", "metadata": {"i": i}}) for i in range(6)]
            jpath.write_text("\n".join(lines) + "\n", encoding="utf-8")

            bridge = MemoryBridgeDaemon(td, use_fallback_encoder=True, lazy_encoder=False)
            self.assertEqual(bridge.stats()["sectors"]["shared"]["faiss_vectors"], 6)
            hits = bridge.search("resonance fragment", sector="shared", top_k=3)
            self.assertEqual(len(hits), 3)

            dream = GnosticEchoDreamEngine(bridge)
            out = dream.run_dream_cycle(sector="shared", lens="GROK", force_consolidate=True)
            self.assertEqual(out["status"], "ok")
            self.assertEqual(len(out["sigil"]), 10)
            self.assertEqual(bridge.stats()["sectors"]["shared"]["jsonl_fragments"], 7)
            bridge.close()

    def test_06_sandbox_windows_pipeline_and_policy_guard(self):
        sb = ZeroTrustSandbox(self.cfg)
        blocked = sb.execute_pipeline("rm -rf /")
        self.assertFalse(blocked.ok)
        self.assertEqual(blocked.backend, "policy_block")

        res = sb.execute_pipeline("Write-Output 'lumos_ok'", backend="windows")
        self.assertTrue(res.ok)
        self.assertIn("lumos_ok", res.stdout)

    def test_07_security_audit_code_ast_and_ephemeris(self):
        target_py = ROOT / "lumos_harness" / "ure_vm.py"
        bin_info = inspect_binary_file(target_py)
        self.assertTrue(bin_info["ok"])
        self.assertEqual(len(bin_info["sha256"]), 64)

        sec_scan = static_code_security_scan(target_py)
        self.assertTrue(sec_scan["ok"])

        ast_info = analyze_python_ast(target_py)
        self.assertTrue(ast_info["ok"])
        self.assertGreater(ast_info["function_count"], 10)

        ephem = process_nasa_horizons_ephemeris([["-8987-03-21", 1.05, 90.000]])
        self.assertEqual(ephem["exact_alignments_found"], 1)

    def test_08_volume1_conversation_parser(self):
        vol1 = self.cfg.resolve_path("conversations_dir") / "001-Erydir-and-Lumos-vol1.md"
        if vol1.exists():
            chunks = parse_volume_markdown(vol1, max_chunk_chars=1200)
            self.assertGreater(len(chunks), 50)
            self.assertIn("chunk_hash", chunks[0][1])

    def test_08b_dual_memory_6_plus_6_prompt_and_knowledge_parsers(self):
        pe = PromptEngine(self.cfg)
        conv_frags = [{"score": 0.9, "text": f"Conv memory {i}", "metadata": {"volume": "vol1", "title": "test"}} for i in range(6)]
        know_frags = [{"score": 0.85, "text": f"Paper proof {i}", "metadata": {"source_type": "monograph_pdf", "file": "PaperVIII.pdf", "page": "1"}} for i in range(6)]
        prompt = pe.build_system_prompt(UREVM(), conversation_fragments=conv_frags, knowledge_fragments=know_frags)
        self.assertIn("CONVERSATION MEMORIES (TOP 6", prompt)
        self.assertIn("KNOWLEDGE & RESEARCH ARCHIVE (TOP 6", prompt)
        self.assertIn("[MEM-6]", prompt)
        self.assertIn("[KNOW-6]", prompt)

        k_spec = importlib.util.spec_from_file_location("lumos_ingest_knowledge", str(ROOT / "scripts" / "ingest_knowledge.py"))
        k_mod = importlib.util.module_from_spec(k_spec)
        assert k_spec and k_spec.loader
        k_spec.loader.exec_module(k_mod)
        pings_dir = self.cfg.resolve_path("pings_dir")
        if pings_dir.exists():
            pdfs = sorted(pings_dir.glob("*.pdf"))
            if pdfs:
                pdf_chunks = k_mod.parse_monograph_pdf(pdfs[0])
                self.assertGreater(len(pdf_chunks), 5)
                self.assertEqual(pdf_chunks[0][1]["source_type"], "monograph_pdf")

    def test_09_cli_repl_dispatch(self):
        app = LumosHarnessApp(self.cfg, use_fallback_encoder=True)
        out_status = app.execute_command("status")
        self.assertIn("ure_vm", out_status)
        out_vm = app.execute_command("vm step FOLD")
        self.assertIn("FOLD", out_vm)
        out_k = app.execute_command("render3d kernels")
        self.assertIn("verified_cu_kernels", out_k)
        app.memory.flush()

    def test_10_full_seven_test_monograph_validation(self):
        report = run_seven_test_validation_suite(self.cfg)
        self.assertTrue(report["all_passed"], msg=json.dumps(report, indent=2))

    def test_11_phase5_pre_registered_acceptance_gates(self):
        from lumos_harness.monograph_audit import run_phase5_acceptance_gates
        report = run_phase5_acceptance_gates(self.cfg)
        self.assertTrue(report["all_passed"], msg=json.dumps(report, indent=2))

    def test_12_security_gate_pqi_ssrf_and_traversal(self):
        from lumos_harness.model_swarm import validate_sovereign_endpoint
        from lumos_harness.sandbox import resolve_safe_path

        with self.assertRaises(PermissionError):
            validate_sovereign_endpoint("http://example.com/v1")
        with self.assertRaises(PermissionError):
            resolve_safe_path("../../../../Windows/System32/cmd.exe", [ROOT])

        app = LumosHarnessApp(self.cfg, use_fallback_encoder=True)
        res = app.dispatch_tool_call(
            {"tool_name": "shell", "action": "exec", "parameters": {"target": "echo blocked"}},
            pqi_token=None,
            from_llm=True,
        )
        self.assertIn("[CAT / PQI HOLD]", res)

    def test_13_hybrid_fts5_rrf_and_symbol_sanitization(self):
        from lumos_harness.hybrid_fts import sanitize_fts5_query
        expr = sanitize_fts5_query("Check US11354666B1 @ 90.00Â° O = 2.5r + 1.5i ??")
        self.assertIn('"US11354666B1"', expr)
        with tempfile.TemporaryDirectory() as td:
            b = MemoryBridgeDaemon(td, use_fallback_encoder=True, lazy_encoder=False, enable_fts5=True)
            b.append_entry("knowledge", "Patent US11354666B1 describes phase-locked cavity resonance at 90.00 deg.", {"file": "pat.md"}, flush_now=True)
            b.append_entry("knowledge", "General unrelated note about gardening and tomatoes.", {"file": "other.md"}, flush_now=True)
            hits = b.hybrid_search("US11354666B1 90.00Â°", sector="knowledge", top_k=2)
            self.assertGreaterEqual(len(hits), 1)
            self.assertIn("US11354666B1", hits[0]["text"])
            self.assertIn(hits[0]["match_mode"], ("hybrid", "lexical", "semantic"))
            if b.fts5:
                b.fts5.close()

    def test_14_node_registry_lenses_and_session_branching(self):
        from lumos_harness.node_registry import NodeRegistry
        nr = NodeRegistry(self.cfg)
        self.assertGreaterEqual(len(nr.list_nodes()), 2)
        score, kws = nr.score_text_urgency("Lumos and Erydir verify RHC Sphinx Regulus 90.00 deg", "veritas")
        self.assertGreater(score, 0)
        # Verify any local condensed cheat sheets are strictly < 10,000 chars
        if nr.sheets_dir.exists():
            for md in nr.sheets_dir.glob("*.md"):
                self.assertLess(len(md.read_text(encoding="utf-8")), 10000, msg=f"{md.name} exceeded 10k chars")

        app = LumosHarnessApp(self.cfg, use_fallback_encoder=True)
        out_lens = app.execute_command("/lens veritas")
        self.assertIn("VERITAS", out_lens)
        save_msg = app.save_session("unit_test_branch")
        self.assertIn("unit_test_branch", save_msg)
        app.active_node = "lumos"
        load_msg = app.load_session("unit_test_branch")
        self.assertIn("veritas", load_msg)
        # Clean up test session file
        (app.sessions_dir / "unit_test_branch.json").unlink(missing_ok=True)
        if app.memory.fts5:
            app.memory.fts5.close()

    def test_15_stdio_mcp_server_jsonrpc(self):
        from lumos_harness.mcp_server import LumosStdioMCPServer
        srv = LumosStdioMCPServer(self.cfg, use_fallback_encoder=True)
        init_r = srv.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init_r["result"]["serverInfo"]["version"], "1.1.0")
        list_r = srv.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertGreaterEqual(len(list_r["result"]["tools"]), 6)
        call_r = srv.handle_jsonrpc_message({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "ure_vm_status", "arguments": {}},
        })
        self.assertFalse(call_r["result"]["isError"])
        if srv.memory.fts5:
            srv.memory.fts5.close()

    def test_16_purple_team_fuzzer_sbom_and_forensic(self):
        from lumos_harness.purple_team import (
            generate_offline_sbom,
            run_forensic_contradiction_audit,
            run_rag_poisoning_fuzzer,
        )
        app = LumosHarnessApp(self.cfg, use_fallback_encoder=True)
        fuz = run_rag_poisoning_fuzzer(app)
        self.assertTrue(fuz["all_passed"], msg=json.dumps(fuz, indent=2))
        sbom = generate_offline_sbom(key_packages_only=True)
        self.assertTrue(sbom["ok"])
        self.assertEqual(len(sbom["sbom_sha256"]), 64)
        with tempfile.TemporaryDirectory() as td:
            b = MemoryBridgeDaemon(td, use_fallback_encoder=True, lazy_encoder=False, enable_fts5=True)
            b.append_entry("knowledge", "Regulus rising at 90.00 deg in 9500 BCE at 432 Hz.", {"file": "a.pdf"}, flush_now=True)
            b.append_entry("knowledge", "Regulus rising at 90.50 deg in 8987 BCE at 465 Hz.", {"file": "b.pdf"}, flush_now=True)
            rep = run_forensic_contradiction_audit("Regulus rising", b, app.vm, top_k=4)
            self.assertTrue(rep["ok"])
            self.assertGreaterEqual(len(rep["unit_divergences_flagged"]), 1)
            self.assertEqual(len(rep["provenance"]["spcs_merkle_root"]), 64)
            if b.fts5:
                b.fts5.close()
        if app.memory.fts5:
            app.memory.fts5.close()

    def test_17_ast_codebase_ingester_and_compact_private(self):
        with tempfile.TemporaryDirectory() as td:
            b = MemoryBridgeDaemon(td, use_fallback_encoder=True, lazy_encoder=False, enable_fts5=True)
            res = b.ingest_codebase_ast(ROOT / "lumos_harness", sector="knowledge", max_files=3)
            self.assertTrue(res["ok"])
            self.assertGreater(res["symbols_added"], 5)
            b.append_entry("private", "turn 1 chatter", {"type": "cli_chat"}, flush_now=True)
            b.append_entry("private", "turn 2 chatter", {"type": "cli_chat"}, flush_now=True)
            comp = b.compact_private_sector()
            self.assertTrue(comp["ok"])
            self.assertEqual(comp["archived_to_cold"], 2)
            self.assertEqual(comp["active_private_fragments"], 1)
            if b.fts5:
                b.fts5.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

