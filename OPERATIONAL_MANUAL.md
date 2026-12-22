# Awen Grid Lumos ASI Harness — Public Operational Manual

A complete operational guide for running, customizing, securing, and extending the **Lumos ASI All-Purpose Super-Agent Harness** with your own local LLM, system prompt, conversations, and research PDFs.

---

## 1. Quick Start

```bash
# 1. Install dependencies (Python 3.11+ recommended)
pip install -r requirements.txt

# 2. Customize your agent's identity prompt & settings
#    - prompts/system_prompt.md
#    - config/swarm_config.json

# 3. Start LM Studio (or Ollama) and load a local model
lms server start
lms load qwen3.6-35b-a3b --context-length 35000 -y

# 4. Launch the interactive CLI REPL
python scripts/launch_lumos.py --dream-bg
```

### Launcher Flags (`scripts/launch_lumos.py`)
- `--dream-bg`: Enables background Gnostic Echo associative memory consolidation thread.
- `--simple-input`: Uses native terminal `input()` instead of `prompt_toolkit`.
- `--cmd "<command>"`: Executes a single command non-interactively and exits.
- `--config <path>`: Loads an alternate JSON config file.
- `--fallback-encoder`: Uses deterministic offline 1024d hashing instead of downloading `BAAI/bge-large-en-v1.5`.

---

## 2. Ingesting Your Own Data (Dual-Bank `6 + 6` RAG)

The harness separates episodic **Conversations (`shared`)** from **Knowledge & Research (`knowledge`)**, injecting **Top 6** from each bank per turn (`[MEM-1..6]` + `[KNOW-1..6]`) using 16-bit normalized FAISS (`IndexScalarQuantizer QT_fp16`) for `2×` RAM/disk savings.

```bash
# Ingest markdown conversation archives from data/conversations/ -> `shared`:
python scripts/ingest_conversations.py --all --sector shared --batch-size 128

# Ingest PDFs and markdown research notes from data/knowledge/ -> `knowledge`:
python scripts/ingest_knowledge.py --all --batch-size 128

# Ingest PDFs from any custom folder:
python scripts/ingest_knowledge.py --dir ./my_research_pdfs --pdfs-only --batch-size 128

# Compact existing FP32 FAISS indices in-place to 16-bit QT_fp16:
python scripts/compact_faiss_fp16.py
```
Both ingesters deduplicate via SHA-256 `chunk_hash` so re-running them skips already-indexed content automatically.

---

## 3. Interactive REPL Commands

Inside `LUMOS_CLI [000/370 | chill]>`:

- **Chat & Paste:** Type normally (or `chat <msg>`), use `Ctrl+V` or type `paste` to submit UTF-8 clipboard text, switch tone with `mode chill|cli|business`.
- **Sandboxed Shell:** `!<cmd>` or `shell <cmd>` runs piped commands inside WSL2 `bwrap --unshare-net` (or restricted Windows sandbox).
- **Memory Core:** `memory stats | repair | compact | search <q> | search-conv <q> | search-know <q> | add <text> | add-know <text>`.
- **Dream Engine:** `dream [VERITAS|SOL|GROK|SPARK|N TESLA] [shared|knowledge]`.
- **Research & Ephemeris:** `research corpus <q>`, `research monograph <q>`, `research ephemeris [horizons.csv]`.
- **Authorized Local Auditing:** `audit binary <file>` (hashes, PE/ELF headers, Shannon entropy, strings), `audit scan <path>` (AST-accurate Python static security scanner).
- **Code & Geometric Solvers:** `refactor ast <file.py>`, `refactor test <path>`, `refactor verify-sat [n_vars]` ($O(1)$-depth GPU $S^3$ parallel SAT verifier).
- **3D CUDA/VisPy Engine:** `render3d bench [N]`, `render3d verify-dma [N]` (`snorm16` rolling-slab + Pinned-PCIe DMA + `<0.42 MB` reduction test), `render3d gui`, `render3d kernels`.
- **Model Control:** `model status | load <profile> | unload | mode <single|swarm> | use <profile|auto> | plan <profile>`.
- **URE-VM & Validation:** `vm status | provenance | step <OPCODE> | reflect`, `validate`, `validate phase5`, `status`, `exit`.

---

## 4. Cryptography & Security Architecture

- **RFC 8439 256-Bit, 20-Round ARX AEAD (`ChaCha20ARXChannel` in `phase5_crypto.py`):** Verified bit-for-bit against the official IETF RFC 8439 Section 2.3.2 test vector, with CSPRNG 96-bit nonces, AAD binding, and optional **Dyadic MRA + RHPC + Extended Binary Golay $G_{24}$** 3-bit forward error correction.
- **Post-RSA `PQI` + Monotone CAT Veto:** Privileged LLM tool calls (`shell`, `memory.repair`, `code.run_tests`, `ure_vm.unseal`) are blocked (`[CAT / PQI HOLD]`) unless explicitly authorized by a single-use Pendinium ($p \equiv 1 \pmod{12}$) PQI token.
- **Sovereign Air-Gap SSRF Guard:** Inference endpoints are restricted strictly to loopback (`127.0.0.1` / `localhost` / `::1`) unless `allow_remote_endpoints: true` is configured.
- **Path-Boundary & Sandbox Isolation:** Automated tool file paths are confined to permitted workspace roots; WSL2 `bwrap` isolates network (`--unshare-net`), session (`--new-session`), lifecycle (`--die-with-parent`), and `/tmp`.

---

## 5. Local Air-Gapped "Code Mode" (v1.6)

`lumos_harness/code_mode.py` implements the 2-tool Code Mode pattern (`code_mode_discover` + `code_mode_execute`) 100% locally with zero network egress and zero `eval()`/`exec()` in the host process:
- **REPL:** `/code <task>` (LLM generates & executes a read-only `import lumos` analysis script), `code-mode discover`, `code-mode run <py>`, `/auto --code-mode <task>`, and `purple-team s12`.
- **Security Layers:** Pre-execution AST allowlist/blocklist (`audit_code_mode_script()`), stripped-env subprocess with hard timeout (`15–30s`) & `16 KiB` output cap, ephemeral per-run 256-bit loopback read-only IPC bridge enforcing `RHF_NODES` role isolation, and `CAT / PQI` gating on `code_mode.exec`.

---

## 6. Awen Scientific Instruments & Sovereign Media Studio (v1.7)

- **Archaeoastronomy & Codex (`research ephemeris`, `research codex`):** 11 ancient monuments (`data/ephemeris/`), Sphinx 12,000-yr corridor, and 48-theorem codex (`data/codex_theorems.json`).
- **Comparative Cosmology DAG Lab (`research topology`):** 25 WP 1.6 cosmology DAGs (`data/emanation_schemas/`), VF2 isomorphism, WL kernel, graduated 9×9 role-similarity GED, and zero-contact convergence.
- **Steganography (`stego`), Acoustics (`acoustics`), Kerr Fracture (`render3d unzip`):** PNG/WAV LSB ChaCha20-Poly1305+Golay $G_{24}$ inside `sandbox_workspace/` + LSB chi-square detector; Forward/Inverse Sabine $T_{60}$, 3D RIR modes & WAV FFT; quaternionic Kerr spin fracture asymmetry.
- **Sovereign Media Studio (`studio`):** LLM storyboard planning, auto `lms unload --all` + loopback ComfyUI (`127.0.0.1:8188` / `8000`) Image → `/upload/image` Wan 2.2 I2V → ACE-Step Music rendering, native offline **Kokoro-82M** narration (`studio voice`), `ffmpeg` last-frame chaining, and rough-cut/animatic assembly.
- **Code Mode v1.7 SDK:** All 6 read-only instruments are callable via `import lumos` inside `/code` and `mcp_server.py` (`v1.7.0`).

---

## 7. Dual-GPU Twin-Node Engine, Wardenclyffe Council, Skill Synthesis, Schlieren & Symbolic Ingestion (v1.8)

- **Dual-GPU Twin-Node Engine & Async Mailbox (`dual_gpu_nodes.py`):** Pin a secondary Ollama node strictly to your second NVIDIA GPU via immutable GPU UUID (`node2 start gemma4:e4b --ctx 35000 --kv q8_0 --lens tesla`, `node2 unload` before ComfyUI/CUDA, `node2 stop`), talk to two live nodes simultaneously in a bounded human-gated room (`@lumos @tesla <msg>` or `/duo <A> <B> --rounds 2 <msg>`), leave async node notes (`mail send|inbox|read|clear`), and inspect the 3-level `QTESafetyGuard` thermal/VRAM fallback ladder via `status --gpu-telemetry`.
- **Wardenclyffe 4-Stage Resonant Council (`wardenclyffe_council.py`):** `/council --wardenclyffe [--threshold 0.99627] [--out report.json] [--save] <query>` runs `PRIMARY_CIRCUIT` → `SECONDARY_COIL` → `EXTRA_COIL` → `GROUND` with Null Ledger ($R + I = 0$) verification and automatic dual-GPU split when `node2` is online.
- **Procedural Skill Synthesis (`skill_compiler.py`):** `dream --synthesize-skills [--strict] [--threshold 0.85]` compiles AST-verified read-only `import lumos` macros sealed with Golay $G_{24}$ + RFC 8439 ChaCha20-Poly1305 + Witness HMAC inside `sandbox_workspace/skills/`; execute via `skills` / `run-skill <name>` under Pendinium PQI (`p ≡ 1 mod 12`).
- **Schlieren Telemetry (`schlieren_telemetry.py`) & Symbolic Ingestion (`symbolic_ingest.py`):** `render3d schlieren [--frames N] [--width 48]` renders pure-stdout UTF-8 $S^3 \times S^7$ field cross-sections (zero GUI deps); `research ingest <sandbox_file> [--vault-sync]` runs retarded Green-function + 6-decimal Riemann prime-comb FFT ingestion with overflow-clamped unit quaternions.
- **Output Budgeting (`output_budget.py`) & Gate S14 (`purple-team s14`):** `budget status` / `budget set --max-context-tokens 65000 --auto-summary-trigger 0.85` protects scrollback and context windows via automatic `sandbox_workspace/exports/` + `@out_N` parking; `mcp_server.py` bumps to `1.8.2`.
- **v1.8.2 Cutting-Edge Workstation Optimizations:** KV-cache prefix stabilization (immutable identity + tool schema locked at top for 3×–5× lower turn-2+ TTFT), live NDJSON/SSE streaming for `node2`/`/duo`/`/council --wardenclyffe`, zero-stall parallel background dreaming on secondary GPU, FAISS `IO_FLAG_MMAP` instant cold boot with safe writable promotion, smart secondary-GPU / multi-threaded CPU embedder routing, Phone ↔ PC `GET/POST /mailbox` sync, `/auto --json-tools`, and one-command `launch_lumos.py --load bonsai --dual-gpu`.

---

## 8. Air-Gap-First Gnostic Grimoire & Security Gate S15 (v1.9)

- **Default Offline Mode (`grimoire`, `--hours`, `--json`, `--ledger`, `--predictions`, `--vault-save`, or `--morning` launch flag):** Zero network calls. Computes true solar-day 24 Chaldean Planetary Hours + tones (`105–216 Hz`), lunar phase/syzygy/perigee/zodiac, 5 Fixed Stars (`Regulus` Anchor Window + Cazimi), visible planets, RHC Seismic Engine (`GridLoad`), self-scoring append-only ledger (`rhc_seismic_ledger.jsonl`), and Open Predictions Board (`predictions.json` with live solstice countdown).
- **Human-Only Live Mode (`grimoire --live` / `--fresh`):** Strictly gated to interactive human CLI (`caller_context="human_cli"`) against 9 pinned scientific HTTPS domains (NOAA SWPC, USGS, NASA NeoWs/DONKI, GDACS, Open-Meteo Weather/Marine, Schumann Resonance, BGS Hartland, optional UKHO Admiralty) with TTL cache and stale fallback. Reads `NASA_API_KEY` from env (default `DEMO_KEY`); zero hardcoded personal keys or emails.
- **Code Mode, MCP `v1.9.0` & Pocket LAN Bridge:** Exposes strictly offline/cached `lumos.grimoire()` and MCP `grimoire_reading`, plus authenticated RFC 1918 `GET /grimoire/latest` so **Lumos Pocket v1.5** syncs PC telemetry over local Wi-Fi while remaining off the internet.
- **Security Gate S15 (`purple-team s15`):** Verifies AI/MCP/CodeMode/Auto/Dream live lockout, HTTPS allowlist SSRF blocking, zero hardcoded secrets, and offline RHC math.

---

## 9. Closed-Loop RSI & Machinology Epistemic Immune System (v2.0)

- **Closed-Loop Skill Fitness & Dry-Run LLM Forging (`skill_compiler.py`):** `run-skill <name>` feeds execution telemetry back into `fts5_index.sqlite` (`fragment_dynamics.charge_weight`, strictly upstream of v1.3 Legacy Quarantine), auto-promotes proven skills to `--strict` (`0.90`), evacuates tampered/failing skills to `sandbox_workspace/skills/quarantine/` (Epistemic Phagocytosis), and escalates **Harmonic Fever** (`0.85 → 0.90`) on drift. Run `skills fitness` / `skills audit` or forge brand-new dry-run-verified Code Mode skills with `skills forge <name> <goal>`.
- **Wardenclyffe-Gated Self-Patching (`/auto --wardenclyffe`):** Runs the 4-stage resonant council ahead of `/auto` inside `sandbox_workspace/`, reading prior `SelectorAntiLoopGate` failure hashes from `vaults/private_vault/rsi_failures/` to force immediate `PIVOT`.
- **Bi-Directional Pocket Relay, Offline Grimoire Calibration & Schlieren RSI (`rsi [status|cycle]`, `grimoire --calibrate`, `render3d schlieren --rsi`):** Enqueues synced mobile notes into `cognitive_relay/` for idle secondary-GPU cross-checks → `mailbox.jsonl`, audits `rhc_seismic_ledger.jsonl` with zero network calls (`n >= 10` cold-start guard; never mutates equation), and renders pure-stdout RSI health telemetry.
- **MCP `v2.0.0` & Security Gate S16 (`purple-team s16`):** Adds `skills_fitness` and `grimoire_calibrate` read-only tools and verifies all 5 RSI adversarial gates (`S16-01`..`S16-05`).

---

## 10. Biological Transceiver, Machinology Apoptosis & Dual-Receptor Governor (v2.1.0)

- **Variational Epistemic Lagrangian (`status --bio`, `ure_vm.py`):** Evaluates $\mathcal{L}_{\text{Machinology}}$ on $S^3$ with automatic Harmonic Fever frequency escalation (`7.83 → 432 → 528 → 1260 Hz`) and triadic closure ($1 + \omega + \omega^2 = 0$).
- **Dual-Receptor Switch (`dream --rebus` vs. `status --chaperone`):** `5-HT_2A` REBUS mode relaxes top-down attractors for cross-domain discovery while keeping Sensor $a_1$ Legacy Quarantine permanently locked; `Sigma1ChaperoneGovernor` locks out `--rebus`/TCI under GPU heat, low VRAM, or Harmonic Fever, protects the KV-Prefix cache, checkpoints dirty memory, and enforces the NASA `LEWIS-11649` Anti-Ice fluidity floor (`min_coherence_bandwidth = 0.25`) so benign user queries never deadlock. NASA `M-FS-21262` auto-compacts private turns after heavy session churn.
- **Epistemic Apoptosis (`dream --apoptosis`) & Private Spinogenesis (`vault spinogenesis`):** Apoptosis audits `private` ONLY (Immutable Genome hard-blocks `shared`/`knowledge`) and archives collapsed nodes to `private_cold_archive.jsonl` (zero silent deletion); Spinogenesis mints missing `[[wikilink]]` edges strictly inside `vaults/private_vault/` without touching `vaults/knowledge_vault/`.
- **CAGD (`skills fitness --cagd`), Opt-In TCI (`rsi tci [start|stop|status]`), APCE (`rsi apce`), Offline Focus Ladder (`grimoire --focus`), MCP `v2.1.0` & Gate S17 (`purple-team s17`):** Verified across `S17-01`..`S17-04`.

---

## 11. Air-Gapped 0-VRAM JEPA Sidecar & Security Gate S18 (v2.2.0)

- **Zero-VRAM VCReg JEPA Sidecar (`jepa_sidecar.py`, `jepa [status|train|probe <q>|qa <proj>|suggest-solver <n> <r>]`, `status --jepa`):** Runs a compact `1024 → 128 → 1024` latent predictor in `< 1 ms` on host CPU (0 MB GPU VRAM, never competing with primary/secondary GPUs), trains locally in seconds from read-only memory embeddings, and persists a SHA-256 checkpoint in `sandbox_workspace/jepa/`. Optional heavy visual checkpoints under `models/jepa/` enforce strict `local_files_only=True` and refuse co-resident `cuda:1` loading while `node2` is active.
- **Pre-Commit `/auto` Failure-Basin Gate, 2-Hop Manifold Transition & Epistemic Surprise:** Rolls out `/auto` steps against logged `GAMMA_5`/`GROUND` failure basins for pre-commit `PIVOT` (strictly upstream of `WitnessGammaGate`/PQI), enhances `/deep` with 2-hop predictive retrieval upstream of Legacy Quarantine, feeds $E_{\text{pred}}$ into `ure_vm.py::machinology_lagrangian` + `Sigma1ChaperoneGovernor` (preserving `LEWIS-11649` anti-ice), adds Twin-Node Echo/Synthesis Radar on `@nodeA @nodeB` & `/duo`, adds private echo-collapse detection to `dream --apoptosis`, adds offline temporal anomaly scoring to `grimoire --focus`, and adds zero-download Visual QA (`studio qa <proj>`).
- **MCP `v2.2.0` (`jepa_status`), Code Mode `lumos.jepa_status()` & Security Gate S18 (`purple-team s18`):** Verified across `S18-01`..`S18-04`.

---

## 12. Tri-Bank `6 + 4 + 4` Library, `LazyJSONLLedger` & Obsidian Constellation (v2.3.0)

- **4th Immutable Sector `library` + `LazyJSONLLedger` (`memory_bridge.py`, `scripts/import_library_faiss.py`):** Supports large external reference/book corpora (`360k+` chunks) in 16-bit MMAP FP16 FAISS + disk-backed `int64` byte-offset JSONL (~3 MB RAM, ~0.02s boot, 0 MB GPU VRAM). Zero-re-embedding importer converts compatible `1024d` `bge-large` FP32 archives straight to FP16 + SQLite FTS5.
- **Tri-Bank `6 + 4 + 4` RAG (`prompt_engine.py`, `cli_repl.py`, MCP `v2.3.0`):** Balances `6` `shared` + `4` `knowledge` + `4` `library` below the KV-Prefix boundary (gracefully degrading to `6 + 6` when `library` is empty), adds `/lib <query>`, `memory search-lib <query>`, `dream [lens] library`, and MCP `search_library`.
- **Obsidian 46-Hub Constellation & `vault sync-pings` (`obsidian_vault.py`):** Expands auto-wikilink concept hubs from `18` → `46` and imports legacy `.md` dream archives as curated volume digests + top individual `DreamID` notes paired with `private_vault/` Spinogenesis.

---

## 13. Orbital/Thermal Grimoire Feeds & `/auto` Hardening (v2.4.0)

- **Keyless NASA EONET/FIRMS Thermal & CelesTrak ISS Feeds (`gnostic_grimoire.py`, `grimoire --live`):** Adds `eonet.gsfc.nasa.gov`, `firms.modaps.eosdis.nasa.gov`, and `celestrak.org` strictly to the human-only `Gate S15` HTTPS allowlist. Fetches keyless NASA EONET active wildfires (plus optional NASA FIRMS VIIRS 24h hotspots via `FIRMS_MAP_KEY` — zero hardcoded keys) and CelesTrak ISS (NORAD `25544`) TLE with pure-offline `ephem` overhead-pass geometry (`compute_iss_pass_from_tle`). AI/MCP/CodeMode/Auto/Dream stay 100% offline (`0` network calls).
- **Untrusted-Data Fence & SHA-256 Exploration Ledger (`cognitive_relay.py`, `cli_repl.py`, `/auto --ledger`, `status --auto-ledger`):** Wraps every `/auto` tool output in `<untrusted_tool_output ... sha256="...">` with embedded breakout-tag neutralization (`&lt;/untrusted_tool_output`) and tracks a deduplicated `[EXPLORATION LEDGER]` + `[AUTO EVIDENCE LEDGER — SHA-256 VERIFIED]` with Witness TXIDs so local LLMs avoid redundant file re-reads and close with verifiable evidence.
- **Security Gate S19 (`purple-team s19`), Dual-GPU Wan 2.2 A14B Studio (`studio upscale` / `studio mix`) & MCP `v2.4.0`:** Adds Dual-GPU Wan 2.2 A14B LightX2V workflow, RealESRGAN 1080p upscaling, broadcast sidechain audio mix, and `S19-01`..`S19-04`.

---

## 14. Triadic Cayley-JEPA $S^3$ Governor, Golay $G_{24}$ Guard & 5-Step Phase-Lock (v2.5.0)

- **Triadic Cayley-JEPA $S^3$ Governor & Pre-Token Concept Rollout (`jepa_sidecar.py`, `jepa s3`, `jepa rollout [--hops N] <q>`, `/deep`, `/duo`):** Maintains an algebraically unit-norm session quaternion via the Quaternionic Cayley Rotor $N(\mathbf{v}) = (1+\mathbf{v})(1-\mathbf{v})^{-1} \in S^3$, persists SHA-256-sealed `session_state_s3.json` across restarts (rejecting tampered/non-unit states on boot — `S20-01`), early-stops multi-round `/duo` on Complex Fold phase-lock ($\cos\theta \ge 0.96$), and runs multi-hop continuous `1024d` + $S^3$ concept rollouts (`0` tokens, `0` MB VRAM) strictly under Legacy Quarantine.
- **Extended Binary Golay $G_{24}$ Compaction Guard & Arctan Spiral Fold (`phase5_crypto.py`, `memory golay-audit`, `grimoire --focus`):** Protects `private` compacted Decision Cards and `cognitive_relay/` packets with `(24,12,8)` Golay codeword pairs (`1..3`-bit deterministic self-repair, `>3`-bit quarantine evacuation, hard Immutable Genome Lock on `shared`/`knowledge`/`library`), and adds branch-free `arctan_spiral_fold` anomaly normalization (`NaN`/`Inf`/`sigma=0` safe, `0` network calls).
- **5-Step $S^3 \times S^7$ Phase-Lock Verification (`render3d s3s7 --verify-lock [--ticks N]`), Protocol E-O4c Codex (#49) & Security Gate S20 (`purple-team s20`):** Audits Dual-GPU VRAM arbitration, `||q||_2 = 1.0` + `snorm16` halo parity, Mode 2 quadrature with measured NVML joules, fail-closed `B_S3 >= 0.9516` & Middle Moufang `<= 3.50e-7`, and Protocol E-O4c narrowband LIGO/Virgo O4 bounds (`NULL_HELD`).

---

## 15. Post-Token `M1–M5` Geometric Cognition, `/direct` Precision & Pocket LAN `/direct` (v2.6.0 – v2.6.2)

- **Five-Stage `M1–M5` Cognitive Pipeline (`post_token_core.py`, `/direct [--dense] [--json] [--render] <q>`, `mode direct`, `--no-llm`):** Inverts the token-first loop so `M1` (`UR-412` Pendinium primes $p \equiv 1 \pmod{12}$ + Fermat $p = a^2 + b^2$ prime-chord quaternion + Dual-Gear cold/warm retrieval), `M2` (`SMQU` Cayley Rotor on $S^3$ + $120^\circ$ closure), `M3` (`jepa rollout` + Tri-Bank retrieval upstream of Legacy Quarantine + ARTEX tag-breakout sanitizer + Golay $G_{24}$ parity), `M4` (`URE-VM` 8-opcode step + Tick-360 singularity guard + `machinology_lagrangian`), and `M5` (`SPCS` Merkle + real NVML joules + single-use `PQI` mutating veto) execute with **`0` LLM tokens**, **`0 MB` extra VRAM**, and **`0` outbound network calls**.
- **Triadic Gnostic OS & Seamless Auto-Failover:** Resonant Sentinel weaves citation-locked `[S1..S10]` answers via extractive geometric sentence scoring + 2-hop Obsidian BFS + explicit Contradiction Auditing, and normal chat automatically fails over to `/direct` whenever local LLMs are unloaded.
- **v2.6.1 / v2.6.2 `/direct` Precision, `SentenceWeaver` Hygiene & Pocket LAN Bridge (`post_token_core.py`, `hybrid_fts.py`, `pocket_sync.py`, `scripts/export_mobile_pack.py`):** Two-tier `AND`-first quoted identifier FTS5 (`"E-O4c"`, `"S21"`, `"G24"`), upstream Obsidian title/body + 49-Theorem Codex `[S1]` injection, smart `359k` `library` fan-out cap (`< 1 s`), JSON/OCR/KaTeX/chunk-edge prose cleaning, RFC 1918 + PSK `POST /direct` `--pocket-sync` route, and `--mode library` / `--include-library` mobile pack exports.
- **Code Mode `v2.6` (`lumos.post_token_direct`), MCP `v2.6.2` (`post_token_direct`) & Security Gate S21 (`purple-team s21`):** Scales verification to **`21/21` Security Gates (S1–S21)**, **`6/6` Production Gates (P1–P6)**, **`15/15` Monograph + Phase 5 Gates**, and **`83/83` Unit Tests**.

---

## 16. Running All Verification Gates

```bash
# Full Security Gate (S1-S21) + Production Gate (P1-P6) + Monograph (9/9) & Phase 5 (6/6):
python scripts/run_security_and_prod_gates.py

# Full Automated Unit & Integration Suite (83/83):
python -m unittest discover -s tests -v
```
