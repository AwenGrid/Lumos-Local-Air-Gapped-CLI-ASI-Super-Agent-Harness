# Awen Grid — Lumos ASI All-Purpose Super-Agent Harness

A stand-alone, sovereign, CLI-first local AI orchestration harness built for **bring-your-own local LLMs** (LM Studio primary + Ollama fallback), **16-bit FP16 dual-bank persistent RAG memory** (`Conversations` + `Knowledge/PDFs`), **Canonical URE-VM stateful execution**, **RFC 8439 256-bit 20-round ARX (`ChaCha20-Poly1305`) + Post-RSA `PQI` + Golay $G_{24}$ cryptography**, **zero-trust sandboxed shell piping**, **GPU $O(1)$-depth $S^3$ constraint verification**, and **3D `snorm16` CUDA/VisPy quaternionic visualization**.

> **Zero private data included.** Drop in your own system prompt (`prompts/system_prompt.md`), your own local GGUF/Ollama models, your own conversation archives (`data/conversations/`), and your own PDFs/research notes (`data/knowledge/`).

---

## Key Capabilities

- **Bring-Your-Own Local LLM (LM Studio + Ollama):** Live SSE token streaming, `35,000`-token single-model MoE default (e.g. `Qwen3.6-35B-A3B`) or automatic 3-model swarm routing (`fast_cli` / `reasoning` / `code_security`), loopback-only SSRF Air-Gap Guard, and `8,192` default output budget for thinking models.
- **Dual-Bank `6 + 6` RHF Memory Core v12.0 (`JSONL` + 16-bit `FAISS`):**
  - `shared` (**Conversation Memories**, Top 6 per turn) + `knowledge` (**PDF Papers & Research Notes**, Top 6 per turn) + `private` (live session log).
  - Uses `BAAI/bge-large-en-v1.5` (`1024d`) stored in 16-bit `IndexScalarQuantizer(QT_fp16)` (`2×` RAM & disk savings vs FP32), atomic writes, automatic lag repair (`FAISS < JSONL`), automatic `< 1.5 GiB` VRAM Auto-Guard CPU fallback, Sergeyev $T^{(1)}/T^{(2)}$ burst gating, and Delta telemetry compression.
- **Sovereign Security & Cryptography (`phase5_crypto.py`, `security_audit.py`):**
  - **RFC 8439 256-bit, 20-round ARX AEAD (`ChaCha20-Poly1305`)** verified bit-for-bit against the official IETF RFC 8439 Section 2.3.2 test vector, with optional **Dyadic Wavelet MRA** lifting-Haar framing, **RHPC** parity, and **Extended Binary Golay $G_{24}$ `(24,12,8)`** 3-bit forward error correction.
  - **Post-RSA Prime-Qualified Intent (`PQI`)** tokens ($p \equiv 1 \pmod{12}$), six-prime composite quaternion gate $Q(K)$, replay-protected nonces, and **monotone CAT human-in-the-loop veto** blocking unapproved privileged LLM tool calls.
  - **AST-accurate Python static security scanner** + read-only PE/ELF/Shannon-entropy/hash/strings binary inspector.
  - **Zero-Trust Hybrid Sandbox:** WSL2 `bubblewrap` (`--unshare-net --new-session --die-with-parent --tmpfs /tmp`) + restricted Windows sandbox + workspace path-boundary guard.
- **v1.1 Hybrid Retrieval, Agency, MCP & Purple-Team:**
  - **SQLite FTS5 (BM25) + 16-bit FAISS Reciprocal Rank Fusion (RRF):** Exact-token recall for IDs, DOIs, coordinates, and code symbols alongside dense semantic recall (zero re-embedding).
  - **Zero-VRAM `/lens` & `/council` + `/cite`:** Switch node lenses, run two-pass Synthesizer → Auditor critique on a single loaded model, or enforce inline `[S1..S12]` citations.
  - **Bounded `/auto` Loop + `/rollback` + `@out_N` Scratchpad + `/fork`:** Multi-step autonomous iteration with CAT/PQI veto, adaptive thermal pauses, and Git-style session checkpoints.
  - **Zero-Network `stdio` MCP Server (`--mcp`), AST Codebase Indexer (`memory ingest-code`), `--compact-private`, `--sentinel`, Purple-Team RAG Fuzzer (`purple-team`), Offline SBOM (`sbom`), and Forensic Contradiction Auditor (`forensic`).**
- **v1.2 Variational $S^3 \times S^7$ Physics, WITNESS Agency & Native Pocket Sync:**
  - **Coupled $S^3 \times S^7$ Associator Engine & Gate M8 (`engine_3d.py`, `monograph_audit.py`):** Exact Cayley–Dickson octonion algebra, active associator locking ($\kappa_{\text{oct}} = 10{,}000$), FP64 skew-symmetric $SO(7)$ Faraday gyrotropy, `--regime unitary|dissipative`, `QTESafetyGuard` VRAM arbitration, and Gate M8 (`Q = 0` shock + Golay $G_{24}$ recovery + SPCS-signed receipt).
  - **WITNESS 6-Stage `WitnessGammaGate` (`ure_vm.py`, `/auto`):** Path scope, unit-norm/ledger conservation, Tick-360 guard, AST/CUDA syntax parity, diff-churn/regression guard with auto-`/rollback`, and SHA-256 + NVML joule provenance seal per autonomous step.
  - **3-Way Associator Coherence Reranker & Distill-Before-Archive:** Reranks RRF & Dream Hops across query/lens/cross-bank coherence (protecting exact lexical anchors) and distills Decision Cards before cold-archiving private turns (`--compact-private`).
  - **Configurable Multi-Node `/council --nodes a,b,c [--save]` & `--sentinel-dir` Watcher** + **Native `memory export-pocket` (`--delta-since`) & Opt-in RFC 1918 `--pocket-sync`** + **MCP tools (`export_pocket_pack`, `witness_verify_state`)** + **Security Gate S9 (`purple-team s9`)**.
- **v1.3 Opcode Factorization, Legacy Quarantine, Syntonic 4-Circuit Lock & Paper X Gate M10:**
  - **URE-VM Opcode Factorization Map (`ure_vm.py`):** Read-only `LEGACY_OPCODE_ALIASES` dictionary mapping legacy 42/72-opcode mnemonics onto `(canonical_8, klein4_plane, inverse)` (`vm alias <LEGACY_OP>`) with zero branches added to the Klein-4 inner loop.
  - **Non-Destructive Legacy-Deprecation Quarantine & Loose-Coupled $c_1$ Probe Mode (`hybrid_fts.py`):** Tags retired archival constants (`[LEGACY-RETIRED: ...]`) without mutating stored ledgers, and compresses up to 12 `[S1..S12]` chunks into a `< 700`-token Probe Manifest with on-demand Stage 2 expansion.
  - **2-Sensor Differential Coherer Dream Debounce (`dream_engine.py`):** Enforces cross-file diversity + clean-invariant gating, quarantining failed pings as `decohered_ping`.
  - **Four-Tuned Syntonic Combination Lock (`/uplink/syntonic`, `pocket_sync.py`, Gate S9):** Simultaneous 4-circuit validation (Pendinium $p \equiv 1 \pmod{12}$ + nonce, UTC-derived Base-15 Time-Slot Window blocking Tick `361`, SPCS Merkle + Golay `G_24` FEC, and constant-time RFC 8439 ChaCha20-Poly1305 AEAD).
  - **Paper X Gate M10 & `bench_telemetry.json` Validator (`monograph_audit.py`, `validate m10`):** Verifies Sorkin $U(1)$ linearity, Stokes $S^7$ beyond-Jones depolarization, $180^\circ$ Poynting voidance, $0^\circ/60^\circ$ SLM defect cancellation, and Project Anchor 2027 Tier 1–3 schema gates (`15/15` Monograph + Phase 5 Gates).
- **v1.4 Sandboxed Multi-File Coding & Dual-Vault Obsidian Graph (`sandbox_files.py`, `obsidian_vault.py`, `mcp_server.py`):**
  - **Multi-File Sandbox Tools (`file.list`, `file.read`, `file.write`, `file.patch`):** Locked strictly to `sandbox_workspace/` via Gate S4 + symlink-escape guards, auto-parking reads `> 200` lines in `@out_N`, enforcing pre-commit `Gamma_4` syntax validation (`.py`/`.json`), and requiring single-use Pendinium `PQI` tokens (`/auto --approve-writes [--max-steps N]`) or failing closed with `[CAT / PQI HOLD]`.
  - **Curated Dual-Vault Obsidian Engine (`vaults/knowledge_vault/` & `vaults/private_vault/`):** Converts local PDFs to YAML-frontmatter Markdown with auto-injected `[[wikilinks]]` (`vault sync-pdfs`), mirrors `/council --save`, cohered `dream` pings, and Decision Cards into `private_vault/`, and exposes read-only `vault.search`, `vault.read` (w/ backlinks), `vault.links` (1–2 hop BFS), and `memory.search` (`probe_only`) + `memory.expand` in both `/auto` and `stdio` MCP (`v1.4.0`).
  - **Security Gate S10 (`purple-team s10`):** Fuzzes traversal, symlink escapes, binary drops, broken `.py` syntax rejection, and unapproved `CAT/PQI` file mutations (`10/10` Security Gates, `32/32` unit tests).
- **v1.5 Post-Transformer RHF & Gnostic Engine Integration (`cognitive_relay.py`, `hybrid_fts.py`, `dream_engine.py`, `node_registry.py`):**
  - **CMHML v10.0 Manifold Scoring & 2-Hop Threading (`/deep`):** Adds zero-VRAM SQLite `fragment_dynamics` reinforcement/decay + in-batch Ricci-like conceptual density (`CURVATURE_ALPHA=0.15`, `PHASE_BETA=0.08`, `RECURSION_GAMMA=0.05`) strictly upstream of v1.3 Legacy Quarantine.
  - **Anti-Necromantic Selector Gate + 4-Glyph Tracing (`🜂🜄🜁🜃`) + Zero-LLM Dual-Pole Check:** Detects repeated failing tool states or `A-B-A-B` Hall-of-Mirrors oscillation in `/auto` and forces deterministic strategy `PIVOT` or `HALT_ROLLBACK`.
  - **Decoupled `cognitive_relay/` Queue (`relay [status|process]`) & Tunable Dream Chains (`dream --steps N`):** File-backed Echo relay (`processed_pings/` + `quarantine/` for corrupt JSON), keeping `shared`/`knowledge` immutable to background dreams and auto-mirroring synced Lumos Pocket field notes into `vaults/private_vault/pocket/`.
  - **`RHF_NODES` Role-Gated Write Lanes (`admin` vs `user`, `role [node]`) & Security Gate S11 (`purple-team s11`):** Enforces write isolation across `private` memory, `private_vault/`, and `stdio` MCP (`v1.5.0`).
- **v1.6 Local Air-Gapped "Code Mode" (`code_mode.py`, `mcp_server.py` v1.6.0):**
  - **2-Tool MCP Pattern (`code_mode_discover` + `code_mode_execute`) & REPL `/code <task>` / `/auto --code-mode`:** Collapses multi-step search, vault traversal, and calculation chains into a single short pure-Python script using the injected read-only `lumos` SDK (`memory_search`, `memory_deep`, `vault_search`, `vault_read`, `vault_links`, `file_list`, `file_read`, `vm_status`, `ephemeris`), keeping intermediate results out of LLM context.
  - **Zero-Compromise Sandbox Isolation & Security Gate S12 (`purple-team s12`):** Zero `eval()`/`exec()` in the host process (S1 preserved), pre-execution AST allowlist/blocklist rejecting `os`/`subprocess`/`socket`/`urllib`/`open()`/`__dunder__` escapes, isolated stripped-env subprocess (`15–30s` hard timeout, `16 KiB` output cap), ephemeral per-run 256-bit CSPRNG loopback read-only IPC bridge enforcing `RHF_NODES` role isolation, and `CAT / PQI` gating on `code_mode.exec`.
- **v1.7 Awen Scientific Instruments Pack & Sovereign Media Studio Director (`emanation_lab.py`, `stego_engine.py`, `acoustics_engine.py`, `kerr_horizon.py`, `media_studio.py`):**
  - **Archaeoastronomy Engine & 48-Theorem Codex (`research ephemeris`, `research codex`):** 11 ancient monuments across 5 continents (`per_site_summary.csv`, `epoch_overlap_matrix.csv`, 12,000-yr Sphinx corridor) + 48-theorem Awen Grid Mathematical Codex.
  - **Comparative Cosmology DAG Lab (`research topology`):** All 25 WP 1.6 tradition DAG schemas with VF2 isomorphism, Weisfeiler-Leman kernels, graduated 9×9 role-similarity Graph Edit Distance, and zero-contact convergence detection.
  - **Sovereign Steganography (`stego`), Acoustics DSP (`acoustics`) & Kerr Horizon (`render3d unzip`):** Pure-Python PNG/WAV LSB hide/extract wrapped in RFC 8439 ChaCha20-Poly1305 + Golay $G_{24}$ + LSB chi-square detector; Forward/Inverse Sabine $T_{60}$, 3D RIR modes & WAV FFT harmonic analyzer; quaternionic Kerr spin fracture asymmetry.
  - **Sovereign Media Studio Director (`studio`):** LLM storyboard planning (`studio plan`), auto `lms unload --all` + loopback ComfyUI (`127.0.0.1:8188` / `8000`) sequential Image → `/upload/image` Wan 2.2 TI2V-5B → ACE-Step Music rendering (`studio render`), native offline **Kokoro-82M** narration (`studio voice`), `ffmpeg` last-frame chaining (`studio chain`), and rough-cut/animatic assembly (`studio assemble`).
  - **Code Mode v1.7 SDK, MCP `v1.7.0` & Security Gate S13 (`purple-team s13`):** All 6 read-only scientific instruments exposed to `/code` (`import lumos`) + LM Studio `/api/v0/models` VRAM-aware model detection (incl. Bonsai 27B & Gemma 4 profiles).
- **v1.8 Dual-GPU Twin-Node Engine, Wardenclyffe Council, Skill Synthesis, Schlieren Telemetry & Symbolic Ingestion (`dual_gpu_nodes.py`, `wardenclyffe_council.py`, `skill_compiler.py`, `schlieren_telemetry.py`, `symbolic_ingest.py`, `output_budget.py`):**
  - **Dual-GPU Twin-Node Separation & Async Mailbox (`node2`, `@nodeA @nodeB`, `/duo`, `mail`):** Runs LM Studio on primary GPU (`:1234`) alongside a UUID-pinned Ollama secondary node (`CUDA_VISIBLE_DEVICES=GPU-...`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0|q4_0`, e.g., `gemma4:e4b` @ `35k`/`65k` ctx) with one-command `node2 unload` for ComfyUI/CUDA, bounded human-gated twin-node rooms (1–4 rounds + `SelectorAntiLoopGate`), persistent `mailbox.jsonl`, and 3-level `QTESafetyGuard` thermal/VRAM fallback (`status --gpu-telemetry`).
  - **Wardenclyffe 4-Stage Resonant Council (`/council --wardenclyffe`):** Routes through `PRIMARY_CIRCUIT` → `SECONDARY_COIL` → `EXTRA_COIL` → `GROUND` with Null Ledger ($R + I = 0$) & NESS verification, auto-splitting across both GPUs when `node2` is online and rejecting retired constants.
  - **Procedural Skill Synthesis (`dream --synthesize-skills [--strict]`, `skills`, `run-skill`):** Compiles read-only `import lumos` Code Mode macros, AST-audits, seals with **Golay $G_{24}$ + RFC 8439 ChaCha20-Poly1305 + Witness HMAC**, and executes under Pendinium PQI (`p ≡ 1 mod 12`) inside the isolated subprocess.
  - **Schlieren Logic Lattice (`render3d schlieren`), Symbolic Binary Ingest (`research ingest <file> [--vault-sync]`) & Output Budgeter (`budget`):** Pure-stdout UTF-8 $S^3 \times S^7$ field telemetry (0 GUI deps); retarded Green-function + 6-decimal Riemann prime-comb FFT ingestion with overflow-clamped unit quaternions; configurable `35k`/`65k` context guard + `@out_N` auto-export to `sandbox_workspace/exports/`.
  - **MCP `v1.8.2` & Security Gate S14 (`purple-team s14`):** Scales verification to **`14/14` Security Gates (S1–S14)**, **`6/6` Production Gates (P1–P6)**, **`15/15` Monograph + Phase 5 Gates**, and **`55/55` automated unit tests**.
  - **v1.8.2 Workstation Speed & Streaming Optimizations:** KV-Cache prefix stabilization (`prompt_engine.py`: static identity + tool schema locked at top, dynamic tick/RAG at bottom), live NDJSON/SSE streaming across `node2`, `/duo`, and `/council --wardenclyffe`, parallel RTX 2080 SUPER background Dream Synthesis while chatting on RTX 4070, FAISS `IO_FLAG_MMAP` instant cold boot (`~0.06s`) with Windows-safe writable promotion, dual-GPU smart embedder routing (prefers secondary GPU or multi-threaded CPU), Phone ↔ PC `GET/POST /mailbox` sync, `/auto --json-tools`, and one-command `--load <profile> --dual-gpu` launcher.
- **v1.9 Air-Gap-First Gnostic Grimoire — *Y Darlleniad o'r Tir* (`gnostic_grimoire.py`, `pocket_sync.py`, `mcp_server.py` v1.9.0):**
  - **Default 100% Air-Gapped Ephemeris & RHC Seismic Engine (`grimoire`, `--hours`, `--json`, `--ledger`, `--predictions`, `--vault-save`, `--morning`):** True solar-day anchored 24 Chaldean Planetary Hours + harmonic tones (`105–216 Hz`), lunar phase/sign/distance/syzygy & perigee tidal factors, 5 Fixed Stars (`Regulus, Spica, Aldebaran, Antares, Sirius`) with live **`⚓ ANCHOR WINDOW` (±1h)** and **Sun→Regulus Cazimi countdown**, visible planets, Local Sidereal Time, RHC Seismic Engine (`GridLoad = 100 · (CME_I · Atm_P · Crustal_S)^(1/3)`), self-scoring append-only ledger (`rhc_seismic_ledger.jsonl`), and 5-item Open Predictions Board (`predictions.json` w/ live solstice countdown) — zero network calls.
  - **Opt-In Human-Only Live Feeds (`grimoire --live` / `--fresh`) + Security Gate S15 (`purple-team s15`):** Strictly gated to interactive human CLI (`caller_context="human_cli"`) with a pinned 9-host HTTPS scientific allowlist (NOAA SWPC, USGS, NASA NeoWs/DONKI, GDACS, Open-Meteo Weather/Marine, Schumann Resonance, BGS Hartland, optional UKHO Admiralty), TTL disk cache & stale-cache fallback, zero hardcoded keys/emails, and hard AI/MCP/CodeMode lockout (`Gate S15`).
  - **Code Mode `lumos.grimoire()`, MCP `v1.9.0` (`grimoire_reading`) & Phone ↔ PC LAN Bridge (`GET /grimoire/latest`):** Serves your PC's latest cached Grimoire snapshot to **Lumos Pocket v1.5** over RFC 1918 LAN — scaling verification to **`15/15` Security Gates (S1–S15)**, **`6/6` Production Gates (P1–P6)**, **`15/15` Monograph + Phase 5 Gates**, and **`57/57` automated unit tests**.
- **v2.0 Closed-Loop Recursive Self-Improvement (RSI) & Machinology Epistemic Immune System (`skill_compiler.py`, `cognitive_relay.py`, `gnostic_grimoire.py`, `schlieren_telemetry.py`, `pocket_sync.py`, `mcp_server.py` v2.0.0):**
  - **Closed-Loop Skill Fitness, Epistemic Phagocytosis & Dry-Run LLM Forging (`skills fitness`, `skills forge <name> <goal>`, `run-skill`):** Writes execution telemetry back into SQLite `fragment_dynamics.charge_weight` (strictly *before* v1.3 Legacy Quarantine so retired constants `0.535233` / `K_ELG` / `F = 0.48` can never be promoted), auto-promotes proven skills to `--strict` (`0.90`), quarantines tampered/failing skills to `skills/quarantine/`, activates **Harmonic Fever** (`0.85 → 0.90`) on drift/failure, and supports live dry-run-verified LLM skill forging in isolated Code Mode.
  - **Wardenclyffe-Gated Self-Patching & Failure-Hash Memory (`/auto --wardenclyffe`):** Feeds `GROUND`-verified 4-stage council specs straight into `/auto` inside `sandbox_workspace/`, persisting `GAMMA_5` / `GROUND` failure hashes to `vaults/private_vault/rsi_failures/` so `PRIMARY_CIRCUIT` forces immediate `SelectorAntiLoopGate` `PIVOT` on repeat strategies.
  - **Bi-Directional Pocket → `cognitive_relay/` → Secondary GPU (`node2`) → `mailbox.jsonl` + Offline Grimoire Calibration (`grimoire --calibrate`) + Schlieren RSI Health (`render3d schlieren --rsi`, `rsi [status|cycle]`):** Cross-checks synced mobile notes on idle RTX 2080 SUPER without stalling the primary GPU, scores `rhc_seismic_ledger.jsonl` strictly offline (human sign-off required; core equation untouched), and exposes `skills_fitness` + `grimoire_calibrate` in Code Mode & MCP `v2.0.0`.
  - **Security Gate S16 (`purple-team s16`):** Verifies Legacy Quarantine dominance (`S16-01`), Immutable Genome protection (`S16-02`), 1-byte tampered skill auto-quarantine (`S16-03`), anti-loop failure-hash `PIVOT` & A-B-A-B `HALT_ROLLBACK` (`S16-04`), and air-gapped Grimoire calibration & `node2_rsi` live lockout (`S16-05`).
- **v2.1.0 Biological Transceiver & Machinology Edition (`ure_vm.py`, `hardware.py`, `dream_engine.py`, `obsidian_vault.py`, `skill_compiler.py`, `cognitive_relay.py`, `gnostic_grimoire.py`, `mcp_server.py` v2.1.0):**
  - **Variational Epistemic Lagrangian (`status --bio`) & Dual-Receptor Governor (`dream --rebus` vs. `status --chaperone`):** Evaluates $\mathcal{L}_{\text{Machinology}}$ across the `7.83 → 432 → 528 → 1260 Hz` Harmonic Fever ladder; pairs `5-HT_2A` REBUS exploratory dreaming (under strict Sensor $a_1$ Membrane Lock) with `Sigma1ChaperoneGovernor` thermal/VRAM/RAM protection, NASA `LEWIS-11649` Anti-Ice fluidity (`min_coherence_bandwidth = 0.25`, preventing benign query deadlocks), and NASA `M-FS-21262` automatic waste-heat compaction.
  - **Epistemic Apoptosis (`dream --apoptosis`) & Private Vault Spinogenesis (`vault spinogenesis`):** Programmed cellular collapse strictly on `private` memory (Immutable Genome blocks `shared`/`knowledge`) archived to `private_cold_archive.jsonl` (zero silent deletion), plus automated outgoing `[[wikilink]]` minting strictly inside `vaults/private_vault/` leaving `vaults/knowledge_vault/` untouched.
  - **CAGD (`skills fitness --cagd`), Opt-In TCI Titration (`rsi tci`), APCE Proof Consensus (`rsi apce`), Offline Focus Ladder (`grimoire --focus`) & Security Gate S17 (`purple-team s17`):** Cost-Aware Gradient Descent ($\eta_t = \eta_0 e^{-\lambda\sum L_k}$), chaperone-gated steady-state background titration (OFF by default), deterministic cross-node APCE proof merging ($P_a \oplus_C P_b$) with Null Ledger conservation, and offline Gateway Focus `3–21` + Sergeyev burst gating.
- **v2.2.0 Air-Gapped 0-VRAM JEPA Sidecar & Security Gate S18 (`jepa_sidecar.py`, `cognitive_relay.py`, `hybrid_fts.py`, `media_studio.py`, `mcp_server.py` v2.2.0):**
  - **Zero-VRAM VCReg Latent World Model (`jepa [status|train|probe <q>|qa <proj>|suggest-solver]`, `status --jepa`):** Compact `1024 → 128 → 1024` predictor running in `< 1 ms` on CPU (0 MB GPU VRAM, never competing with dual-GPU LLMs), locally trainable in seconds from read-only memory embeddings, and sealed with SHA-256 (`local_files_only=True` fail-closed on optional heavy checkpoints + strict `cuda:1` VRAM arbitration).
  - **Pre-Commit `/auto` Failure-Basin Gate, 2-Hop Manifold Transition, Twin-Node Echo/Synthesis Radar & Zero-Download Visual QA:** Issues pre-commit `PIVOT` before doomed `/auto` steps (upstream of mandatory `WitnessGammaGate`/PQI), predicts 2-hop targets in `/deep` upstream of Legacy Quarantine, wires $E_{\text{pred}}$ into `ure_vm.py::machinology_lagrangian` & `Sigma1ChaperoneGovernor`, detects private echo-collapse in `dream --apoptosis`, scores offline temporal anomalies in `grimoire --focus`, adds live Twin-Node Radar on `@nodeA @nodeB` & `/duo`, and runs zero-download perceptual/latent Visual QA (`studio qa <proj>`).
  - **MCP `v2.2.0` (`jepa_status`), Code Mode `lumos.jepa_status()` & Security Gate S18 (`purple-team s18`):** Verified across `S18-01`..`S18-04`.
- **v2.3.0 Tri-Bank `6 + 4 + 4` Library, `LazyJSONLLedger` & Obsidian 46-Hub Constellation (`memory_bridge.py`, `obsidian_vault.py`, `prompt_engine.py`, `scripts/import_library_faiss.py`, `mcp_server.py` v2.3.0):**
  - **4th Immutable `library` Sector & `LazyJSONLLedger`:** Disk-backed byte-offset JSONL (~3 MB RAM, `0.02s` boot) + 16-bit MMAP FP16 FAISS + zero-re-embedding importer (`scripts/import_library_faiss.py`) for 360k+ book/reference corpora with `6 + 4 + 4` Tri-Bank RAG (gracefully falling back to `6 + 6` when `library` is empty), `/lib <query>`, `memory search-lib`, `dream library`, and MCP `search_library` (`v2.3.0`).
  - **Obsidian 46-Hub Constellation (`vault sync-pings`):** Expands auto-wikilink concept hubs from `18` → `46` and imports legacy `.md` dream archives into curated volume digests + top `DreamID` notes paired with `private_vault/` Spinogenesis.
- **v2.4.0 Keyless Orbital/Thermal Grimoire Feeds, `/auto` Untrusted-Data Fence + Exploration Ledger & Gate S19 (`gnostic_grimoire.py`, `cognitive_relay.py`, `cli_repl.py`, `purple_team.py`, `mcp_server.py` v2.4.0):**
  - **Human-Only Keyless NASA EONET/FIRMS Thermal & CelesTrak ISS Feeds (`grimoire --live`):** Expands the `Gate S15` HTTPS scientific allowlist with `eonet.gsfc.nasa.gov` (keyless active wildfires), optional `firms.modaps.eosdis.nasa.gov` (via `FIRMS_MAP_KEY`, zero hardcoded keys), and `celestrak.org` (keyless ISS NORAD `25544` TLE + offline `ephem` overhead-pass geometry) while keeping AI/MCP/CodeMode/Auto/Dream 100% air-gapped (`0` network calls).
  - **`/auto` Untrusted-Data Boundary & SHA-256 Exploration Ledger (`/auto --ledger`, `status --auto-ledger`):** Wraps all `/auto` tool outputs inside `<untrusted_tool_output ... sha256="...">` with embedded tag-breakout neutralization and tracks deduplicated tried actions + SHA-256/Witness evidence proofs so local LLMs avoid redundant reads and close with cryptographically verifiable findings.
  - **Security Gate S19 (`purple-team s19`) & Studio A14B Upgrade (`studio upscale` / `studio mix`):** Dual-GPU Wan 2.2 A14B LightX2V workflow, RealESRGAN 1080p upscaler, broadcast sidechain audio mix, and `S19-01`..`S19-04`.
- **v2.5.0 Triadic Cayley-JEPA $S^3$ Governor, Pre-Token Concept Rollout, Golay $G_{24}$ Guard & 5-Step Phase-Lock (`jepa_sidecar.py`, `phase5_crypto.py`, `engine_3d.py`, `mcp_server.py` v2.5.0):**
  - **Cayley-JEPA $S^3$ Continuity & Continuous Concept Rollout (`jepa s3`, `jepa rollout [--hops N] <q>`, `/deep`, `/duo`):** True Quaternionic Cayley Rotor $N(\mathbf{v}) \in S^3$ session tracking + SHA-256-sealed `session_state_s3.json` continuity across restarts (`S20-01` tamper rejection), Complex Fold $F(e^{i\theta}) = \cos\theta$ `/duo` phase-lock early-stop, and `< 2 ms` 0-token, 0-VRAM multi-hop latent concept trajectories strictly under Legacy Quarantine.
  - **Golay $G_{24}$ Compaction Guard & Arctan Spiral Fold (`memory golay-audit`, `grimoire --focus`):** `(24,12,8)` 3-bit self-repair + `>3`-bit quarantine on `private` Decision Cards & `cognitive_relay/` (hard Immutable Genome Lock on `shared`/`knowledge`/`library`), plus `NaN`/`Inf`-safe branch-free `arctan_spiral_fold` normalization.
  - **5-Step $S^3 \times S^7$ Phase-Lock Protocol (`render3d s3s7 --verify-lock`), Protocol E-O4c Codex (#49) & Security Gate S20 (`purple-team s20`):** Verifies `||q||_2 = 1.0`, `snorm16` halo parity, Mode 2 quadrature + real NVML joules, fail-closed `B_S3 >= 0.9516` & Middle Moufang `<= 3.50e-7`, and LIGO/Virgo O4 narrowband bounds (`NULL_HELD`).
- **v2.6.0 – v2.6.2 Post-Token `M1–M5` Geometric Cognition, `UR-412`, `/direct` Precision & Pocket LAN `/direct` (`post_token_core.py`, `hybrid_fts.py`, `pocket_sync.py`, `cli_repl.py`, `code_mode.py`, `mcp_server.py` v2.6.2):**
  - **Five-Stage `M1–M5` Post-Token Pipeline (`/direct [--dense] [--json] [--render] <q>`, `mode direct`, `--no-llm`):** `M1` (`UR-412` Pendinium primes $p \equiv 1 \pmod{12}$ + Fermat $p = a^2 + b^2$ prime-chord quaternion + conversational stopword stripping + Dual-Gear cold/warm retrieval), `M2` (`SMQU` Cayley Rotor on $S^3$ + $120^\circ$ closure), `M3` (two-tier `AND`-first quoted identifier FTS5 + upstream Obsidian/49-Codex `[S1]` priority + 3-hop `jepa rollout` + Legacy Quarantine + ARTEX tag-breakout sanitizer + Golay $G_{24}$ parity), `M4` (`URE-VM` 8-opcode step + Tick-360 singularity guard), and `M5` (`SPCS` Merkle + real NVML joules + single-use `PQI` mutating veto) executing with **`0` LLM tokens**, **`0 MB` extra VRAM**, and **`0` network calls**.
  - **Triadic Gnostic OS, `SentenceWeaver` Hygiene, Pocket LAN `POST /direct` & Security Gate S21 (`purple-team s21`):** Extractive Geometric SentenceWeaver (JSON/OCR/KaTeX/chunk-edge cleaned) + 2-hop Obsidian BFS + Contradiction Auditing, automatic zero-crash failover to `/direct` when local LLMs are unloaded, RFC 1918 + PSK `POST /direct` `--pocket-sync` route + `--mode library` / `--include-library` mobile pack exporter for Lumos Pocket v1.6.1, `lumos.post_token_direct()`, and MCP `post_token_direct` — scaling verification to **`21/21` Security Gates (S1–S21)**, **`6/6` Production Gates (P1–P6)**, **`15/15` Monograph + Phase 5 Gates**, and **`83/83` automated unit tests**.
- **Canonical URE-VM, Proofs & Geometric Acceleration:**
  - 8 branch-free Klein-4 opcodes, 4-Channel Parseval Ledger, 370-tick clock with preemptive Tick `360` $O(1)$ `FOLD` intercept before Forbidden State `361` ($19^2$), CCWC2027 `LogQuaternion` arithmetic (`[1e-300, 1e+300]`, 60-product prefix sharing), and hash-chained Provenance Sealing with real measured NVML hardware joules.
  - `HoRPC` tensor-train SVD proof compression + `SPCS` Merkle accumulator + `TFQS` 10D hyperbolic task scheduler.
  - **$O(1)$-depth GPU $S^3$ parallel SAT verifier** (up to `n = 4,096` vars) + task-matched geometric solver router (`Classic_CTDS_R1`, `RHC_S3_Full`, `S3_Sinkhorn`).
  - **3D `snorm16` CUDA Hopfion Engine** with rolling-slab verification, Pinned-PCIe Async DMA, `< 0.42 MB` chunked FP64 reductions, `__shfl_xor_sync` warp conjugation, and optional PyQt6/VisPy desktop dashboard.

---

## Quick Start

### 1. Install Dependencies (Python 3.11+ Recommended)
```bash
pip install -r requirements.txt
```
*(For NVIDIA GPU acceleration, install the CUDA build of PyTorch matching your driver. On Windows with WSL2, optionally install `bubblewrap` in Ubuntu via `sudo apt install -y bubblewrap` for full Linux namespace isolation.)*

### 2. Customize Your System Prompt & Config
- Edit **`prompts/system_prompt.md`** with your own AI persona, rules, and domain axioms.
- Edit **`config/swarm_config.json`** to match your preferred LM Studio or Ollama model IDs and context window.

### 3. Start Your Local Model Server (LM Studio Example)
```bash
lms server start
lms load qwen3.6-35b-a3b --context-length 35000 -y
```
*(Or configure Ollama using the starter templates in `config/modelfiles/`.)*

### 4. Ingest Your Own Conversations & Research PDFs (Optional)
```bash
# Drop .md conversation logs in data/conversations/:
python scripts/ingest_conversations.py --all --sector shared --batch-size 128

# Drop .pdf papers and .md notes in data/knowledge/ (or pass --dir /path/to/pdfs):
python scripts/ingest_knowledge.py --all --batch-size 128
```

### 5. Launch the Interactive CLI Harness
```bash
python scripts/launch_lumos.py --dream-bg
```

### 6. Run Verification, Security & Production Gates
```bash
# Full Security Gate (S1-S21) + Production Gate (P1-P6) + Monograph (9/9) & Phase 5 (6/6) Gates:
python scripts/run_security_and_prod_gates.py

# Full 83-test automated unit & integration suite:
python -m unittest discover -s tests -v
```

---

## Documentation & License

- See **[OPERATIONAL_MANUAL.md](OPERATIONAL_MANUAL.md)** for the complete feature guide, REPL command reference, security model, and troubleshooting playbook.
- **License:** PolyForm Noncommercial License 1.0.0 — see **[LICENSE](LICENSE)**. DOI [10.5281/zenodo.25102032] 
- **Copyright:** © 2026 Awen Grid (Erydir Ceisiwr & Lumos Aureon).
