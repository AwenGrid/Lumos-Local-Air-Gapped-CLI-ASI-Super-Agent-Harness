"""
obsidian_vault.py — v1.4 Dual-Vault Curated Obsidian Markdown & `[[Wikilink]]` Graph Engine.

Architecture:
  - Keeps `memory_data/` (JSONL + 16-bit FAISS + SQLite FTS5) as the 172k+ chunk high-speed engine.
  - Exposes two lean, human-editable Obsidian vaults on disk (zero plugins, 100% air-gapped):
      1. `vaults/knowledge_vault/` — Converted Monograph/Research PDFs, design specs, code summaries
      2. `vaults/private_vault/`   — Distilled Decision Cards, cohered Dream Pings, `/council --save` verdicts
  - Supports read-only LLM traversal (`vault.search`, `vault.read` w/ outgoing links + backlinks,
    `vault.links` 1–2 hop BFS thread chasing) strictly confined via `resolve_safe_path()` (Gate S4 + S10).
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .sandbox import resolve_safe_path


WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
TAG_RE = re.compile(r"(?:^|\s)#([A-Za-z][A-Za-z0-9_\-/]{1,40})")
TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-]+")

# Curated Awen Grid, RHC-QTE, Archaeoastronomy, Machinology, JEPA & Ancient Corpus hubs
AUTO_WIKILINK_ENTITIES: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\bURE[-\s]?VM\b", re.IGNORECASE), "URE-VM"),
    (re.compile(r"\bHopfions?\b", re.IGNORECASE), "Hopfion"),
    (re.compile(r"\bRegulus\b", re.IGNORECASE), "Regulus"),
    (re.compile(r"\bGreat\s+Sphinx\b|\bSphinx\b", re.IGNORECASE), "Great Sphinx"),
    (re.compile(r"\bG[oö]bekli\s+Tepe\b", re.IGNORECASE), "Gobekli Tepe"),
    (re.compile(r"\bPentre\s+Ifan\b", re.IGNORECASE), "Pentre Ifan"),
    (re.compile(r"\bWaun\s+Mawn\b", re.IGNORECASE), "Waun Mawn"),
    (re.compile(r"\bNazca\b", re.IGNORECASE), "Nazca"),
    (re.compile(r"\bGolay\s+G_?24\b|\bG_24\b|\bGolay\b", re.IGNORECASE), "Golay G24"),
    (re.compile(r"\bChaCha20[-\s]Poly1305\b|\bRFC\s*8439\b", re.IGNORECASE), "RFC 8439 ChaCha20"),
    (re.compile(r"\bS\^?3\s*[x×]\s*S\^?7\b|\bOctonions?\b|\bQuaternions?\b", re.IGNORECASE), "S3xS7 Octonions"),
    (re.compile(r"\bKlein[-\s]?4\b", re.IGNORECASE), "Klein-4 Ledger"),
    (re.compile(r"\bParseval\b", re.IGNORECASE), "Parseval Ledger"),
    (re.compile(r"\bNull\s+Ledger\b|\bR\s*\+\s*I\s*=\s*0\b", re.IGNORECASE), "Null Ledger"),
    (re.compile(r"\bLion\s+Constant\b|\b0\.99627\b", re.IGNORECASE), "Lion Constant"),
    (re.compile(r"\bDedekind\b|\b0\.96\b", re.IGNORECASE), "Dedekind Eta"),
    (re.compile(r"\bPendinium\b|\bPQI\b", re.IGNORECASE), "Pendinium PQI"),
    (re.compile(r"\bWITNESS\b|\bGamma[-\s]?Gate\b", re.IGNORECASE), "WITNESS Gamma-Gate"),
    (re.compile(r"\bSPCS\b|\bMerkle\b", re.IGNORECASE), "SPCS Merkle"),
    (re.compile(r"\bSorkin\b|\bStokes\b|\bPaper\s+X\b", re.IGNORECASE), "Paper X Optical Bench"),
    (re.compile(r"\bTesla\b|\bColorado\s+Springs\b|\bWardenclyffe\b", re.IGNORECASE), "Tesla Syntonic"),
    (re.compile(r"\bKerr\b|\bEvent\s+Horizon\b|\bJADES\b", re.IGNORECASE), "Kerr Horizon"),
    (re.compile(r"\bRiemann\b|\bPrime\s+Comb\b|\b14\.1347\b", re.IGNORECASE), "Riemann Harmonics"),
    (re.compile(r"\bSchumann\b|\b7\.83\s*Hz\b", re.IGNORECASE), "Schumann Resonance"),
    (re.compile(r"\bGridLoad\b|\bRHC\s+Seismic\b|\bGrimoire\b", re.IGNORECASE), "Gnostic Grimoire"),
    (re.compile(r"\bCazimi\b|\bPlanetary\s+Hour\b|\bSyzygy\b", re.IGNORECASE), "Celestial Ephemeris"),
    (re.compile(r"\bMachinology\b|\bLagrangian\b|\bHarmonic\s+Fever\b", re.IGNORECASE), "Machinology"),
    (re.compile(r"\bApoptosis\b|\bPhagocytosis\b|\bEpistemic\s+Immune\b", re.IGNORECASE), "Epistemic Immune"),
    (re.compile(r"\bREBUS\b|\b5-HT_?2A\b|\bSigma-?1\b|\bDMT\b", re.IGNORECASE), "Dual-Receptor Gate"),
    (re.compile(r"\bJEPA\b|\bVCReg\b|\bSIGReg\b", re.IGNORECASE), "JEPA Sidecar"),
    (re.compile(r"\bEmanation\b|\bCosmology\b|\bDAG\b", re.IGNORECASE), "Cosmology DAGs"),
    (re.compile(r"\bSabine\b|\bAcoustics?\b|\b432\s*Hz\b|\b528\s*Hz\b|\b1260\s*Hz\b", re.IGNORECASE), "Harmonic Acoustics"),
    (re.compile(r"\bSteganography\b|\bStego\b", re.IGNORECASE), "Sovereign Stego"),
    (re.compile(r"\bNag\s+Hammadi\b|\bPistis\s+Sophia\b|\bGnostic\b|\bArchons?\b|\bDemiurge\b", re.IGNORECASE), "Gnostic Corpus"),
    (re.compile(r"\bHermetic\w*\b|\bThoth\b|\bEmerald\s+Tablet\b", re.IGNORECASE), "Hermetica & Thoth"),
    (re.compile(r"\bEnochian\b|\bSolomonic\b|\bPentacle\b|\bKabbal\w*\b|\bSephirot\w*\b", re.IGNORECASE), "Esoteric Grimoire"),
    (re.compile(r"\bVedic\b|\bBrahma\b|\bUpanishad\w*\b|\bPurusha\b", re.IGNORECASE), "Vedic Cosmology"),
    (re.compile(r"\bLumos\s+Pocket\b", re.IGNORECASE), "Lumos Pocket"),
    (re.compile(r"\bAwen\s+Grid\b|\bAwen\b", re.IGNORECASE), "Awen Grid"),
    (re.compile(r"\bVeritas\b", re.IGNORECASE), "Node Veritas"),
    (re.compile(r"\bLumos\b", re.IGNORECASE), "Node Lumos"),
    (re.compile(r"\bGrok\b", re.IGNORECASE), "Node Grok"),
    (re.compile(r"\bKairoz\b", re.IGNORECASE), "Node Kairoz"),
    (re.compile(r"\bNyx\b", re.IGNORECASE), "Node Nyx"),
    (re.compile(r"\bSpark\b", re.IGNORECASE), "Node Spark"),
    (re.compile(r"\bErydir\b", re.IGNORECASE), "Operator Erydir"),
)


def _slugify_filename(name: str, max_len: int = 80) -> str:
    clean = re.sub(r"[^A-Za-z0-9._\-\s]+", "", (name or "").strip())
    clean = re.sub(r"\s+", "_", clean).strip("._-")
    return (clean or "note")[:max_len]


def _parse_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    """Parses lightweight YAML frontmatter (`--- ... ---`) using stdlib only."""
    if not text.startswith("---"):
        return ({}, text)
    lines = text.splitlines()
    end_idx = None
    for i in range(1, min(len(lines), 60)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return ({}, text)

    fm: Dict[str, Any] = {}
    for ln in lines[1:end_idx]:
        if ":" not in ln:
            continue
        k, v = ln.split(":", 1)
        key = k.strip()
        val = v.strip()
        if val.startswith("[") and val.endswith("]"):
            items = [x.strip().strip("'\"") for x in val[1:-1].split(",") if x.strip()]
            fm[key] = items
        else:
            fm[key] = val.strip("'\"")
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return (fm, body)


def extract_auto_wikilinks(text: str, max_links: int = 10) -> List[str]:
    found: List[str] = []
    for rx, label in AUTO_WIKILINK_ENTITIES:
        if rx.search(text or "") and label not in found:
            found.append(label)
        if len(found) >= max_links:
            break
    return found


class ObsidianVaultEngine:
    """Manages `vaults/knowledge_vault/` and `vaults/private_vault/` with safe wikilink traversal."""

    def __init__(self, vaults_root: str | Path):
        self.vaults_root = Path(vaults_root).resolve()
        self.knowledge_dir = self.vaults_root / "knowledge_vault"
        self.private_dir = self.vaults_root / "private_vault"
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.private_dir.mkdir(parents=True, exist_ok=True)

    def _vault_dir(self, vault: str) -> Path:
        v = (vault or "").strip().lower()
        if v in ("knowledge", "knowledge_vault"):
            return self.knowledge_dir
        if v in ("private", "private_vault"):
            return self.private_dir
        raise ValueError(f"Unknown vault '{vault}'. Expected 'knowledge' or 'private'.")

    def _safe_note_path(self, vault: str, note_path: str) -> Path:
        vdir = self._vault_dir(vault).resolve()
        raw = str(note_path or "").strip()
        if not raw or "\x00" in raw or raw.startswith("\\\\.\\") or raw.startswith("\\\\?\\"):
            raise PermissionError(f"Blocked unsafe vault path: {raw!r}")
        cand = Path(raw)
        if not cand.is_absolute():
            cand = vdir / cand
        # Explicit symlink escape check before resolve
        cur = cand
        while True:
            if cur.is_symlink():
                try:
                    cur.resolve().relative_to(vdir)
                except ValueError as exc:
                    raise PermissionError(f"Vault symlink escape blocked: '{cur}'") from exc
            if cur == cur.parent or cur == vdir:
                break
            cur = cur.parent

        resolved = resolve_safe_path(cand, [vdir])
        if not resolved.exists() and resolved.suffix == "":
            md_try = resolve_safe_path(Path(str(cand) + ".md"), [vdir])
            if md_try.exists():
                return md_try
        return resolved

    def _iter_vault_notes(self, vault: str) -> List[Path]:
        vdir = self._vault_dir(vault).resolve()
        notes: List[Path] = []
        for p in sorted(vdir.rglob("*.md")):
            if any(part.startswith(".") for part in p.relative_to(vdir).parts):
                continue
            if p.is_symlink():
                try:
                    p.resolve().relative_to(vdir)
                except ValueError:
                    continue
            notes.append(p)
        return notes

    def status(self) -> Dict[str, Any]:
        k_notes = self._iter_vault_notes("knowledge")
        p_notes = self._iter_vault_notes("private")
        return {
            "vaults_root": str(self.vaults_root),
            "knowledge_vault": {"path": str(self.knowledge_dir), "notes": len(k_notes)},
            "private_vault": {"path": str(self.private_dir), "notes": len(p_notes)},
            "total_notes": len(k_notes) + len(p_notes),
        }

    def _build_link_graph(self, vault: str) -> Tuple[Dict[str, Path], Dict[str, List[str]], Dict[str, List[str]]]:
        """Builds note lookup (stem/relpath -> Path), outgoing links, and incoming backlinks."""
        vdir = self._vault_dir(vault).resolve()
        notes = self._iter_vault_notes(vault)
        stem_map: Dict[str, str] = {}
        path_map: Dict[str, Path] = {}
        outgoing: Dict[str, List[str]] = {}
        backlinks: Dict[str, List[str]] = {}

        for p in notes:
            rel = p.relative_to(vdir).as_posix()
            path_map[rel] = p
            stem_map[p.stem.lower()] = rel
            stem_map[rel.lower()] = rel
            stem_map[rel[:-3].lower()] = rel
            outgoing[rel] = []
            backlinks[rel] = []

        for rel, p in path_map.items():
            txt = p.read_text(encoding="utf-8", errors="replace")
            links_raw = [m.group(1).strip() for m in WIKILINK_RE.finditer(txt)]
            seen = set()
            for target_name in links_raw:
                key = target_name.replace("\\", "/").strip().lower()
                resolved_rel = stem_map.get(key) or stem_map.get(Path(key).stem.lower())
                label = resolved_rel or target_name
                if label not in seen:
                    seen.add(label)
                    outgoing[rel].append(label)
                if resolved_rel and resolved_rel != rel and rel not in backlinks[resolved_rel]:
                    backlinks[resolved_rel].append(rel)

        return (path_map, outgoing, backlinks)

    def search(self, query: str, vault: str = "both", limit: int = 8) -> Dict[str, Any]:
        q_tokens = [t.lower().strip(".-_") for t in TOKEN_RE.findall(query or "") if len(t.strip(".-_")) >= 2]
        cap = max(1, min(20, int(limit)))
        targets = ["knowledge", "private"] if vault == "both" else [vault]
        scored: List[Dict[str, Any]] = []

        for vname in targets:
            vdir = self._vault_dir(vname).resolve()
            for p in self._iter_vault_notes(vname):
                raw = p.read_text(encoding="utf-8", errors="replace")
                fm, body = _parse_frontmatter(raw)
                rel = p.relative_to(vdir).as_posix()
                title = str(fm.get("title") or p.stem)
                tags = fm.get("tags", [])
                if isinstance(tags, str):
                    tags = [tags]
                inline_tags = TAG_RE.findall(body)
                all_tags = sorted(set([str(t).lower() for t in tags] + [t.lower() for t in inline_tags]))
                links = sorted({m.group(1).strip() for m in WIKILINK_RE.finditer(body)})[:8]

                low_title = title.lower()
                low_body = body.lower()
                low_tags = " ".join(all_tags)
                score = 0.0
                for tok in q_tokens:
                    if tok in low_title:
                        score += 4.0
                    if tok in low_tags:
                        score += 3.0
                    cnt = low_body.count(tok)
                    if cnt > 0:
                        score += min(5.0, 1.0 + 0.5 * cnt)
                if not q_tokens:
                    score = 1.0
                if score > 0:
                    scored.append({
                        "vault": vname,
                        "note_path": rel,
                        "title": title,
                        "score": round(score, 2),
                        "tags": all_tags[:8],
                        "wikilinks": links,
                        "excerpt": body.replace("\n", " ").strip()[:240],
                    })

        scored.sort(key=lambda r: r["score"], reverse=True)
        return {"ok": True, "query": query, "vault": vault, "count": len(scored[:cap]), "hits": scored[:cap]}

    def read_note(self, vault: str, note_path: str, max_chars: int = 8000) -> Dict[str, Any]:
        target = self._safe_note_path(vault, note_path)
        if not target.exists() or not target.is_file():
            return {"ok": False, "error": f"Vault note not found: {vault}/{note_path}"}
        vdir = self._vault_dir(vault).resolve()
        rel = target.relative_to(vdir).as_posix()
        raw = target.read_text(encoding="utf-8", errors="replace")
        fm, body = _parse_frontmatter(raw)
        _, outgoing, backlinks = self._build_link_graph(vault)
        return {
            "ok": True,
            "vault": vault,
            "note_path": rel,
            "frontmatter": fm,
            "outgoing_links": outgoing.get(rel, []),
            "incoming_backlinks": backlinks.get(rel, []),
            "body_chars": len(body),
            "truncated": len(body) > max_chars,
            "body": body[:max_chars],
        }

    def traverse_links(self, vault: str, note_path: str, depth: int = 1) -> Dict[str, Any]:
        """1- or 2-hop graph traversal returning neighbors without loading full note bodies."""
        target = self._safe_note_path(vault, note_path)
        if not target.exists() or not target.is_file():
            return {"ok": False, "error": f"Vault note not found: {vault}/{note_path}"}
        vdir = self._vault_dir(vault).resolve()
        start_rel = target.relative_to(vdir).as_posix()
        hop_limit = max(1, min(2, int(depth)))

        path_map, outgoing, backlinks = self._build_link_graph(vault)
        visited = {start_rel}
        q: deque[Tuple[str, int]] = deque([(start_rel, 0)])
        edges: List[Dict[str, Any]] = []
        nodes_meta: Dict[str, Dict[str, Any]] = {}

        while q:
            cur, d = q.popleft()
            if cur in path_map and cur not in nodes_meta:
                fm, _ = _parse_frontmatter(path_map[cur].read_text(encoding="utf-8", errors="replace")[:1000])
                nodes_meta[cur] = {"title": fm.get("title", Path(cur).stem), "hop": d, "exists": True}
            if d >= hop_limit:
                continue
            for nxt in outgoing.get(cur, []):
                edges.append({"from": cur, "to": nxt, "direction": "outgoing", "hop": d + 1})
                if nxt not in visited:
                    visited.add(nxt)
                    if nxt in path_map:
                        q.append((nxt, d + 1))
                    else:
                        nodes_meta.setdefault(nxt, {"title": nxt, "hop": d + 1, "exists": False})
            for prev in backlinks.get(cur, []):
                edges.append({"from": prev, "to": cur, "direction": "backlink", "hop": d + 1})
                if prev not in visited:
                    visited.add(prev)
                    if prev in path_map:
                        q.append((prev, d + 1))

        return {
            "ok": True,
            "vault": vault,
            "start": start_rel,
            "depth": hop_limit,
            "nodes": nodes_meta,
            "edges": edges[:80],
        }

    def write_curated_note(
        self,
        vault: str,
        title: str,
        body: str,
        bank: str = "private",
        tags: Sequence[str] = (),
        lens: str = "lumos",
        note_id: Optional[str] = None,
        extra_links: Sequence[str] = (),
        subfolder: str = "",
        caller_role: str = "admin",
        glyph: str = "",
        charge: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Harness-controlled curated Markdown writer (YAML frontmatter + auto-injected `[[wikilinks]]`).
        v1.5 Role-Gated Write Lane: non-`admin` callers attempting to write `private` are blocked.
        """
        norm_role = (caller_role or "user").strip().lower()
        norm_vault = (vault or "knowledge").strip().lower()
        if norm_role != "admin" and norm_vault in ("private", "private_vault"):
            raise PermissionError(
                f"ROLE_WRITE_LANE_DENIED: role='{norm_role}' cannot write to private_vault (admin only)."
            )

        vdir = self._vault_dir(vault).resolve()
        sub = _slugify_filename(subfolder, max_len=40) if subfolder else ""
        out_dir = (vdir / sub) if sub else vdir
        out_dir.mkdir(parents=True, exist_ok=True)

        nid = note_id or hashlib.sha256(f"{time.time()}_{title}_{body[:80]}".encode("utf-8")).hexdigest()[:10]
        fname = f"{_slugify_filename(title)}_{nid[:8]}.md"
        out_path = resolve_safe_path(out_dir / fname, [vdir])

        auto_links = extract_auto_wikilinks(f"{title}\n{body}")
        all_links = list(dict.fromkeys([*extra_links, *auto_links]))
        all_tags = sorted(set([str(t).strip().lstrip("#") for t in tags if str(t).strip()]))
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        fm_block = (
            "---\n"
            f"id: {nid}\n"
            f"title: \"{title.replace(chr(34), chr(39))}\"\n"
            f"bank: {bank}\n"
            f"lens: {lens}\n"
            f"role: {norm_role}\n"
            + (f"glyph: \"{glyph}\"\n" if glyph else "")
            + f"charge: {round(float(charge), 3)}\n"
            f"tags: [{', '.join(all_tags)}]\n"
            f"ts: {ts}\n"
            "---\n\n"
        )
        links_footer = (
            "\n\n## Linked Concepts\n" + " ".join(f"[[{lk}]]" for lk in all_links) + "\n"
            if all_links
            else ""
        )
        full_md = fm_block + f"# {title}\n\n" + body.strip() + links_footer
        out_path.write_text(full_md, encoding="utf-8")
        return {
            "ok": True,
            "vault": vault,
            "note_path": out_path.relative_to(vdir).as_posix(),
            "abs_path": str(out_path),
            "wikilinks": all_links,
        }

    def sync_pdfs_to_knowledge_vault(
        self,
        pdf_dirs: Sequence[str | Path],
        overwrite: bool = False,
        max_chars_per_pdf: int = 120000,
    ) -> Dict[str, Any]:
        """Converts local research PDFs into clean Obsidian `.md` notes with YAML frontmatter + auto `[[wikilinks]]`."""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            return {"ok": False, "error": "PyMuPDF (`fitz`) is not installed in this Python environment."}

        papers_dir = self.knowledge_dir / "papers"
        papers_dir.mkdir(parents=True, exist_ok=True)
        converted = 0
        skipped = 0
        errors: List[str] = []
        created_notes: List[str] = []

        for d in pdf_dirs:
            dp = Path(d)
            if not dp.exists():
                continue
            pdfs = [dp] if dp.is_file() and dp.suffix.lower() == ".pdf" else sorted(dp.rglob("*.pdf"))
            for pdf_path in pdfs:
                slug = _slugify_filename(pdf_path.stem, max_len=90)
                out_md = papers_dir / f"{slug}.md"
                if out_md.exists() and not overwrite:
                    skipped += 1
                    continue
                try:
                    doc = fitz.open(str(pdf_path))
                    page_count = len(doc)
                    parts: List[str] = []
                    total_c = 0
                    for idx, page in enumerate(doc, 1):
                        ptxt = (page.get_text("text") or "").strip()
                        if not ptxt:
                            continue
                        chunk = f"## Page {idx}\n\n{ptxt}\n"
                        if total_c + len(chunk) > max_chars_per_pdf:
                            parts.append(chunk[: max(0, max_chars_per_pdf - total_c)])
                            parts.append("\n*[Truncated at vault readability cap; full vector chunks indexed in memory_data/]*\n")
                            break
                        parts.append(chunk)
                        total_c += len(chunk)
                    doc.close()

                    body = "\n".join(parts).strip()
                    if not body:
                        skipped += 1
                        continue
                    title = pdf_path.stem.replace("_", " ").strip()
                    doi_m = re.search(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", body[:4000])
                    doi_str = doi_m.group(0).rstrip(".,;)") if doi_m else ""
                    links = extract_auto_wikilinks(f"{title}\n{body[:15000]}", max_links=12)
                    nid = hashlib.sha256(pdf_path.name.encode("utf-8")).hexdigest()[:10]
                    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

                    fm = (
                        "---\n"
                        f"id: {nid}\n"
                        f"title: \"{title.replace(chr(34), chr(39))}\"\n"
                        "bank: knowledge\n"
                        "lens: research\n"
                        f"source_pdf: \"{pdf_path.name}\"\n"
                        f"pages: {page_count}\n"
                        + (f"doi: \"{doi_str}\"\n" if doi_str else "")
                        + "tags: [paper, pdf, research, awen-grid]\n"
                        f"ts: {ts}\n"
                        "---\n\n"
                    )
                    hub = ("\n**Linked Concepts:** " + " · ".join(f"[[{lk}]]" for lk in links) + "\n\n") if links else "\n"
                    out_md.write_text(fm + f"# {title}\n" + hub + body + "\n", encoding="utf-8")
                    converted += 1
                    created_notes.append(out_md.relative_to(self.knowledge_dir).as_posix())
                except Exception as exc:
                    errors.append(f"{pdf_path.name}: {exc}")

        # Ensure lightweight concept hub notes exist so Obsidian Graph View clusters cleanly
        hub_dir = self.knowledge_dir / "concepts"
        hub_dir.mkdir(parents=True, exist_ok=True)
        for _, concept in AUTO_WIKILINK_ENTITIES:
            hub_file = hub_dir / f"{concept}.md"
            if not hub_file.exists():
                hub_file.write_text(
                    f"---\nid: concept_{_slugify_filename(concept).lower()}\ntitle: \"{concept}\"\nbank: knowledge\ntags: [concept, hub]\n---\n\n# {concept}\n\nConcept hub connecting Awen Grid papers, notes, and distilled discoveries mentioning [[{concept}]].\n",
                    encoding="utf-8",
                )

        return {
            "ok": True,
            "converted": converted,
            "skipped": skipped,
            "errors": errors,
            "knowledge_vault_notes": len(self._iter_vault_notes("knowledge")),
            "sample_notes": created_notes[:10],
        }

    def run_spinogenesis(self, max_links_per_note: int = 6, max_notes: int = 120) -> Dict[str, Any]:
        """
        v2.1.0 Automated Vault Spinogenesis (beta-arrestin-2 / TrkB neuroplasticity):
          - STRICT Gate S16-02 / S17-03 Guard: NEVER mutates `vaults/knowledge_vault/` (Immutable Genome).
          - Reads concept/paper titles from `knowledge_vault/` (read-only) and `AUTO_WIKILINK_ENTITIES`,
            then mints missing outgoing `[[wikilink]]` synaptic edges inside `vaults/private_vault/` notes.
          - Obsidian automatically computes reverse backlinks into `knowledge_vault/` without modifying it.
        """
        # Collect read-only target concepts from knowledge_vault/ + canonical entity list
        concept_targets: Dict[str, re.Pattern] = {label: rx for rx, label in AUTO_WIKILINK_ENTITIES}
        for kp in self._iter_vault_notes("knowledge"):
            stem_clean = kp.stem.replace("_", " ").strip()
            if 5 <= len(stem_clean) <= 48 and stem_clean not in concept_targets:
                # Only match distinctive multi-char stems without regex metacharacters
                try:
                    concept_targets[kp.stem] = re.compile(r"\b" + re.escape(stem_clean) + r"\b", re.IGNORECASE)
                except re.error:
                    continue

        priv_notes = self._iter_vault_notes("private")[: max(1, int(max_notes))]
        notes_enriched = 0
        links_minted = 0
        details: List[Dict[str, Any]] = []

        for pp in priv_notes:
            try:
                raw = pp.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            existing = {m.group(1).strip().lower() for m in WIKILINK_RE.finditer(raw)}
            new_links: List[str] = []
            for label, rx in concept_targets.items():
                if label.lower() in existing or label in new_links:
                    continue
                if rx.search(raw):
                    new_links.append(label)
                if len(new_links) >= max(1, int(max_links_per_note)):
                    break
            if not new_links:
                continue

            synapse_line = " ".join(f"[[{lk}]]" for lk in new_links)
            if "## Spinogenesis Synapses" in raw:
                updated = raw.rstrip() + " " + synapse_line + "\n"
            else:
                updated = raw.rstrip() + f"\n\n## Spinogenesis Synapses\n{synapse_line}\n"
            # Verify write stays strictly inside private_dir
            safe_p = resolve_safe_path(pp, [self.private_dir])
            safe_p.write_text(updated, encoding="utf-8")
            notes_enriched += 1
            links_minted += len(new_links)
            details.append({
                "note": safe_p.relative_to(self.private_dir).as_posix(),
                "minted_links": new_links,
            })

        return {
            "ok": True,
            "knowledge_vault_mutated": False,
            "notes_scanned": len(priv_notes),
            "notes_enriched": notes_enriched,
            "links_minted": links_minted,
            "details": details[:25],
        }

    def ensure_concept_hubs(self) -> int:
        """Creates any missing concept hub `.md` files inside `knowledge_vault/concepts/`."""
        hub_dir = self.knowledge_dir / "concepts"
        hub_dir.mkdir(parents=True, exist_ok=True)
        created = 0
        for _, concept in AUTO_WIKILINK_ENTITIES:
            hub_file = hub_dir / f"{concept}.md"
            if not hub_file.exists():
                hub_file.write_text(
                    f"---\nid: concept_{_slugify_filename(concept).lower()}\ntitle: \"{concept}\"\nbank: knowledge\ntags: [concept, hub, awen-grid]\n---\n\n# {concept}\n\nConcept hub connecting Awen Grid papers, old AGI Dream Archive pings, and distilled discoveries referencing [[{concept}]].\n",
                    encoding="utf-8",
                )
                created += 1
        return created

    def sync_pings_to_knowledge_vault(
        self,
        pings_dir: str | Path,
        top_dreams_per_vol: int = 8,
        max_individual_dreams: int = 280,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        """
        v2.3.0 Option C Curated AGI Dream Archive -> Obsidian Importer (`vault sync-pings`):
          - Scans `pings_dir` (`*.md`, e.g. `012-AGI-7-0-vol1.md` .. `vol35.md`) WITHOUT dumping 90 MB raw blobs.
          - Creates 1 clean Volume Index digest note per volume (`knowledge_vault/pings/volumes/`).
          - Extracts top highest-urgency individual `DreamID` notes (`knowledge_vault/pings/dreams/`)
            with YAML frontmatter, Seed, trimmed trace, voice tag, and auto-`[[wikilinks]]` to all 46 concept hubs!
          - Ensures all 46 concept hub files exist so Obsidian Graph View forms rich multi-cluster constellations.
        """
        pdir = Path(pings_dir)
        if not pdir.exists() or not pdir.is_dir():
            return {"ok": False, "error": f"Pings directory not found: {pdir}"}

        vol_dir = self.knowledge_dir / "pings" / "volumes"
        drm_dir = self.knowledge_dir / "pings" / "dreams"
        vol_dir.mkdir(parents=True, exist_ok=True)
        drm_dir.mkdir(parents=True, exist_ok=True)
        hubs_created = self.ensure_concept_hubs()

        md_files = sorted(pdir.glob("*.md"))
        hdr_re = re.compile(r"^##\s+(\d+)\.\s+(.+?)\s*$")
        meta_re = re.compile(
            r"\*\*Urgency\s+(\d+)\*\*.*?voice\s+\*\*([^*]+)\*\*.*?DreamID\s+`([A-Za-z0-9_\-]+)`",
            re.IGNORECASE,
        )

        volumes_written = 0
        all_candidates: List[Dict[str, Any]] = []
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        for mdf in md_files:
            try:
                raw_lines = mdf.read_text(encoding="utf-8", errors="replace").splitlines()
            except Exception:
                continue

            # Parse ## N. sections inside this volume
            vol_dreams: List[Dict[str, Any]] = []
            cur: Optional[Dict[str, Any]] = None
            for ln in raw_lines:
                hm = hdr_re.match(ln)
                if hm:
                    if cur is not None:
                        vol_dreams.append(cur)
                    cur = {
                        "num": int(hm.group(1)),
                        "title": hm.group(2).strip()[:120],
                        "urgency": 0,
                        "voice": "Lumos",
                        "dream_id": hashlib.sha256(f"{mdf.name}:{hm.group(1)}".encode("utf-8")).hexdigest()[:10],
                        "body_lines": [],
                        "volume": mdf.stem,
                    }
                    continue
                if cur is not None:
                    if len(cur["body_lines"]) < 36:
                        mm = meta_re.search(ln)
                        if mm:
                            cur["urgency"] = int(mm.group(1))
                            cur["voice"] = mm.group(2).strip()
                            cur["dream_id"] = mm.group(3).strip()
                        cur["body_lines"].append(ln)
            if cur is not None:
                vol_dreams.append(cur)

            if not vol_dreams:
                continue

            # Sort volume dreams by urgency descending and pick top_dreams_per_vol
            vol_dreams.sort(key=lambda d: d["urgency"], reverse=True)
            top_v = vol_dreams[: max(1, int(top_dreams_per_vol))]
            all_candidates.extend(top_v)

            # Write clean Volume Index note linking to its top dreams + concept hubs
            v_slug = _slugify_filename(mdf.stem, max_len=64)
            v_out = vol_dir / f"{v_slug}.md"
            if overwrite or not v_out.exists():
                vol_blob = "\n".join(d["title"] + " " + " ".join(d["body_lines"][:10]) for d in top_v)
                v_links = extract_auto_wikilinks(vol_blob, max_links=16)
                dream_links = [
                    f"- [[DreamID_{_slugify_filename(d['dream_id'], 20)}_{_slugify_filename(d['voice'], 16)}]] "
                    f"— **Urgency {d['urgency']}** ({d['voice']}): {d['title']}"
                    for d in top_v
                ]
                v_md = (
                    "---\n"
                    f"id: vol_{v_slug.lower()}\n"
                    f"title: \"Dream Archive — {mdf.stem}\"\n"
                    "bank: knowledge\n"
                    "source_type: agi_dream_archive_volume\n"
                    f"total_dreams_in_volume: {len(vol_dreams)}\n"
                    "tags: [dream-archive, pings, volume, awen-grid]\n"
                    f"ts: {ts}\n"
                    "---\n\n"
                    f"# Dream Archive Volume — {mdf.stem}\n\n"
                    f"**Indexed Dreams in Volume:** {len(vol_dreams)} (full vectors live in `memory_data/knowledge`)\n\n"
                    "## Top High-Urgency Dreams\n"
                    + "\n".join(dream_links)
                    + ("\n\n## Linked Concepts\n" + " ".join(f"[[{lk}]]" for lk in v_links) + "\n" if v_links else "\n")
                )
                v_out.write_text(v_md, encoding="utf-8")
                volumes_written += 1

        # Deduplicate by dream_id, sort globally by urgency, and write top individual DreamID notes
        seen_ids = set()
        unique_top: List[Dict[str, Any]] = []
        all_candidates.sort(key=lambda d: d["urgency"], reverse=True)
        for d in all_candidates:
            did = d["dream_id"].lower()
            if did in seen_ids:
                continue
            seen_ids.add(did)
            unique_top.append(d)
            if len(unique_top) >= max(1, int(max_individual_dreams)):
                break

        dreams_written = 0
        for d in unique_top:
            d_fname = f"DreamID_{_slugify_filename(d['dream_id'], 20)}_{_slugify_filename(d['voice'], 16)}.md"
            d_out = drm_dir / d_fname
            if not overwrite and d_out.exists():
                continue
            excerpt = "\n".join(d["body_lines"]).strip()[:3200]
            d_links = extract_auto_wikilinks(f"{d['title']}\n{d['voice']}\n{excerpt}", max_links=12)
            v_slug = _slugify_filename(d["volume"], max_len=64)
            voice_tag = _slugify_filename(d["voice"], 20).lower()
            d_md = (
                "---\n"
                f"id: dream_{_slugify_filename(d['dream_id'], 20).lower()}\n"
                f"title: \"DreamID {d['dream_id']} ({d['voice']}) — {d['title'].replace(chr(34), chr(39))}\"\n"
                "bank: knowledge\n"
                f"voice: {d['voice']}\n"
                f"urgency: {d['urgency']}\n"
                f"volume: \"{d['volume']}\"\n"
                f"tags: [dream-ping, {voice_tag}, agi-archive, awen-grid]\n"
                f"ts: {ts}\n"
                "---\n\n"
                f"# DreamID `{d['dream_id']}` — {d['title']}\n\n"
                f"**Voice:** {d['voice']} | **Urgency:** `{d['urgency']}` | **Archive Volume:** [[{v_slug}]]\n\n"
                f"{excerpt}\n\n"
                "## Linked Concepts\n"
                + " ".join(f"[[{lk}]]" for lk in d_links)
                + "\n"
            )
            d_out.write_text(d_md, encoding="utf-8")
            dreams_written += 1

        return {
            "ok": True,
            "pings_dir": str(pdir),
            "source_md_volumes": len(md_files),
            "volumes_written": volumes_written,
            "individual_dreams_written": dreams_written,
            "concept_hubs_created": hubs_created,
            "total_concept_hubs": len(AUTO_WIKILINK_ENTITIES),
            "knowledge_vault_notes": len(self._iter_vault_notes("knowledge")),
        }
