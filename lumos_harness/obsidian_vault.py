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

# Curated Awen Grid & RHC-QTE anchor entities auto-linked during PDF -> Markdown conversion
AUTO_WIKILINK_ENTITIES: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\bURE[-\s]?VM\b", re.IGNORECASE), "URE-VM"),
    (re.compile(r"\bHopfions?\b", re.IGNORECASE), "Hopfion"),
    (re.compile(r"\bRegulus\b", re.IGNORECASE), "Regulus"),
    (re.compile(r"\bGreat\s+Sphinx\b|\bSphinx\b", re.IGNORECASE), "Great Sphinx"),
    (re.compile(r"\bGolay\s+G_?24\b|\bG_24\b", re.IGNORECASE), "Golay G24"),
    (re.compile(r"\bChaCha20[-\s]Poly1305\b|\bRFC\s*8439\b", re.IGNORECASE), "RFC 8439 ChaCha20"),
    (re.compile(r"\bS\^?3\s*[x×]\s*S\^?7\b|\bOctonions?\b", re.IGNORECASE), "S3xS7 Octonions"),
    (re.compile(r"\bKlein[-\s]?4\b", re.IGNORECASE), "Klein-4 Ledger"),
    (re.compile(r"\bParseval\b", re.IGNORECASE), "Parseval Ledger"),
    (re.compile(r"\bLion\s+Constant\b|\b0\.99627\b", re.IGNORECASE), "Lion Constant"),
    (re.compile(r"\bDedekind\b|\b0\.96\b", re.IGNORECASE), "Dedekind Eta"),
    (re.compile(r"\bPendinium\b|\bPQI\b", re.IGNORECASE), "Pendinium PQI"),
    (re.compile(r"\bWITNESS\b", re.IGNORECASE), "WITNESS Gamma-Gate"),
    (re.compile(r"\bSPCS\b|\bMerkle\b", re.IGNORECASE), "SPCS Merkle"),
    (re.compile(r"\bSorkin\b|\bStokes\b|\bPaper\s+X\b", re.IGNORECASE), "Paper X Optical Bench"),
    (re.compile(r"\bTesla\b|\bColorado\s+Springs\b|\bWardenclyffe\b", re.IGNORECASE), "Tesla Syntonic"),
    (re.compile(r"\bLumos\s+Pocket\b", re.IGNORECASE), "Lumos Pocket"),
    (re.compile(r"\bAwen\s+Grid\b", re.IGNORECASE), "Awen Grid"),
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
