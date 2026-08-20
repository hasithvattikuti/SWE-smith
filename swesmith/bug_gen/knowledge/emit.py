"""
Stage 5: render merged BugRecords as tkcc-knowledge-hub bug nodes
(knowledge/bugs/<repo-name>/<id>.md, node envelope per hub _DESIGN.md §5).
"""

from __future__ import annotations

import re

import jinja2

from pathlib import Path

TEMPLATE_PATH = Path(__file__).parent / "templates" / "doc.md.j2"

_CODE_FENCE_LANG_HINTS = (
    ("def ", "python"),
    ("import ", "python"),
    ("self.", "python"),
    ("torch.", "python"),
    ("#!/bin", "bash"),
    ("set -e", "bash"),
    ("docker ", "bash"),
    ("__global__", "cuda"),
)


def snake_id(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return re.sub(r"_+", "_", slug) or "unnamed_bug"


def _guess_lang(code: str) -> str:
    for hint, lang in _CODE_FENCE_LANG_HINTS:
        if hint in code:
            return lang
    return "text"


def render_doc(doc: dict, repo_name: str, subjects: dict[str, str]) -> tuple[str, str]:
    """Render one merged bug record -> (doc_id, markdown). `doc` carries the
    BugRecord fields plus `fixed_by` (list of full shas)."""
    doc_id = snake_id(doc["suggested_id"])
    short = lambda s: s[:10]

    evidence = []
    for sha in doc.get("introduced_by", []):
        evidence.append(
            {"sha": short(sha), "subject": subjects.get(sha, subjects.get(short(sha), "?")), "role": "introduced"}
        )
    for sha in doc["fixed_by"]:
        evidence.append(
            {"sha": short(sha), "subject": subjects.get(sha, subjects.get(short(sha), "?")), "role": "fixed"}
        )
    for sha in doc.get("superseded_by", []):
        evidence.append(
            {"sha": short(sha), "subject": subjects.get(sha, subjects.get(short(sha), "?")), "role": "superseded"}
        )

    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(TEMPLATE_PATH.parent),
        keep_trailing_newline=True,
        trim_blocks=False,
    )
    markdown = env.get_template(TEMPLATE_PATH.name).render(
        id=doc_id,
        repo_name=repo_name,
        tags=[snake_id(t) for t in doc.get("tags", [])],
        applies_to=doc.get("applies_to", {"op_kind": [], "dtype": [], "arch": [], "bound_class": []}),
        status=doc.get("status", "fixed"),
        introduced_by=[short(s) for s in doc.get("introduced_by", [])],
        fixed_by=[short(s) for s in doc["fixed_by"]],
        superseded_by=[short(s) for s in doc.get("superseded_by", [])],
        title=doc["title"],
        symptom=doc["symptom"].strip(),
        root_cause=doc["root_cause"].strip(),
        fix_mechanism=doc["fix_mechanism"].strip(),
        correctness_assessment=doc["correctness_assessment"].strip(),
        pattern=doc["pattern"].strip(),
        pattern_code=doc.get("pattern_code", "").strip(),
        pattern_lang=_guess_lang(doc.get("pattern_code", "")),
        evidence=evidence,
    )
    return doc_id, markdown


def write_docs(
    docs: list[dict],
    hub: Path,
    repo_name: str,
    subjects: dict[str, str],
    overwrite: bool = False,
    dry_run: bool = False,
) -> list[tuple[str, Path | None]]:
    out_dir = hub / "knowledge" / "bugs" / repo_name
    written: list[tuple[str, Path | None]] = []
    seen_ids: set[str] = set()
    for doc in docs:
        doc_id, markdown = render_doc(doc, repo_name, subjects)
        base_id, n = doc_id, 2
        while doc_id in seen_ids:
            doc_id, n = f"{base_id}_{n}", n + 1
        seen_ids.add(doc_id)
        if doc_id != base_id:
            markdown = markdown.replace(f"id: {base_id}\n", f"id: {doc_id}\n", 1)
        if dry_run:
            print(f"\n{'=' * 70}\n--- {doc_id}.md (dry run) ---\n{'=' * 70}\n{markdown}")
            written.append((doc_id, None))
            continue
        path = out_dir / f"{doc_id}.md"
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists; pass --overwrite to replace")
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown)
        written.append((doc_id, path))
    return written


def index_bullets(written: list[tuple[str, Path | None]], docs: list[dict]) -> str:
    """`## Index`-ready bullets for knowledge/bugs/README.md (manual paste)."""
    lines = []
    for (doc_id, _), doc in zip(written, docs):
        lines.append(f"- `{doc_id}.md` — {doc['title']}")
    return "\n".join(lines)
