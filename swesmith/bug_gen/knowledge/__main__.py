r"""
Purpose: Mine bug-fix commits from a local git clone and emit knowledge-hub
bug documents (knowledge/bugs/<repo-name>/<id>.md).

python -m swesmith.bug_gen.knowledge \
    --repo togethercomputer/together-TensorRT-LLM \  # GitHub owner/name, URL, or a local clone path
    --rev-range 6f964cd67..origin/hasith/m3-agg-dflash \
    --repo-name together-tensorrt-llm \
    --hub /path/to/tkcc-knowledge-hub \
    --model together_ai/deepseek-ai/DeepSeek-V4-Pro-0813 \
    --stage all [--workers 4] [--redo] [--dry-run] [--overwrite]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from dotenv import load_dotenv
from tqdm import tqdm

from swesmith.bug_gen.knowledge import harvest
from swesmith.bug_gen.knowledge.harvest import CommitMeta, git
from swesmith.bug_gen.knowledge import emit

LOG_DIR_BUG_KNOWLEDGE = Path("logs/bug_knowledge")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

load_dotenv()
# litellm's together_ai provider reads TOGETHERAI_API_KEY; the together SDK
# convention is TOGETHER_API_KEY — accept either.
if os.environ.get("TOGETHER_API_KEY") and not os.environ.get("TOGETHERAI_API_KEY"):
    os.environ["TOGETHERAI_API_KEY"] = os.environ["TOGETHER_API_KEY"]


def run_dir(repo_name: str, rev_range: str, repo: Path) -> Path:
    base, _, tip = rev_range.partition("..")
    base_sha = git(repo, "rev-parse", base).strip()[:8]
    tip_sha = git(repo, "rev-parse", tip or "HEAD").strip()[:8]
    return LOG_DIR_BUG_KNOWLEDGE / f"{repo_name}__{base_sha}_{tip_sha}"


def stage_harvest(args, out_dir: Path) -> list[CommitMeta]:
    commits = harvest.list_commits(args.repo, args.rev_range)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "commits.jsonl", "w") as f:
        for c in commits:
            f.write(json.dumps(c.to_dict()) + "\n")
    n_fix = sum(c.is_fix_candidate for c in commits)
    logger.info(f"Harvested {len(commits)} commits ({n_fix} fix candidates) -> {out_dir / 'commits.jsonl'}")
    for c in commits:
        marker = "FIX " if c.is_fix_candidate else "    "
        logger.info(f"  {marker}{c.short} {c.subject}")
    return commits


def load_commits(out_dir: Path) -> list[CommitMeta]:
    path = out_dir / "commits.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} missing — run --stage harvest first")
    commits = []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        d.pop("short", None)
        commits.append(CommitMeta(**d))
    return commits


def stage_analyze(args, out_dir: Path, commits: list[CommitMeta]):
    from swesmith.bug_gen.knowledge import analyze  # lazy: needs litellm

    prompts = yaml.safe_load(Path(args.prompts).read_text())
    tip = args.rev_range.partition("..")[2] or "HEAD"
    range_shas = {c.sha for c in commits}
    fix_commits = [c for c in commits if c.is_fix_candidate]
    if args.shas:
        wanted = set(args.shas)
        fix_commits = [c for c in fix_commits if c.sha in wanted or c.sha[:10] in wanted or any(c.sha.startswith(w) for w in wanted)]
    analysis_dir = out_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    def do_one(meta: CommitMeta) -> tuple[str, str, float]:
        out_file = analysis_dir / f"{meta.sha}.json"
        if out_file.exists() and not args.redo:
            return meta.sha, "cached", 0.0
        ctx = harvest.get_commit_context(args.repo, meta, tip, range_shas)
        if args.dry_run:
            print(f"\n===== {meta.short} {meta.subject}")
            print(f"  fix_diff: {len(ctx.fix_diff)} chars over {len(meta.files)} files")
            print(f"  test_diff: {len(ctx.test_diff)} chars")
            print(f"  supersession candidates: "
                  + (", ".join(f"{c.sha[:10]}({c.signal})" for c in ctx.supersession_candidates) or "none"))
            print(f"  introduced-by hints: "
                  + (", ".join(f"{h['sha']}({h['source']},in_range={h['in_range']})" for h in ctx.introduced_by_hints) or "none"))
            return meta.sha, "dry_run", 0.0
        result, raw = analyze.analyze_commit(ctx, args.model, prompts, args.repo_blurb)
        out_file.write_text(
            json.dumps(
                {
                    "sha": meta.sha,
                    "subject": meta.subject,
                    "model": args.model,
                    "candidates": [dataclasses.asdict(c) | {"diff": None} for c in ctx.supersession_candidates],
                    "introduced_by_hints": ctx.introduced_by_hints,
                    "analysis": result.model_dump(),
                    "raw_response": raw,
                },
                indent=2,
            )
        )
        return meta.sha, "completed", 0.0

    stats = {"completed": 0, "cached": 0, "dry_run": 0, "failed": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(do_one, c): c for c in fix_commits}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Analyzing"):
            meta = futures[fut]
            try:
                _, status, _ = fut.result()
                stats[status] += 1
            except Exception as e:
                logger.error(f"{meta.short} failed: {e}")
                stats["failed"] += 1
    logger.info(f"Analyze stage: {stats} (accumulated cost: ${analyze.TOTAL_COST:.4f})")
    if stats["failed"]:
        raise SystemExit("some commits failed analysis — rerun to retry (completed ones are cached)")


def stage_emit(args, out_dir: Path, commits: list[CommitMeta]):
    from swesmith.bug_gen.knowledge import analyze  # lazy: needs litellm

    prompts = yaml.safe_load(Path(args.prompts).read_text())
    analysis_dir = out_dir / "analysis"
    analyses = {}
    for f in sorted(analysis_dir.glob("*.json")):
        data = json.loads(f.read_text())
        analyses[data["sha"]] = analyze.CommitAnalysis.model_validate(data["analysis"])

    if not analyses:
        raise SystemExit("no analyses found — run --stage analyze first")

    # subjects for evidence citations: range commits + any hinted out-of-range shas
    subjects: dict[str, str] = {}
    for c in commits:
        subjects[c.sha] = subjects[c.sha[:10]] = c.subject
    for f in sorted(analysis_dir.glob("*.json")):
        for h in json.loads(f.read_text()).get("introduced_by_hints", []):
            if h.get("subject"):
                subjects.setdefault(h["sha"], h["subject"])

    def resolve_unknown(sha: str):
        key = sha[:10]
        if key not in subjects and sha not in subjects:
            subj = harvest.resolve_subject(args.repo, sha)
            if subj:
                subjects[key] = subj

    merged_dir = out_dir / "merged"
    merged_dir.mkdir(exist_ok=True)
    grouping_cache = merged_dir / "_groups.json"
    if grouping_cache.exists() and not args.redo:
        keyed = {
            (e["commit"], e["bug"]["suggested_id"]): e
            for e in analyze._flat_records(analyses)
        }
        groups = [
            [keyed[(c, sid)] for c, sid in g if (c, sid) in keyed]
            for g in json.loads(grouping_cache.read_text())
        ]
        groups = [g for g in groups if g]
    else:
        groups = analyze.group_records(analyses, args.model, prompts, args.repo_blurb)
        grouping_cache.write_text(
            json.dumps([[[e["commit"], e["bug"]["suggested_id"]] for e in g] for g in groups])
        )
    docs = []
    for group in groups:
        fixed_by = sorted({entry["commit"] for entry in group})
        if len(group) == 1:
            record = group[0]["bug"]
        else:
            hint = group[0]["bug"]["group_hint"] or "group"
            cache = merged_dir / f"{hint}.json"
            if cache.exists() and not args.redo:
                record = json.loads(cache.read_text())
            else:
                merged, _ = analyze.merge_group(group, args.model, prompts, args.repo_blurb)
                record = merged.model_dump()
                cache.write_text(json.dumps(record, indent=2))
            logger.info(f"Merged {len(group)} records for group '{hint}' ({', '.join(s[:10] for s in fixed_by)})")
        doc = record | {"fixed_by": fixed_by}
        for sha in doc.get("introduced_by", []) + doc.get("superseded_by", []):
            resolve_unknown(sha)
        docs.append(doc)

    with open(out_dir / "bugs.jsonl", "w") as f:
        for doc in docs:
            f.write(json.dumps(doc) + "\n")

    written = emit.write_docs(docs, args.hub, args.repo_name, subjects, overwrite=args.overwrite, dry_run=args.dry_run)
    logger.info(f"{'Previewed' if args.dry_run else 'Wrote'} {len(written)} docs"
                + ("" if args.dry_run else f" -> {args.hub / 'knowledge' / 'bugs' / args.repo_name}"))
    print("\n## Index bullets (paste into knowledge/bugs/README.md):\n")
    print(emit.index_bullets(written, docs))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--repo",
        required=True,
        help="Repo to mine: a local clone path, or a GitHub spec (owner/name or URL) "
        "cloned on demand via GITHUB_TOKEN/ssh into logs/bug_knowledge/_repos/",
    )
    parser.add_argument("--rev-range", required=True, help="git rev range, e.g. <base>..origin/<branch>")
    parser.add_argument("--repo-name", required=True, help="Subdirectory name under knowledge/bugs/")
    parser.add_argument("--hub", type=Path, required=True, help="Path to the tkcc-knowledge-hub checkout")
    parser.add_argument("--model", default="together_ai/deepseek-ai/DeepSeek-V4-Pro-0813")
    parser.add_argument("--prompts", default=str(Path(__file__).parents[3] / "configs" / "bug_knowledge" / "prompts.yaml"))
    parser.add_argument("--repo-blurb", default="", help="One-liner describing the repo/branch, included in prompts")
    parser.add_argument("--stage", choices=["harvest", "analyze", "emit", "all"], default="all")
    parser.add_argument("--shas", nargs="+", help="Only analyze these commits (full or prefix)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--redo", action="store_true", help="Regenerate cached analyses/merges")
    parser.add_argument("--dry-run", action="store_true", help="analyze: print context, no LLM; emit: print docs, no write")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing docs in the hub")
    args = parser.parse_args()

    repo_spec = args.repo
    args.repo = harvest.resolve_repo(repo_spec, LOG_DIR_BUG_KNOWLEDGE / "_repos")
    try:
        args.rev_range = harvest.normalize_range(args.repo, args.rev_range)
    except SystemExit:
        if args.repo == Path(repo_spec):
            raise  # local clone: nothing to refresh
        harvest.resolve_repo(repo_spec, LOG_DIR_BUG_KNOWLEDGE / "_repos", update=True)
        args.rev_range = harvest.normalize_range(args.repo, args.rev_range)
    out_dir = run_dir(args.repo_name, args.rev_range, args.repo)

    if args.stage in ("harvest", "all"):
        commits = stage_harvest(args, out_dir)
    else:
        commits = load_commits(out_dir)
    if args.stage in ("analyze", "all"):
        stage_analyze(args, out_dir, commits)
    if args.stage in ("emit", "all"):
        stage_emit(args, out_dir, commits)


if __name__ == "__main__":
    main()
