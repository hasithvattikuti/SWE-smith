"""
Stage 1-2: harvest commits and assemble per-commit context.

The source repo may be a local clone OR a GitHub spec (`owner/name`, an https
URL, or a git@ URL) — remote specs are cloned bare with `--filter=blob:none`
into a cache dir using GitHub auth (GITHUB_TOKEN if set, else ssh), so no
pre-existing local checkout is needed. All analysis is read-only `git -C`
plumbing addressed by ref/sha; a local clone's working tree is never touched,
and `git log -L` line-history (which the GitHub REST API cannot provide)
keeps working in both modes.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess

from dataclasses import dataclass, field, asdict
from pathlib import Path

logger = logging.getLogger(__name__)

# Word set lifted from swesmith.bug_gen.mirror.collect.utils.PR_KEYWORDS
# (copied rather than imported: that module drags in ghapi/unidiff).
FIX_KEYWORDS = {
    "close",
    "closes",
    "closed",
    "fix",
    "fixes",
    "fixed",
    "resolve",
    "resolves",
    "resolved",
    "bug",
    "correct",
    "corrects",
}

# Same path heuristic as mirror.collect.utils.extract_patches.
TEST_PATH_TOKENS = ("test", "tests", "e2e", "testing")

FIX_TAG_RE = re.compile(r"\[fix\]", re.IGNORECASE)
SHA_IN_MSG_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
FOLLOWUP_RE = re.compile(r"\b(revert|again|follow[- ]?up|re-?fix|supersede)", re.IGNORECASE)
HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _round_robin_hunks(file_diffs: list["FileDiff"], which: str, max_hunks: int):
    """Yield up to max_hunks (path, (start, end)) pairs, taking the 1st hunk of
    each non-test file before any file's 2nd hunk, so multi-file fixes get
    per-file coverage instead of exhausting the budget on the first file."""
    queues = [
        (fd.path, list(fd.old_hunks if which == "old" else fd.new_hunks))
        for fd in file_diffs
        if not fd.is_test
    ]
    yielded = 0
    rank = 0
    while yielded < max_hunks and any(len(q) > rank for _, q in queues):
        for path, q in queues:
            if yielded >= max_hunks:
                break
            if len(q) > rank:
                yield path, q[rank]
                yielded += 1
        rank += 1

REC_SEP = "\x1e"
FIELD_SEP = "\x00"


def git(repo: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


GITHUB_SPEC_RE = re.compile(
    r"^(?:https://github\.com/|git@github\.com:)?"
    r"(?P<owner>[\w.-]+)/(?P<name>[\w.-]+?)(?:\.git)?/?$"
)


def parse_github_spec(spec: str) -> tuple[str, str] | None:
    """`owner/name`, https URL, or git@ URL -> (owner, name); None if not GitHub-shaped."""
    m = GITHUB_SPEC_RE.match(spec.strip())
    return (m.group("owner"), m.group("name")) if m else None


def resolve_repo(spec: str, cache_dir: Path, update: bool = False) -> Path:
    """Resolve --repo to a local git dir. A path that exists is used as-is;
    otherwise treat it as a GitHub spec: bare blob-filtered clone into
    cache_dir. An existing cache is reused as-is unless update=True (callers
    refresh only when a requested rev fails to resolve — an unconditional
    all-branches fetch of a busy repo can stall for many minutes)."""
    local = Path(spec)
    if (local / ".git").exists() or (local / "HEAD").exists():
        return local
    parsed = parse_github_spec(spec)
    if not parsed:
        raise SystemExit(f"--repo {spec!r} is neither a local git dir nor a GitHub owner/name spec")
    owner, name = parsed
    token = os.environ.get("GITHUB_TOKEN")
    urls = []
    if token:
        urls.append(f"https://x-access-token:{token}@github.com/{owner}/{name}.git")
    urls.append(f"git@github.com:{owner}/{name}.git")

    dest = cache_dir / f"{owner}__{name}.git"
    if dest.exists():
        if update:
            logger.info(f"Updating cached clone {dest}")
            git(dest, "fetch", "--force", "origin", "+refs/heads/*:refs/heads/*")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        scheme = "https+token" if url.startswith("https") else "ssh"
        logger.info(f"Cloning github.com/{owner}/{name} via {scheme} (bare, blob-filtered) -> {dest}")
        result = subprocess.run(
            ["git", "clone", "--bare", "--filter=blob:none", url, str(dest)],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return dest
        redacted = result.stderr.replace(token, "***") if token else result.stderr
        errors.append(f"[{scheme}] {redacted.strip()}")
        logger.warning(f"clone via {scheme} failed, trying next auth method")
    raise SystemExit(f"clone of github.com/{owner}/{name} failed:\n" + "\n".join(errors))


def normalize_range(repo: Path, rev_range: str) -> str:
    """Make each side of <base>..<tip> resolvable: in a bare clone there is no
    `origin/` remote-tracking namespace, so strip that prefix when needed."""

    def fix(rev: str) -> str:
        rev = rev.strip()
        for cand in (rev, rev.removeprefix("origin/")):
            if git(repo, "rev-parse", "--verify", "--quiet", f"{cand}^{{commit}}", check=False).strip():
                return cand
        raise SystemExit(f"revision {rev!r} not found in {repo}")

    base, sep, tip = rev_range.partition("..")
    return f"{fix(base)}{sep}{fix(tip) if tip else ''}" if sep else fix(base)


def maybe_shorten(text: str, max_chars: int) -> str:
    """Middle-truncate text to ~max_chars (char-based: no tokenizer dependence)."""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n\n(... truncated ...)\n\n" + text[-half:]


@dataclass
class CommitMeta:
    sha: str
    author: str
    date: str
    subject: str
    body: str
    files: list[str]
    is_fix_candidate: bool = False

    @property
    def short(self) -> str:
        return self.sha[:10]

    def to_dict(self) -> dict:
        return asdict(self) | {"short": self.short}


@dataclass
class FileDiff:
    path: str
    text: str
    old_hunks: list[tuple[int, int]] = field(default_factory=list)  # (start, end) in parent
    new_hunks: list[tuple[int, int]] = field(default_factory=list)  # (start, end) in commit

    @property
    def is_test(self) -> bool:
        return any(tok in self.path for tok in TEST_PATH_TOKENS)


@dataclass
class CandidateMeta:
    sha: str
    subject: str
    signal: str  # message_ref | line_overlap | file_overlap
    diff: str = ""


@dataclass
class CommitContext:
    meta: CommitMeta
    fix_diff: str
    test_diff: str
    supersession_candidates: list[CandidateMeta]
    introduced_by_hints: list[dict]  # {sha, subject, source: message|line_history, in_range}


def is_fix_candidate(subject: str, body: str = "") -> bool:
    if FIX_TAG_RE.search(subject):
        return True
    words = re.findall(r"[a-z]+", subject.lower())
    return any(w in FIX_KEYWORDS for w in words)


def list_commits(repo: Path, rev_range: str) -> list[CommitMeta]:
    """All non-merge commits in rev_range, oldest first."""
    out = git(
        repo,
        "log",
        "--no-merges",
        "--reverse",
        "--format=%x1e%H%x00%an%x00%aI%x00%s%x00%b%x00",
        "--name-only",
        rev_range,
    )
    commits = []
    for record in out.split(REC_SEP):
        if not record.strip():
            continue
        sha, author, date, subject, body, files_blob = record.split(FIELD_SEP, 5)
        files = [ln.strip() for ln in files_blob.splitlines() if ln.strip()]
        commits.append(
            CommitMeta(
                sha=sha,
                author=author,
                date=date,
                subject=subject,
                body=body.strip(),
                files=files,
                is_fix_candidate=is_fix_candidate(subject, body),
            )
        )
    return commits


def _split_diff(raw: str) -> list[FileDiff]:
    """Split `git show` patch output into per-file diffs with hunk line ranges."""
    diffs: list[FileDiff] = []
    current: FileDiff | None = None
    for line in raw.splitlines():
        if line.startswith("diff --git "):
            # `diff --git a/<path> b/<path>` — take the b/ path.
            path = line.split(" b/", 1)[-1] if " b/" in line else line.split()[-1]
            current = FileDiff(path=path, text=line + "\n")
            diffs.append(current)
            continue
        if current is None:
            continue
        current.text += line + "\n"
        m = HUNK_HEADER_RE.match(line)
        if m:
            old_start = int(m.group(1))
            old_count = int(m.group(2) or "1")
            new_start = int(m.group(3))
            new_count = int(m.group(4) or "1")
            current.old_hunks.append((old_start, max(old_start, old_start + old_count - 1)))
            current.new_hunks.append((new_start, max(new_start, new_start + new_count - 1)))
    return diffs


def get_file_diffs(repo: Path, sha: str, unified: int = 12) -> list[FileDiff]:
    raw = git(repo, "show", f"-U{unified}", "--format=", sha)
    return _split_diff(raw)


def _log_shas(repo: Path, *args: str) -> list[str]:
    out = git(repo, "log", "--format=%H", *args, check=False)
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def resolve_subject(repo: Path, sha: str) -> str | None:
    out = git(repo, "log", "-1", "--format=%s", sha, check=False).strip()
    return out or None


def find_supersession_candidates(
    repo: Path,
    meta: CommitMeta,
    tip: str,
    file_diffs: list[FileDiff],
    limit: int = 5,
    max_hunks: int = 6,
) -> list[CandidateMeta]:
    """Later commits (F..tip) that may correct/supersede F, strongest signal first."""
    later_range = f"{meta.sha}..{tip}"
    picked: dict[str, CandidateMeta] = {}

    def add(sha: str, signal: str):
        if sha != meta.sha and sha not in picked and len(picked) < limit:
            subject = resolve_subject(repo, sha) or ""
            picked[sha] = CandidateMeta(sha=sha, subject=subject, signal=signal)

    # 1. Message references: later messages naming F's sha, or revert/follow-up language.
    out = git(repo, "log", "--format=%x1e%H%x00%s%x00%b", later_range, check=False)
    for record in out.split(REC_SEP):
        if not record.strip():
            continue
        sha, subject, body = (record.split(FIELD_SEP, 2) + ["", ""])[:3]
        sha = sha.strip()
        msg = f"{subject}\n{body}"
        if meta.sha[:7] in msg:
            add(sha, "message_ref")
        elif FOLLOWUP_RE.search(msg) and any(f in msg for f in meta.files[:5]):
            add(sha, "message_ref")

    # 2. Line-region overlap: later commits editing the same lines (post-image ranges).
    for path, (start, end) in _round_robin_hunks(file_diffs, "new", max_hunks):
        if len(picked) >= limit:
            break
        for sha in _log_shas(repo, f"-L{start},{end}:{path}", later_range, "--no-patch"):
            add(sha, "line_overlap")

    # 3. File overlap fallback.
    if len(picked) < limit:
        non_test_files = [fd.path for fd in file_diffs if not fd.is_test]
        if non_test_files:
            for sha in _log_shas(repo, later_range, "--", *non_test_files):
                add(sha, "file_overlap")

    return list(picked.values())


def find_introduced_by_hints(
    repo: Path,
    meta: CommitMeta,
    range_shas: set[str],
    file_diffs: list[FileDiff],
    max_hunks: int = 3,
) -> list[dict]:
    """Shas the fix's own message names, plus last touchers of the fixed lines."""
    hints: dict[str, dict] = {}

    def add(sha_prefix: str, source: str):
        full = git(repo, "rev-parse", "--verify", "--quiet", f"{sha_prefix}^{{commit}}", check=False).strip()
        if not full or full == meta.sha or full in hints:
            return
        hints[full] = {
            "sha": full[:10],
            "subject": resolve_subject(repo, full),
            "source": source,
            "in_range": full in range_shas,
        }

    msg = f"{meta.subject}\n{meta.body}"
    for m in SHA_IN_MSG_RE.finditer(msg):
        add(m.group(0), "message")

    for path, (start, end) in _round_robin_hunks(file_diffs, "old", max_hunks):
        for sha in _log_shas(
            repo, "-1", f"-L{start},{end}:{path}", f"{meta.sha}^", "--no-patch"
        ):
            add(sha, "line_history")

    return list(hints.values())


def get_commit_context(
    repo: Path,
    meta: CommitMeta,
    tip: str,
    range_shas: set[str],
    max_diff_chars: int = 24_000,
    max_test_diff_chars: int = 8_000,
    max_candidate_chars: int = 6_000,
) -> CommitContext:
    file_diffs = get_file_diffs(repo, meta.sha)
    fix_diff = "".join(fd.text for fd in file_diffs if not fd.is_test)
    test_diff = "".join(fd.text for fd in file_diffs if fd.is_test)

    candidates = find_supersession_candidates(repo, meta, tip, file_diffs)
    for cand in candidates:
        cand_diffs = get_file_diffs(repo, cand.sha, unified=3)
        cand.diff = maybe_shorten(
            "".join(fd.text for fd in cand_diffs if not fd.is_test), max_candidate_chars
        )

    return CommitContext(
        meta=meta,
        fix_diff=maybe_shorten(fix_diff, max_diff_chars),
        test_diff=maybe_shorten(test_diff, max_test_diff_chars),
        supersession_candidates=candidates,
        introduced_by_hints=find_introduced_by_hints(repo, meta, range_shas, file_diffs),
    )
