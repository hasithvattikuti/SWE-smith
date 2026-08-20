"""
Stage 3-4: LLM analysis of fix commits + grouping/merging of same-bug-class
analyses. One completion call per fix commit; one extra call per multi-commit
group. Providers via litellm (`together_ai/<model>`, `anthropic/<model>`, ...).
"""

from __future__ import annotations

import json
import logging
import re

import jinja2
import litellm

from litellm import completion
from pydantic import BaseModel, Field, ValidationError
from tenacity import (
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

from swesmith.bug_gen.knowledge.harvest import CommitContext

logging.getLogger("LiteLLM").setLevel(logging.WARNING)
litellm.drop_params = True
litellm.suppress_debug_info = True
logger = logging.getLogger(__name__)

# Best-effort running cost (litellm has no pricing for many Together-hosted models).
TOTAL_COST = 0.0


class AppliesTo(BaseModel):
    op_kind: list[str] = Field(default_factory=list)
    dtype: list[str] = Field(default_factory=list)
    arch: list[str] = Field(default_factory=list)
    bound_class: list[str] = Field(default_factory=list)


class BugRecord(BaseModel):
    suggested_id: str
    title: str
    symptom: str
    root_cause: str
    fix_mechanism: str
    correctness_assessment: str
    pattern: str
    pattern_code: str = ""
    tags: list[str] = Field(default_factory=list)
    applies_to: AppliesTo = Field(default_factory=AppliesTo)
    status: str = "fixed"  # fixed | superseded | partially_fixed
    introduced_by: list[str] = Field(default_factory=list)
    superseded_by: list[str] = Field(default_factory=list)
    group_hint: str = ""


class CommitAnalysis(BaseModel):
    is_real_bug_fix: bool
    reasoning: str = ""
    bugs: list[BugRecord] = Field(default_factory=list)


class ParseFailure(Exception):
    pass


@retry(
    reraise=True,
    stop=stop_after_attempt(6),
    wait=wait_exponential(multiplier=1, min=4, max=60),
    retry=retry_if_not_exception_type((KeyboardInterrupt, ParseFailure)),
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
def _complete(model: str, messages: list[dict]) -> str:
    global TOTAL_COST
    response = completion(model=model, messages=messages, temperature=0, timeout=600)
    try:
        TOTAL_COST += litellm.completion_cost(response, model=model)
    except Exception:
        pass
    return response.choices[0].message.content or ""


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model response (fenced or bare)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    start = text.find("{")
    if start != -1:
        candidates.append(text[start : text.rfind("}") + 1])
    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    raise ParseFailure(f"no parseable JSON object in response ({len(text)} chars)")


def _validated_call(model: str, messages: list[dict], schema: type[BaseModel], attempts: int = 3):
    """Call the model, parse+validate JSON; on parse failure, retry with the error appended."""
    convo = list(messages)
    last_err: Exception = ParseFailure("no attempts made")
    for _ in range(attempts):
        raw = _complete(model, convo)
        try:
            return schema.model_validate(extract_json(raw)), raw
        except (ParseFailure, ValidationError) as e:
            last_err = e
            convo = convo + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": f"Your previous response could not be parsed/validated: {e}\n"
                    "Respond again with ONLY a valid JSON object matching the requested schema.",
                },
            ]
    raise ParseFailure(f"failed after {attempts} attempts: {last_err}")


def _render(template_str: str, **kwargs) -> str:
    return jinja2.Environment().from_string(template_str).render(**kwargs)


def analyze_commit(
    ctx: CommitContext, model: str, prompts: dict, repo_blurb: str
) -> tuple[CommitAnalysis, str]:
    messages = [
        {"role": "system", "content": prompts["system"]},
        {
            "role": "user",
            "content": _render(
                prompts["analyze"],
                meta=ctx.meta,
                repo_blurb=repo_blurb,
                fix_diff=ctx.fix_diff,
                test_diff=ctx.test_diff,
                candidates=ctx.supersession_candidates,
                introduced_by_hints=ctx.introduced_by_hints,
            ),
        },
    ]
    return _validated_call(model, messages, CommitAnalysis)


def merge_group(
    records: list[dict], model: str, prompts: dict, repo_blurb: str
) -> tuple[BugRecord, str]:
    """Merge >1 BugRecords sharing a group_hint into one unified record."""
    messages = [
        {"role": "system", "content": prompts["system"]},
        {
            "role": "user",
            "content": _render(
                prompts["merge"],
                records=json.dumps([r["bug"] for r in records], indent=2),
                commits=[r["commit"] for r in records],
                repo_blurb=repo_blurb,
            ),
        },
    ]
    return _validated_call(model, messages, BugRecord)


class GroupingDecision(BaseModel):
    groups: list[list[int]] = Field(default_factory=list)


def _flat_records(analyses: dict[str, CommitAnalysis]) -> list[dict]:
    return [
        {"commit": sha, "bug": bug.model_dump()}
        for sha, analysis in sorted(analyses.items())
        for bug in analysis.bugs
    ]


def group_records(
    analyses: dict[str, CommitAnalysis], model: str, prompts: dict, repo_blurb: str
) -> list[list[dict]]:
    """Group same-bug-class records across commits. Hints are generated
    per-commit so they rarely match exactly (e.g. 'set_e_snapshot' vs
    'set_e_snapshot_loss') — one LLM call decides the multi-member groups;
    everything ungrouped stays a singleton. Falls back to exact hint match."""
    entries = _flat_records(analyses)
    if len(entries) < 2:
        return [[e] for e in entries]

    summaries = [
        {
            "idx": i,
            "commit": e["commit"][:10],
            "suggested_id": e["bug"]["suggested_id"],
            "title": e["bug"]["title"],
            "group_hint": e["bug"]["group_hint"],
            "symptom": e["bug"]["symptom"][:200],
        }
        for i, e in enumerate(entries)
    ]
    try:
        decision, _ = _validated_call(
            model,
            [
                {"role": "system", "content": prompts["system"]},
                {
                    "role": "user",
                    "content": _render(
                        prompts["group"],
                        records=json.dumps(summaries, indent=2),
                        repo_blurb=repo_blurb,
                    ),
                },
            ],
            GroupingDecision,
        )
        multi = [
            sorted(set(g))
            for g in decision.groups
            if len(set(g)) > 1 and all(0 <= i < len(entries) for i in g)
        ]
    except ParseFailure as e:
        logger.warning(f"LLM grouping failed ({e}); falling back to exact hint match")
        by_hint: dict[str, list[int]] = {}
        for i, entry in enumerate(entries):
            hint = entry["bug"]["group_hint"]
            if hint:
                by_hint.setdefault(hint, []).append(i)
        multi = [idxs for idxs in by_hint.values() if len(idxs) > 1]

    grouped = {i for g in multi for i in g}
    return [[entries[i] for i in g] for g in multi] + [
        [e] for i, e in enumerate(entries) if i not in grouped
    ]
