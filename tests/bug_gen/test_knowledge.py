import pytest

from swesmith.bug_gen.knowledge.harvest import (
    _split_diff,
    is_fix_candidate,
    maybe_shorten,
    parse_github_spec,
)
from swesmith.bug_gen.knowledge.analyze import ParseFailure, extract_json
from swesmith.bug_gen.knowledge.emit import render_doc, snake_id

SAMPLE_DIFF = """diff --git a/tensorrt_llm/_torch/speculative/dflash.py b/tensorrt_llm/_torch/speculative/dflash.py
index 111..222 100644
--- a/tensorrt_llm/_torch/speculative/dflash.py
+++ b/tensorrt_llm/_torch/speculative/dflash.py
@@ -10,4 +10,5 @@ def forward(self):
 a
 b
+c
 d
diff --git a/tests/unittest/_torch/speculative/test_rejection_sampling.py b/tests/unittest/_torch/speculative/test_rejection_sampling.py
index 333..444 100644
--- a/tests/unittest/_torch/speculative/test_rejection_sampling.py
+++ b/tests/unittest/_torch/speculative/test_rejection_sampling.py
@@ -1,2 +1,3 @@
+new test
 x
 y
"""


def test_is_fix_candidate():
    assert is_fix_candidate("[None][fix] DFlash: clamp drafter positions")
    assert is_fix_candidate("Fixes a crash in the warm run script")
    assert is_fix_candidate("resolve deadlock on empty ranks")
    assert not is_fix_candidate("[None][feat] Rejection sampling for one-model Eagle3")
    assert not is_fix_candidate("[None][chore] serve config + bring-up harness")
    # "fixed-point" should not trip the word match
    assert not is_fix_candidate("add fixture-based benchmark suite")


def test_split_diff_and_test_classification():
    diffs = _split_diff(SAMPLE_DIFF)
    assert [d.path for d in diffs] == [
        "tensorrt_llm/_torch/speculative/dflash.py",
        "tests/unittest/_torch/speculative/test_rejection_sampling.py",
    ]
    assert [d.is_test for d in diffs] == [False, True]
    assert diffs[0].old_hunks == [(10, 13)]
    assert diffs[0].new_hunks == [(10, 14)]
    assert "def forward" in diffs[0].text


def test_maybe_shorten():
    assert maybe_shorten("short", 100) == "short"
    long = "x" * 1000
    shortened = maybe_shorten(long, 100)
    assert len(shortened) < 200 and "truncated" in shortened


def test_extract_json():
    obj = {"is_real_bug_fix": True, "bugs": []}
    assert extract_json('```json\n{"is_real_bug_fix": true, "bugs": []}\n```') == obj
    assert extract_json('Sure! {"is_real_bug_fix": true, "bugs": []} done') == obj
    with pytest.raises(ParseFailure):
        extract_json("no json here")


def test_parse_github_spec():
    expected = ("togethercomputer", "together-TensorRT-LLM")
    assert parse_github_spec("togethercomputer/together-TensorRT-LLM") == expected
    assert parse_github_spec("https://github.com/togethercomputer/together-TensorRT-LLM.git") == expected
    assert parse_github_spec("git@github.com:togethercomputer/together-TensorRT-LLM.git") == expected
    assert parse_github_spec("/some/local/path/that/does/not/exist") is None


def test_snake_id():
    assert snake_id("DFlash: Zero-Mass Force Accept!") == "dflash_zero_mass_force_accept"
    assert snake_id("---") == "unnamed_bug"


def test_render_doc():
    doc = {
        "suggested_id": "dflash_zero_mass_force_accept",
        "title": "Zero-mass draft probabilities force-accept in rejection sampling",
        "symptom": "Stale rows accepted unconditionally.",
        "root_cause": "u * 0 < p is true whenever p > 0.",
        "fix_mechanism": "Guard acceptance with (q > 0).",
        "correctness_assessment": "The fix stands; regression tests added.",
        "pattern": "Zero-probability rows must be rejected explicitly.",
        "pattern_code": "accept = (q_t > 0) & (torch.rand_like(p_t) * q_t < p_t)",
        "tags": ["Speculative Decoding", "rejection_sampling"],
        "applies_to": {"op_kind": ["sampling"], "dtype": [], "arch": [], "bound_class": []},
        "status": "fixed",
        "introduced_by": ["03a1e268aa1111111111"],
        "superseded_by": [],
        "group_hint": "",
        "fixed_by": ["7622e37f4410a29be40cbe247e2fffbf5f7713e4"],
    }
    subjects = {
        "03a1e268aa": "[None][feat] Rejection sampling for one-model Eagle3 / DFlash speculation",
        "7622e37f44": "[None][fix] DFlash rejection: reject zero-mass q reads",
    }
    doc_id, md = render_doc(doc, "together-tensorrt-llm", subjects)
    assert doc_id == "dflash_zero_mass_force_accept"
    assert md.startswith("---\nid: dflash_zero_mass_force_accept\nnode_type: bug\nrepo: together-tensorrt-llm\n")
    assert "tags: [speculative_decoding, rejection_sampling]" in md
    assert "  op_kind: [sampling]" in md
    assert "status: fixed" in md
    assert "  introduced_by: [03a1e268aa]" in md
    assert "  fixed_by: [7622e37f44]" in md
    for section in ("## Symptom", "## Root cause", "## Fix", "## Correctness assessment", "## Pattern", "## Evidence"):
        assert section in md
    assert "```python" in md
    assert "- `03a1e268aa` — [None][feat] Rejection sampling for one-model Eagle3 / DFlash speculation (introduced)" in md
    assert "- `7622e37f44` — [None][fix] DFlash rejection: reject zero-mass q reads (fixed)" in md
