"""Tests against a fake scorer. No API key, no network, no spend."""

import pytest

from calibration import (
    Anchor,
    Example,
    Reading,
    SPREAD_INSTRUCTION,
    anchor_block,
    build_prompt,
    expire,
    median,
    score_with_consensus,
    select_examples,
)

ANCHORS = [
    Anchor(5, "unmistakable, stated outright"),
    Anchor(0, "no signal either way"),
    Anchor(-5, "the clear opposite, stated outright"),
    Anchor(3, "strongly present"),
    Anchor(-3, "clearly absent"),
]


# ---------------------------------------------------------------- prompt ----

def test_anchors_render_lowest_first_with_signs():
    out = anchor_block(ANCHORS)
    lines = out.splitlines()
    assert lines[0].startswith("-5")
    assert lines[-1].startswith("+5")
    assert "+0" in out or " 0" in lines[2]


def test_prompt_carries_the_spread_instruction():
    p = build_prompt("Rate the trait.", "some text", ANCHORS)
    assert SPREAD_INSTRUCTION in p
    assert "some text" in p


def test_prompt_includes_examples_when_given():
    ex = [Example("worked text", 4, "because", status="approved")]
    p = build_prompt("Rate.", "subject", ANCHORS, examples=ex)
    assert "Worked examples" in p
    assert "worked text" in p
    assert "+4" in p


# ------------------------------------------------------------- consensus ----

class FakeScorer:
    """Returns a queued list of readings, one per call."""

    def __init__(self, readings):
        self.queue = list(readings)
        self.calls = 0

    def __call__(self, prompt):
        self.calls += 1
        return self.queue.pop(0) if self.queue else self.queue_last

    @property
    def queue_last(self):
        raise AssertionError("scorer called more times than expected")


def test_confident_answer_is_not_escalated():
    s = FakeScorer([Reading(4.0, 0.9)])
    r = score_with_consensus("p", s, threshold=0.70)
    assert s.calls == 1
    assert r.escalated is False
    assert r.score == 4.0


def test_low_confidence_escalates_and_takes_the_median():
    s = FakeScorer([Reading(1.0, 0.4), Reading(4.0, 0.8), Reading(3.0, 0.7)])
    r = score_with_consensus("p", s, threshold=0.70, observers=3)
    assert s.calls == 3
    assert r.escalated is True
    assert r.score == 3.0          # median of 1, 4, 3
    assert len(r.readings) == 3


def test_median_resists_a_single_extreme_observer():
    # the reason this is median and not mean: one endpoint vote must not drag
    # the answer, or you stop trusting the endpoints and lose the whole point
    s = FakeScorer([Reading(3.0, 0.2), Reading(3.0, 0.9), Reading(-5.0, 0.9)])
    r = score_with_consensus("p", s, threshold=0.70, observers=3)
    assert r.score == 3.0


def test_disagreement_is_reported():
    s = FakeScorer([Reading(1.0, 0.3), Reading(5.0, 0.9), Reading(3.0, 0.9)])
    r = score_with_consensus("p", s, threshold=0.70, observers=3)
    assert r.disagreement == 4.0


def test_single_observer_never_escalates():
    s = FakeScorer([Reading(0.0, 0.1)])
    r = score_with_consensus("p", s, threshold=0.9, observers=1)
    assert s.calls == 1
    assert r.escalated is False


def test_median_of_even_count():
    assert median([1, 2, 3, 4]) == 2.5


def test_median_of_nothing_raises():
    with pytest.raises(ValueError):
        median([])


# -------------------------------------------------------------- holdout ----

def test_diagnostic_rows_are_never_teachable():
    e = Example("generated", 3, status="approved", is_diagnostic=True)
    assert e.teachable is False


def test_pending_and_rejected_rows_are_never_teachable():
    assert Example("t", 1, status="pending").teachable is False
    assert Example("t", 1, status="rejected").teachable is False
    assert Example("t", 1, status="approved").teachable is True
    assert Example("t", 1, status="corrected").teachable is True


def test_selection_excludes_diagnostic_even_at_high_confidence():
    pool = [
        Example("synthetic", 5, status="approved", confidence=0.99, is_diagnostic=True),
        Example("real", 2, status="approved", confidence=0.5),
    ]
    picked = select_examples(pool, n=2)
    assert [p.text for p in picked] == ["real"]


def test_corrected_beats_approved_even_at_lower_confidence():
    pool = [
        Example("approved one", 1, status="approved", confidence=0.95),
        Example("corrected one", 4, status="corrected", confidence=0.55),
    ]
    picked = select_examples(pool, n=1)
    assert picked[0].text == "corrected one"


def test_selection_spreads_across_the_scale():
    pool = [
        Example("a", 4, status="approved", confidence=0.9),
        Example("b", 4, status="approved", confidence=0.89),
        Example("c", 4, status="approved", confidence=0.88),
        Example("d", -3, status="approved", confidence=0.4),
        Example("e", 0, status="approved", confidence=0.3),
    ]
    picked = select_examples(pool, n=3)
    assert len({p.score for p in picked}) == 3


def test_selection_backfills_when_the_pool_is_too_narrow():
    pool = [
        Example("a", 4, status="approved", confidence=0.9),
        Example("b", 4, status="approved", confidence=0.8),
    ]
    picked = select_examples(pool, n=3)
    assert len(picked) == 2      # everything eligible, no duplicates invented


def test_empty_pool_selects_nothing():
    assert select_examples([], n=3) == []


def test_expire_finds_rows_from_a_superseded_model():
    pool = [
        Example("old", 1, version="gemini-2.5-pro/spec-1"),
        Example("new", 1, version="gemini-3.1-pro-preview/spec-1"),
    ]
    stale = expire(pool, "gemini-2.5")
    assert [e.text for e in stale] == ["old"]
