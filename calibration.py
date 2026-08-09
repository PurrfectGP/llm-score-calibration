"""Four techniques for getting usable numeric scores out of an LLM.

Model-agnostic and dependency-free. You supply a callable that takes a prompt
and returns (score, confidence, evidence); everything here is the scaffolding
around it.

The four:

  1. anchored prompting      fixed reference points so the scale means something
  2. spread instruction      stops the model bunching every answer near the mean
  3. consensus re-scoring    a second and third look when confidence is low
  4. diagnostic holdout      generated data can be stored without ever becoming
                             a few-shot anchor for live scoring

(4) is the one people skip and then regret. If you bootstrap your anchor pool
with model-generated examples and feed those back in as few-shot, the model is
being calibrated against itself and the whole thing drifts with nothing to
measure the drift against.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

SCALE_MIN = -5
SCALE_MAX = 5


# --------------------------------------------------------------------------
# 1 + 2. the prompt
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Anchor:
    """One reference point on the scale, described in words."""
    score: int
    description: str


def anchor_block(anchors: Sequence[Anchor]) -> str:
    """Render anchors lowest first, so the model reads the scale in order."""
    ordered = sorted(anchors, key=lambda a: a.score)
    return "\n".join("%+d  %s" % (a.score, a.description) for a in ordered)


# Without an instruction like this, models pile answers onto the middle of the
# scale. It is not shyness, it is that the mean is the safest single guess when
# the scale has no described endpoints. Anchors fix the scale; this fixes the
# reluctance to use it.
SPREAD_INSTRUCTION = (
    "Use the FULL range, including the endpoints where they fit. Do NOT cluster "
    "your answers near the middle. If the evidence is weak, say so in the "
    "confidence field rather than by moving the score toward zero: a low score "
    "and a low confidence mean different things."
)


def build_prompt(
    task: str,
    subject: str,
    anchors: Sequence[Anchor],
    examples: Sequence["Example"] = (),
) -> str:
    parts = [
        task.strip(),
        "",
        "Scale, from %d to %d:" % (SCALE_MIN, SCALE_MAX),
        anchor_block(anchors),
        "",
        SPREAD_INSTRUCTION,
    ]
    if examples:
        parts += ["", "Worked examples:"]
        for ex in examples:
            parts.append("---\n%s\n-> %+d  %s" % (ex.text, ex.score, ex.rationale))
    parts += ["", "---", subject.strip(), "->"]
    return "\n".join(parts)


# --------------------------------------------------------------------------
# 3. consensus
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Reading:
    score: float
    confidence: float
    evidence: str = ""


Scorer = Callable[[str], Reading]


def median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if not n:
        raise ValueError("no readings")
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0


@dataclass
class ConsensusResult:
    score: float
    confidence: float
    readings: list[Reading] = field(default_factory=list)
    escalated: bool = False

    @property
    def disagreement(self) -> float:
        """Spread across observers. High spread on a confident answer is the
        interesting case: it means the confidence is not earned."""
        if len(self.readings) < 2:
            return 0.0
        scores = [r.score for r in self.readings]
        return max(scores) - min(scores)


def score_with_consensus(
    prompt: str,
    scorer: Scorer,
    threshold: float = 0.70,
    observers: int = 3,
) -> ConsensusResult:
    """Score once. If the model is not confident, ask again and take the median.

    Median rather than mean: one observer landing on an endpoint should not drag
    the answer, and the whole point of the exercise is to keep endpoints usable.

    `threshold` at 0.70 is a starting point, not a discovered constant. Tune it
    against your own labelled set: too high and you pay for consensus on
    everything, too low and the escalation never fires.
    """
    first = scorer(prompt)
    if first.confidence >= threshold or observers <= 1:
        return ConsensusResult(first.score, first.confidence, [first], escalated=False)

    readings = [first]
    for _ in range(observers - 1):
        readings.append(scorer(prompt))

    return ConsensusResult(
        score=median([r.score for r in readings]),
        confidence=median([r.confidence for r in readings]),
        readings=readings,
        escalated=True,
    )


# --------------------------------------------------------------------------
# 4. the anchor pool, and the holdout that keeps it honest
# --------------------------------------------------------------------------

@dataclass
class Example:
    """A stored example. Only some of these are ever allowed to teach the model.

    `is_diagnostic` marks anything machine-generated. Diagnostic rows are worth
    storing, because they tell you about coverage and about the model, but they
    must never be selected as few-shot anchors or the model is learning from
    itself.

    `version` records what produced the score, as "model/spec". After a model
    migration the old rows are not wrong exactly, they are calibrated against a
    distribution that no longer exists, and you want to expire them with a query
    rather than by memory.
    """
    text: str
    score: int
    rationale: str = ""
    status: str = "pending"          # pending | approved | corrected | rejected
    confidence: float = 0.0
    is_diagnostic: bool = False
    version: str = ""

    @property
    def teachable(self) -> bool:
        return self.status in ("approved", "corrected") and not self.is_diagnostic


def select_examples(pool: Iterable[Example], n: int = 3) -> list[Example]:
    """Pick few-shot examples.

    Order of preference:
      1. corrected before approved. A human who changed the score has told you
         more than a human who agreed with one.
      2. higher confidence first inside each group.
      3. then spread across the scale, because three examples that all sit at +4
         teach the model that +4 is the answer.
    """
    eligible = [e for e in pool if e.teachable]
    if not eligible:
        return []

    eligible.sort(key=lambda e: (0 if e.status == "corrected" else 1, -e.confidence))

    picked: list[Example] = []
    for cand in eligible:
        if len(picked) >= n:
            break
        # keep the running set spread out: skip a candidate whose score is
        # already represented, unless we are running out of pool
        if any(p.score == cand.score for p in picked):
            continue
        picked.append(cand)

    if len(picked) < n:
        for cand in eligible:
            if len(picked) >= n:
                break
            if cand not in picked:
                picked.append(cand)

    return picked[:n]


def expire(pool: Iterable[Example], version_prefix: str) -> list[Example]:
    """Rows whose scores came from a superseded model or spec.

    Call this after a model migration and re-validate what comes back, rather
    than trusting anchors tuned on the old distribution.
    """
    return [e for e in pool if e.version.startswith(version_prefix)]
