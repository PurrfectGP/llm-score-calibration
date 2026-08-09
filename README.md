# Getting usable numbers out of an LLM

Four techniques for numeric scoring with a language model, pulled out of a
production personality scorer. Model-agnostic, dependency-free, tested against a
fake scorer so you can run the whole thing with no API key and no spend.

You supply a callable that takes a prompt and returns a score, a confidence and
some evidence. Everything here is the scaffolding around it.

## The problem

Ask a model to rate something from -5 to +5 and it will hand you a pile of
answers between -1 and +1. It is not being cautious. When the scale has no
described endpoints, the middle is genuinely the best single guess, so that is
where a well-behaved model goes. You end up with a scorer whose output has
almost no variance, which means it carries almost no information, and every
downstream comparison you build on it is noise.

Turning the temperature up does not fix this. It widens the distribution without
making it correct.

## 1. Anchor the scale

Describe the endpoints and a couple of interior points in words. The numbers
mean nothing on their own.

```python
ANCHORS = [
    Anchor(+5, "unmistakable, stated outright"),
    Anchor(+3, "strongly present"),
    Anchor(0,  "no signal either way"),
    Anchor(-3, "clearly absent"),
    Anchor(-5, "the clear opposite, stated outright"),
]
```

They render lowest first, so the model reads the scale in order rather than
having to assemble it.

## 2. Tell it to spread out, and separate score from confidence

Anchors fix the scale. They do not fix the reluctance to use it. The instruction
that does:

> Use the FULL range, including the endpoints where they fit. Do NOT cluster your
> answers near the middle. If the evidence is weak, say so in the confidence
> field rather than by moving the score toward zero: a low score and a low
> confidence mean different things.

That last sentence matters more than the rest. Without a confidence field, "I am
not sure" and "this is genuinely neutral" both come out as zero, and you cannot
tell them apart afterwards. Give the model somewhere else to put its uncertainty
and the score stops absorbing it.

## 3. Ask again when it is not sure

```python
result = score_with_consensus(prompt, my_scorer, threshold=0.70, observers=3)
```

Above the threshold you pay for one call. Below it you take three and use the
median.

Median, not mean, and deliberately: one observer landing on an endpoint must not
drag the answer. If it can, you will quietly start distrusting the endpoints,
and you have just undone everything in steps 1 and 2.

`result.disagreement` is the spread across observers. High disagreement on a
confident answer is the interesting case, because it means the confidence was
not earned, and those are the rows worth putting in front of a human.

0.70 is a starting point, not a discovered constant. Tune it against your own
labelled set. Too high and you pay for consensus on everything; too low and the
escalation never fires.

## 4. Keep generated data out of the anchor pool

This is the one that is easy to skip and expensive to undo.

Few-shot examples improve scoring, so you want a pool of them. Building that
pool by hand is slow, so the obvious move is to generate examples with the model
and store those. Do that without a guard and the model is being calibrated
against its own output. It will drift, and you will have removed the only thing
that could have measured the drift.

```python
Example(text=..., score=..., status="approved", is_diagnostic=True)
```

`is_diagnostic` marks anything machine-generated. Those rows are worth keeping,
because they tell you about coverage and about the model. They are simply never
eligible as few-shot anchors. `select_examples` enforces it, and the test that
matters is the one proving a diagnostic row at 0.99 confidence still loses to a
real row at 0.50.

Selection order, once the diagnostic rows are out:

1. **corrected before approved.** A human who changed the score has told you more
   than a human who agreed with one.
2. higher confidence first inside each group.
3. then spread across the scale, because three examples that all sit at +4 teach
   the model that +4 is the answer.

## Version your scores

```python
Example(..., version="gemini-3.1-pro-preview/spec-1")
stale = expire(pool, "gemini-2.5")
```

Anchors are calibrated against the score distribution of the model that produced
them. Swap models and the old rows are not exactly wrong, they are tuned to a
distribution that no longer exists. Stamp each one with the model and prompt-spec
that produced it, and you can expire them with a query after a migration instead
of trying to remember which ones came from where.

## Running it

```
python -m pytest test_calibration.py -q
```

18 tests, no network, no key, no spend. The fake scorer returns a queued list of
readings, so the consensus behaviour is deterministic and actually asserted
rather than eyeballed.

## What this is not

Not a framework, not a package on PyPI, and not a replacement for a labelled
evaluation set. It is the scaffolding that makes a scorer's output worth
measuring. You still have to measure it.

## Licence

Apache 2.0. See LICENSE.
