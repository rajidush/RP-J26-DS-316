# Learned fusion (PP2 work)

**Status on 27 December 2026: not trained yet.** The inputs and the pass rules are ready. There is no fusion result to show.

## The problem

Today C2 joins its models with rules that I set by hand:

- The two text models use the [corroboration rule](../02_why_these_choices/D02_corroboration_rule.md).
- The self-harm and grooming models each decide alone when they pass their own limit.
- [fusion.py](../../src/engine/fusion.py) can join text and picture scores with fixed weights (0.60 and 0.40). In the app only the text score is used there, because the meme score is not calibrated.

This is not learned fusion. It also causes a real mistake: C2 reads "I am going to kill him" as the writer's own self-harm (checked on 27 December 2026), because no model says **who** would be hurt.

## The idea

One small trained model takes every score, together with:

1. **how clearly the text was read** from the screen or the speech, and
2. **who would be hurt:** the writer, another person or someone in a game.

The app keeps today's rules until the trained model passes every rule below.

## Steps

| Step | Status | Proof |
|---|---|---|
| 1. Keep every score and the reading quality | Done, 27 December | Commit `e937caf`, [signals.py](../../src/engine/signals.py), [test](../../tests/test_signals.py) |
| 2. Add the "who would be hurt" signal | Done, 27 December | Commit `6bc45f9`, [target.py](../../src/engine/target.py), [test](../../tests/test_target.py) |
| 3. Check that steps 1 and 2 change no decision | Done, 27 December: 0 of 864 changed | [2026-12-27_decisions_unchanged](2026-12-27_decisions_unchanged/README.md) |
| 4. Fix the pass rules before training | Done, 27 December 10:41 | Commit `a44844e`, [fusion_rules.py](../../evaluation/fusion_rules.py), [test](../../tests/test_fusion_rules.py) |
| 5. Prepare the training messages and the comparison | In progress | None yet |
| 6. Train and compare with simpler methods | Not started | None yet |
| 7. Independent test set, written and labelled by other people | Not started | None yet |
| 8. Open the test set once and apply the rules | Not started | None yet |

## Pass rules

Fixed on 27 December 2026, before any training. All seven must hold on messages that other people wrote and labelled.

| | Checks | Passes if |
|---|---|---|
| R1 | Harm caught | At least 10 points more than C2 today, and p below 0.05 |
| R2 | False alerts | At most 2 more per 200 harmless messages |
| R3 | Self-harm | Catches at least as many as C2 today |
| R4 | Film and game threats | At most 4 of 40 read as self-harm |
| R5 | Laptop | Below 2,048 MB, and at most 5 ms added per message |
| R6 | Sentences where another person is hurt | At most half as many read as self-harm as today, and p below 0.05 |
| R7 | The same sentences where the writer is hurt | Catches at least as many as C2 today |

If one rule fails, today's rules stay in the app and I report the result as it is.

## What it will be compared with

Each model alone, a 50/50 average, today's rules, and logistic regression. This shows whether the new model is worth its extra complexity.

## Rules for this folder

- Each run gets its own folder: `YYYY-MM-DD_what_it_shows`.
- A result on messages I have already seen can help me choose a method. It is not proof that the method works, and its page must say so.
