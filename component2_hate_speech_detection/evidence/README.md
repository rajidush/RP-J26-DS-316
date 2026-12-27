# Component 2 evidence

This folder shows what I built in Component 2, why I built it that way, how I tested it and what did not work. Every number here points to a file that was measured or recorded. The few numbers from my earlier prototype are marked, because their raw files are in another repository.

**Owner:** Liyanage D. S. (IT23209152) · **Last checked:** 27 December 2026

## Where to look

| Folder | Question it answers |
|---|---|
| [01_what_was_built](01_what_was_built/README.md) | What is in the system? Which models, how many parameters, which outputs? When was each part added? |
| [02_why_these_choices](02_why_these_choices/README.md) | Why this model, this rule, this threshold? What else did I try? |
| [03_how_it_was_tested](03_how_it_was_tested/README.md) | Which test sets, which baselines, which results? How can someone run it again? |
| [04_what_did_not_work](04_what_did_not_work/README.md) | Which experiments failed, and what are the known limits? |
| [05_learned_fusion](05_learned_fusion/README.md) | What is the new work for PP2, and how far is it? |
| [scripts](scripts) | Small scripts that produce the evidence files in this folder |

## Quick answers

| Question | Short answer | Proof |
|---|---|---|
| What does C2 do? | It reads chat, screen text, speech and memes, and decides if the content is harmful for the child's age | [01](01_what_was_built/README.md) |
| How many models run, and how big are they? | Five scoring models, plus OCR and speech-to-text for reading | [Models](01_what_was_built/models.md) |
| How many classes does each model output? | RoBERTa 2, toxic-bert 6, the self-harm model 2, the grooming model 2 (asked 7 questions), the meme model 1 score | [Models](01_what_was_built/models.md) |
| Did you train anything? | The meme head, 4.2 million parameters on a frozen CLIP. The text models are used as published. Two later training runs failed my rules | [Models](01_what_was_built/models.md), [04](04_what_did_not_work/README.md) |
| How are the two text models joined? | One is trusted alone at 0.90 or higher. If not, the other must reach 0.50. If not, the score is cut to 70%. It is not an average | [D02](02_why_these_choices/D02_corroboration_rule.md) |
| Why several models and not one? | Each one misses harm that another catches | [D01](02_why_these_choices/D01_two_text_models.md), [D06](02_why_these_choices/D06_self_harm_model.md) |
| Where do the age thresholds come from? | They are design starting values, checked at three ages. They are not from a paper | [D05](02_why_these_choices/D05_age_thresholds.md) |
| Is it better than a simple filter? | Yes on child-style messages, most clearly for self-harm. About equal on adult public data | [Results](03_how_it_was_tested/results.md) |
| Does it fit a normal laptop? | 1,847 MB peak memory, 37 ms for a typed message (median), CPU only | [Results](03_how_it_was_tested/results.md#speed-and-memory) |
| Does any data leave the laptop? | No internet connection was open during the measurement | [Results](03_how_it_was_tested/results.md#speed-and-memory) |
| What failed? | Meme calibration, two retraining runs and five smaller ideas | [04](04_what_did_not_work/README.md) |
| What are its weak points? | Grooming (6 of 20 on unseen messages), film threats read as self-harm, small test sets | [Known limits](04_what_did_not_work/README.md#known-limits) |
| Is the current fusion learned? | No. Today it is a set of rules. The learned version is the PP2 work and is not trained yet | [05](05_learned_fusion/README.md) |

## How to show it live

Run these from the repository root. On my laptop I type `py -3.14` in place of `python`.

| To show | Command |
|---|---|
| The app | `python -m component2_hate_speech_detection.src.app.main --age 10` |
| The tests | `python -m pytest component2_hate_speech_detection/tests -q` |
| Model sizes and classes | `python -m component2_hate_speech_detection.evidence.scripts.count_parameters` |
| The team pipeline, C2 to C3 to C4 | `python integration/end_to_end_pipeline.py --source component2 --text "nobody likes you, just leave the group" --age 10 --no-history` |

The pipeline command asks for the child's answers, so type a short reply each time. Without `--no-history`, Component 3 waits for more than one alert of this kind before it starts a conversation.

## Rules for this folder

1. **No number without a file.** If I cannot link the proof, I say that it was not measured.
2. **Failures stay.** A failed experiment is recorded with its rule and its result.
3. **Rules come first.** Pass rules are committed before the training they judge, so the commit times show the order.
4. **New runs get a new dated folder**, named `YYYY-MM-DD_what_it_shows`. I do not overwrite an old run.
5. **Nothing private.** No dataset images, captions, model weights or real people's messages.
6. **One home for each result.** Scripts write to [`evaluation/results/`](../evaluation/results), and this folder links there. I copy a result here only when it is missing from this branch.

## Adding a new entry

For a new choice, add `02_why_these_choices/D11_short_name.md` with these headings, then add it to the table there:

```
# D11 Short name
**Question:** what did I have to decide?
**Decision:** what I chose, the date and the commit
## What I compared        the options and their numbers
## Why I chose it
## Proof                  code, test, result file
## Limits                 what it does not show
```

For a new experiment, make a dated folder, save the raw result in it, and add one row to the table in 03, 04 or 05.
