# What was built

C2 takes text, screen content, speech and memes. It decides if the content is harmful, how serious it is for the child's age, and why.

```
typed chat ───────────────┐
screen ──► OCR ───────────┼──► text ──► keyword rules + text models ──► framing and game checks ─┐
speech ──► Whisper ───────┘                                                                      ├──► age rules ──► decision
memes ───► picture finder ──► meme model (shown as evidence only) ───────────────────────────────┘                 + reason
```

The models are described in [models.md](models.md).

## Parts, code and tests

| Part | What it does | Code | Test | Merged in |
|---|---|---|---|---|
| Keyword rules | Finds explicit harm and names the rule that matched | [lexicon.py](../../src/engine/lexicon.py) | [test](../../tests/test_lexicon.py) | [PR 22](https://github.com/rajidush/RP-J26-DS-316/pull/22) |
| Two text models | Find harm that has no clear keyword | [heads.py](../../src/engine/heads.py), [text_scorer.py](../../src/engine/text_scorer.py) | [test](../../tests/test_text_scorer.py) | PR 22 |
| Framing check | Protects a child who reports or quotes harm | [framing.py](../../src/engine/framing.py) | [test](../../tests/test_framing.py) | PR 22 |
| Age rules | Turn a score into a response for ages 8-10, 11-13 and 14-15 | [decide.py](../../src/engine/decide.py) | [test](../../tests/test_decision.py) | PR 22 |
| Reason for each decision | Records the rules, scores and threshold used | [verdict.py](../../src/engine/verdict.py) | [test](../../tests/test_verdict.py) | PR 22 |
| Screen reader | Reads only the part of the screen that changed | [screen.py](../../src/readers/screen.py), [ocr.py](../../src/readers/ocr.py) | [test](../../tests/test_screen_reader.py) | PR 22, [PR 41](https://github.com/rajidush/RP-J26-DS-316/pull/41) |
| Speech reader | Cuts speech into sentences and turns them into text | [speech.py](../../src/readers/speech.py), [asr.py](../../src/readers/asr.py) | [test](../../tests/test_speech_reader.py) | PR 22 |
| Desktop app | Watches the screen and audio, and shows each decision | [runtime.py](../../src/agent/runtime.py), [main.py](../../src/app/main.py) | [test](../../tests/test_agent.py) | PR 22 |
| Meme model | Scores a picture together with its caption | [meme_model](../../meme_model/README.md), [meme_scorer.py](../../src/engine/meme_scorer.py) | [test](../../tests/test_meme_model.py) | [PR 34](https://github.com/rajidush/RP-J26-DS-316/pull/34), [PR 35](https://github.com/rajidush/RP-J26-DS-316/pull/35) |
| Picture finder | Finds memes on a full screen | [pictures.py](../../src/readers/pictures.py) | [test](../../tests/test_pictures.py) | [PR 36](https://github.com/rajidush/RP-J26-DS-316/pull/36) |
| Link to Component 3 | Sends a checked message without the harmful words | [component2.py](../../src/component2.py) | [test](../../tests/test_component2.py) | [PR 37](https://github.com/rajidush/RP-J26-DS-316/pull/37) |
| Self-harm model | Reads the writer's own statements about self-harm | [self_harm.py](../../src/engine/self_harm.py) | [test](../../tests/test_self_harm.py) | [PR 38](https://github.com/rajidush/RP-J26-DS-316/pull/38) |
| Grooming model | Looks for seven grooming tactics | [grooming.py](../../src/engine/grooming.py) | [test](../../tests/test_grooming.py) | [PR 39](https://github.com/rajidush/RP-J26-DS-316/pull/39) |
| Unreadable text check | Stops the models from scoring OCR garbage | [text_scorer.py](../../src/engine/text_scorer.py) | [test](../../tests/test_word_check.py) | [PR 42](https://github.com/rajidush/RP-J26-DS-316/pull/42) |
| Signals for the learned fusion | Keep every score, the reading quality and who would be hurt | [signals.py](../../src/engine/signals.py), [target.py](../../src/engine/target.py) | [test](../../tests/test_signals.py), [test](../../tests/test_target.py) | [PR 88](https://github.com/rajidush/RP-J26-DS-316/pull/88), still open |

## Timeline

| Date (2026) | What was finished | Pull request |
|---|---|---|
| 29 September to 8 October | Component plan, first keyword layer, output checked against the team schema | [4](https://github.com/rajidush/RP-J26-DS-316/pull/4), [7](https://github.com/rajidush/RP-J26-DS-316/pull/7), [18](https://github.com/rajidush/RP-J26-DS-316/pull/18) |
| 10 October | Main engine, screen and speech readers, desktop app | [22](https://github.com/rajidush/RP-J26-DS-316/pull/22) |
| 17 October | Meme labels, meme model, ONNX version in the app | [34](https://github.com/rajidush/RP-J26-DS-316/pull/34), [35](https://github.com/rajidush/RP-J26-DS-316/pull/35) |
| 18 October | Memes on screen, team link, self-harm and grooming models, OCR fixes, full test results | [36](https://github.com/rajidush/RP-J26-DS-316/pull/36), [37](https://github.com/rajidush/RP-J26-DS-316/pull/37), [38](https://github.com/rajidush/RP-J26-DS-316/pull/38), [39](https://github.com/rajidush/RP-J26-DS-316/pull/39), [41](https://github.com/rajidush/RP-J26-DS-316/pull/41), [42](https://github.com/rajidush/RP-J26-DS-316/pull/42), [43](https://github.com/rajidush/RP-J26-DS-316/pull/43) |
| 22 October | Meme head v2 (failed its rule), speech transcript in demo mode | [52](https://github.com/rajidush/RP-J26-DS-316/pull/52), [53](https://github.com/rajidush/RP-J26-DS-316/pull/53) |
| 23 October | Self-harm model v2 (failed its rule) | Branch `c2/self-harm-v2`, not merged |
| 27 December | Signals and pass rules for the learned fusion | [88](https://github.com/rajidush/RP-J26-DS-316/pull/88), still open |

The full history: `git log --date=short --format="%h %ad %an %s" -- component2_hate_speech_detection`
