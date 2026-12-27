# D10 Read only what changed on the screen

**Question:** Reading the full screen takes about one second. How can C2 keep checking without slowing the laptop?
**Decision:** Compare a small copy of the screen with the last one, and read only the part that changed. 10 October 2026, commit `a2b7d33`.

## What I compared

| Screen | Time |
|---|---|
| Read everything | 1,049 ms |
| One new chat message | 243 ms |
| Nothing changed | 11 ms |

Choice of OCR model (prototype, 12 known phrases on a real browser page):

| Model | Phrases read | Time |
|---|---|---|
| PP-OCRv5 mobile | 9 of 12 | 2,951 ms |
| **PP-OCRv6 tiny** | **12 of 12** | **738 ms** |

Does reading from the screen change the decision? I drew 107 messages in 5 chat styles and compared them with the same messages typed. C2 gave the same response for 97.5% to 100% of them.

## Why I chose it

- Most of the time a screen does not change, so most checks are almost free.
- The newer, smaller OCR model was both faster and more accurate on my page.

## Proof

- Code: [screen.py](../../src/readers/screen.py), [ocr.py](../../src/readers/ocr.py)
- Tests: [test_screen_reader.py](../../tests/test_screen_reader.py), [test_ocr.py](../../tests/test_ocr.py)
- Results: [resources.md](../../evaluation/results/resources.md), [screen_text.json](../../evaluation/results/screen_text.json)

## Limits

- OCR misreads stretched or starred words. "kiiiill" was read as "kifll", so C2 can miss it.
- The chat screens were drawn by a script. They are not from a real chat app.
