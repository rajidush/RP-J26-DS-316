# D09 ONNX and INT8

**Question:** How do I fit all the models into about 2 GB of memory with no graphics card?
**Decision:** Run every model with ONNX Runtime. Use the smaller INT8 version only when it changes no decision. First done on 10 October 2026, commit `d89a8f4`. Last checked on 18 October 2026, commit `d3a3bf5`.

INT8 stores a number in 8 bits in place of 32.

## What I compared

313 messages at ages 9, 12 and 15. "Changed" means a different response or category from the full version.

| Model | INT8 on the main layers | INT8 on the word table only | Used in the app |
|---|---|---|---|
| RoBERTa | 9 changed | **0 changed** | Word table |
| toxic-bert | **0 changed** | not needed | Main layers |
| Self-harm model | 3 changed | **0 changed** | Word table |
| Grooming model | 6 changed | **0 changed** | Word table |

| Model | Full size | Size in the app |
|---|---|---|
| RoBERTa | 475.7 MB | 364.2 MB |
| toxic-bert | 417.9 MB | 173.7 MB |
| Self-harm model | 417.9 MB | 349.8 MB |
| Grooming model | 271.1 MB | 130.7 MB |
| Meme model | 593.5 MB | 351.1 MB |

## Why I chose it

- With all the models loaded, the peak is 1,847 MB, and PyTorch is not loaded at all.
- The smallest version was not always safe. For the self-harm model it lost "i burned myself on purpose again", so I kept a larger file.

## Proof

- Code: [export_onnx.py](../../tools/export_onnx.py), [export_meme_onnx.py](../../tools/export_meme_onnx.py)
- Test: [test_onnx_backend.py](../../tests/test_onnx_backend.py)
- Results: [onnx_parity.json](../../evaluation/results/onnx_parity.json), [meme_onnx_parity.json](../../evaluation/results/meme_onnx_parity.json), [resources.md](../../evaluation/results/resources.md)

## Limits

- "No decision changed" is true for these 313 messages. It is not proven for every message.
- The meme model was checked in a different way. Its INT8 version moves some scores, but its test AUROC stays at 0.750 against 0.752.
