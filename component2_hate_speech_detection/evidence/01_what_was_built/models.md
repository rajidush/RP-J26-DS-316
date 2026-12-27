# Models in C2

Counted from the model files on 27 December 2026 with [count_parameters.py](../scripts/count_parameters.py). Raw output: [model_parameters.json](model_parameters.json).

## Scoring models

| Job | Model | Type | Parameters | Outputs | Size in the app |
|---|---|---|---|---|---|
| Hate | `facebook/roberta-hate-speech-dynabench-r4-target` | RoBERTa, 12 layers | 124,647,170 | 2: nothate, hate | 364.2 MB |
| Insults, threats, toxicity | `unitary/toxic-bert` | BERT, 12 layers | 109,486,854 | 6: toxic, severe_toxic, obscene, threat, insult, identity_hate | 173.7 MB |
| Self-harm | `sentinet/suicidality` | ELECTRA, 12 layers | 109,483,778 | 2: LABEL_0 (no), LABEL_1 (yes) | 349.8 MB |
| Grooming | `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` | DeBERTa-v3, 12 layers | 70,830,722 | 2: entailment, not_entailment | 130.7 MB |
| Memes | CLIP ViT-B/32 and my trained head | Image and text | 155,477,761 | 1 score | 351.1 MB |

## Reading models

| Job | Model | Parameters | Size |
|---|---|---|---|
| Find text on the screen | PP-OCRv6 tiny, detection | 428,468 | 1.7 MB |
| Read that text | PP-OCRv6 tiny, recognition | 1,104,524 | 4.3 MB |
| Speech to text | Whisper tiny (faster-whisper) | About 38 million, worked out from the file size | 72.0 MB file |

These models only turn the screen or speech into text. They do not judge it.

## How each output becomes a score

| Model | Score used by C2 |
|---|---|
| RoBERTa | The probability of "hate" |
| toxic-bert | The highest of its 6 labels. The labels are separate, so more than one can be high |
| Self-harm model | The probability of LABEL_1. It counts only for the writer's own statement, at 0.90 or higher |
| Grooming model | It is asked 7 questions, one for each tactic. The highest "entailment" probability counts, at 0.60 or higher |
| Meme model | One score, divided by a temperature of 2.3367 before it becomes a probability. It is shown only and cannot change a decision |

Long text is read in overlapping pieces, and the highest score is kept. The code is in [heads.py](../../src/engine/heads.py), and the limits are in [decision.json](../../packs/policy/decision.json).

## What I trained and what I did not

- **Used as published:** the four text models, OCR and Whisper. I set the rules around them.
- **Trained:** the meme head only. It has 4,200,449 parameters. CLIP itself has 151,277,313 parameters and stays frozen. The exported file has one number less than the two together, because the app does not need CLIP's scale value.
- **Meme head settings:** AdamW, learning rate 0.0001, weight decay 0.0001, dropout 0.4, batch size 64, at most 20 epochs, early stopping after 5 epochs without a better validation score.
- **Meme data:** 8,000 memes for training, 500 for validation and 500 for testing (Hateful Memes).
- **Retrained but not used:** meme head v2 and self-harm model v2. Both failed the rules I had fixed first. See [04](../04_what_did_not_work/README.md).

Meme training details: [meme_model/README.md](../../meme_model/README.md).
