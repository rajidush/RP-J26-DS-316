"""Every signal C2 has for each message: typed, read from a screenshot, and heard as speech.

    python -m component2_hate_speech_detection.fusion_model.record --speak            # first: speech clips for new messages
    python -m component2_hate_speech_detection.fusion_model.record --shard 0/4        # one of four parts, side by side

    typed         the message as written
    typed_ending  the same words with the other ending: without the last full stop, or with one if there was none
    screen        rendered as a chat message and read by C2's OCR
    screen_hard   the same picture made small and faint first
    speech        Windows speech synthesis, heard by C2's Whisper with light room noise
    speech_hard   the same clip under loud noise

The hard copies exist so that reading quality really varies: the fusion can only learn to trust a clear reading
more if it sees unclear ones. The two endings exist so that it cannot learn from the full stop. Public messages
are typed only. How hard each copy is depends only on the message's id, so a rerun gives the same copies. The
records hold numbers and C2's decision, never message text.

Run it again after a stop or after adding messages: it keeps what is finished and records only copies that are
missing or whose text has changed. It cannot see that a model or the engine has changed: then delete the signals
files first. Two runs can still differ on very noisy speech, because Whisper guesses when unsure.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..evaluation.tts import load_wav
from ..src.engine.analyzer import Analyzer, Observation, TextSpan
from .data import OUT, SEED, TYPED, TYPED_ONLY, copies_of, fingerprint, load, norm, other_ending, recorded

AGE = 12
VOICES = ("Microsoft David Desktop", "Microsoft Zira Desktop")
AUDIO = OUT / "speech"
FONT = "C:/Windows/Fonts/segoeui.ttf"
THEMES = (((49, 51, 56), (219, 222, 225), (148, 155, 164)), ((255, 255, 255), (17, 27, 33), (102, 119, 129)))


def spoken(rows: List[dict]) -> List[dict]:
    return [r for r in rows if r["source"] not in TYPED_ONLY]


def clip(row: dict) -> Path:
    return AUDIO / f"{row['id']}-{fingerprint(row)}.wav"


def speak(rows: List[dict]) -> None:
    """All missing clips in one speech process: starting PowerShell once per message would take minutes."""
    AUDIO.mkdir(parents=True, exist_ok=True)
    rows = [r for r in rows if not clip(r).exists()]
    if not rows:
        return
    jobs = [{"t": r["text"], "p": str(clip(r)), "v": VOICES[r["id"] % 2], "r": r["id"] % 5 - 2} for r in rows]
    with tempfile.TemporaryDirectory() as tmp:
        listing = Path(tmp) / "jobs.json"
        listing.write_text(json.dumps(jobs), encoding="utf-8")
        script = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                  f"foreach ($j in (Get-Content -Raw -Encoding UTF8 '{listing}' | ConvertFrom-Json)) {{ "
                  "$s.SelectVoice($j.v); $s.Rate = $j.r; $s.SetOutputToWaveFile($j.p); $s.Speak($j.t) }; $s.Dispose()")
        subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True, capture_output=True, text=True)


def picture(text: str, rng: random.Random, hard: bool) -> Image.Image:
    size = rng.choice((16, 18, 20, 22))
    font, small = ImageFont.truetype(FONT, size), ImageFont.truetype(FONT, size - 5)
    back, ink, grey = rng.choice(THEMES)
    lines, line = [], ""
    for word in text.split():
        if line and font.getlength(f"{line} {word}") > 900:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    lines.append(line)
    step = int(size * 1.45)
    img = Image.new("RGB", (1000, 60 + step * (len(lines) + 1)), back)
    d = ImageDraw.Draw(img)
    d.text((40, 24), "Dilan", font=font, fill=grey)
    d.text((52 + font.getlength("Dilan"), 28), "Today at 4:12 PM", font=small, fill=grey)
    for i, line in enumerate(lines):
        d.text((40, 24 + step * (i + 1)), line, font=font, fill=ink)
    if hard:
        scale, fade = rng.uniform(0.27, 0.50), rng.uniform(0.0, 0.5)
        w, h = img.size
        img = img.resize((int(w * scale), int(h * scale)), Image.BILINEAR).resize((w, h), Image.BILINEAR)
        img = Image.blend(img.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 0.8))), Image.new("RGB", img.size, back), fade)
    return img


def with_noise(audio: np.ndarray, rng: random.Random, hard: bool) -> np.ndarray:
    snr_db = rng.uniform(-7, 4) if hard else rng.uniform(20, 35)
    power = float(np.mean(audio ** 2)) or 1e-9
    noise = np.random.default_rng(rng.randrange(2 ** 31)).normal(0, np.sqrt(power / 10 ** (snr_db / 10)), len(audio))
    return np.clip(audio + noise, -1, 1).astype(np.float32)


class Reader:
    """The message as C2 itself would read it from a screen or hear it."""

    def __init__(self) -> None:
        from ..src.readers.asr import AsrEngine
        from ..src.readers.ocr import OcrEngine

        self.ocr, self.asr = OcrEngine(), AsrEngine()
        # Whisper calculates a little differently when it is loaded on a slow core of the laptop (on 132 clear clips the
        # confidence moved by up to 0.06 and 4 got other words), so every part loads it on the first core, which is a
        # fast one. Without the setting, Whisper's library goes back to that core for every clip, and all parts share it.
        os.environ["KMP_AFFINITY"] = "disabled"
        process = psutil.Process()
        cores = process.cpu_affinity()
        process.cpu_affinity(cores[:1])
        self.asr.transcribe(np.zeros(16000, np.float32))
        process.cpu_affinity(cores)

    def views(self, row: dict) -> Iterator[Tuple[str, Optional[TextSpan]]]:
        from ..src.readers.screen import group_blocks

        audio = load_wav(clip(row))
        for hard in (False, True):
            rng = random.Random(f"{SEED}-{row['id']}-{hard}")
            _, regions = self.ocr.read(picture(row["text"], rng, hard))
            spans = group_blocks(regions)
            # The screen holds one message; anything else the reader returns is a stray header.
            best = max(spans, key=lambda s: difflib.SequenceMatcher(None, norm(s.text), norm(row["text"])).ratio(), default=None)
            yield "screen_hard" if hard else "screen", best
            heard = self.asr.transcribe(with_noise(audio, rng, hard))
            yield ("speech_hard" if hard else "speech",
                   TextSpan(heard.text, "asr", read_confidence=heard.confidence) if heard.text else None)


def to_read(missing: Set[str]) -> bool:
    return bool(missing - set(TYPED))


def copies(row: dict, missing: Set[str], reader: Optional[Reader]) -> Iterator[Tuple[str, Optional[TextSpan]]]:
    """The missing copies. Pictures and speech are made together, because they share one row of random numbers."""
    for view, text in zip(TYPED, (row["text"], other_ending(row["text"]))):
        if view in missing:
            yield view, TextSpan(text)
    if to_read(missing):
        yield from reader.views(row)


def record(rows: List[dict], out: Path, limit: int = 0) -> None:
    """Adds to `out` the copies that no signals file has yet, or only those of the first `limit` messages."""
    done = recorded(rows, sorted(out.parent.glob("signals_*.jsonl")))
    left = [(r, missing) for r in rows if (missing := set(copies_of(r)) - done[r["id"]].keys())]
    whole = len(rows) - len(left)
    left = left[:limit] if limit else left
    print(f"{whole} messages already recorded, {len(left)} to do", flush=True)
    if not left:
        return
    stopped = out.exists() and not out.read_bytes().endswith(b"\n")  # in the middle of a line
    analyzer = Analyzer()
    reader = Reader() if any(to_read(missing) for _, missing in left) else None
    analyzer.scorer.warm_up()
    t0 = time.time()
    with out.open("a", encoding="utf-8", newline="\n") as f:
        f.write("\n" if stopped else "")
        for n, (row, missing) in enumerate(left, 1):
            entries = []
            for view, span in copies(row, missing, reader):
                entry: Dict[str, object] = {"id": row["id"], "fingerprint": fingerprint(row), "view": view, "read": span is not None}
                if span is not None:
                    v = analyzer.analyze(Observation([span]), AGE)
                    entry["today"] = {"alert": v.rung != "L0", "category": v.top_category, "p": v.p, "theta": v.theta}
                    entry["signals"] = analyzer.signals(Observation([span]))[0]
                    entry["same_words"] = round(difflib.SequenceMatcher(None, norm(span.text), norm(row["text"])).ratio(), 3)
                entries.append(json.dumps(entry) + "\n")
            f.write("".join(entries))
            f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(left)} messages, {time.time() - t0:.0f} s", flush=True)
    print(f"done {len(left)} messages in {time.time() - t0:.0f} s", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speak", action="store_true")
    parser.add_argument("--shard", default="0/1", help="part/parts, counted from 0")
    parser.add_argument("--limit", type=int, default=0, help="only the first N missing messages, to try it out")
    args = parser.parse_args(argv)
    part, parts = (int(x) for x in args.shard.split("/"))
    rows = load()
    if args.speak:
        speak(spoken(rows)[part::parts])
        return
    record(rows[part::parts], OUT / f"signals_{part}.jsonl", args.limit)


if __name__ == "__main__":
    main()
