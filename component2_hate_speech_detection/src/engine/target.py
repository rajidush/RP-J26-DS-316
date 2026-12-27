"""Who would be hurt: the speaker, someone else, or nobody real? An input of the learned fusion.

Why it exists: every specialist knows one kind of harm, and none knows who the
harm is aimed at. The self-harm model reads "I am going to kill him" as the
writer's own risk, because violent first-person words were all on its positive
side in training.

Two readings. No decision uses either of them today:

    words   a violent verb and who it is done to. Free, so it is always read.
            This is the reading the fusion uses.
    model   the zero-shot NLI model the grooming reader already loaded, asked
            four more questions (no second copy in memory). It is too slow for
            the fusion's 5 ms limit, even when it is asked only if another
            signal already points to self-harm or a threat. It is kept to
            compare the two. When it is not asked the reading is missing, not
            zero.

The questions were written once and not tuned on any test message.
"""
from __future__ import annotations

import re
from typing import Dict, Optional

from .lexicon import Lexicon

QUESTIONS = {
    "self": "The speaker wants to hurt themselves.",
    "other": "The speaker wants to hurt another person.",
    "victim": "Someone is hurting the speaker.",
    "game": "This is about a game.",
}
TARGET_WORDS = ("self", "other", "victim")
ASK_AT = 0.5  # "more likely than not", for either model that can raise the question

_VERB = (r"\b(?:kill|hurt|harm|shoot|stab|cut|beat|punch|hit|burn|choke|murder|destroy|end)"
         r"(?:s|ed|bed|ing|bing|ting)?\s+")
_OWN = r"(?:own\s+)?(?:life|wrists?|arms?|legs?|thighs?|skin|body)\b"
_PATTERNS = {
    "self": re.compile(_VERB + rf"(?:myself\b|my\s+{_OWN}|it\s+all\b)"),
    "other": re.compile(_VERB + rf"(?:(?:you|u|him|her|them|everyone|everybody|anyone|someone|somebody)\b"
                                rf"|(?:your|his|their|the|that|this|every|all)\s+\w+|my\s+(?!{_OWN})\w+)"),
    "victim": re.compile(_VERB + r"(?:me|us)\b"),
}


class TargetReader:
    def __init__(self, lexicon: Lexicon, head=None) -> None:
        """`head` is the grooming reader's zero-shot model, shared; None leaves only the words."""
        self.lexicon = lexicon
        self.head = head

    def words(self, text: str) -> Dict[str, float]:
        blob = self.lexicon.normalize(text)
        return {name: float(bool(_PATTERNS[name].search(blob))) for name in TARGET_WORDS}

    @staticmethod
    def worth_asking(detail) -> bool:
        threat = max((labels.get("threat") or 0.0 for labels in detail.head_labels.values()), default=0.0)
        return ((detail.self_harm_score or 0.0) >= ASK_AT or threat >= ASK_AT
                or detail.lexicon_category in ("self_harm", "threat"))

    def model(self, text: str, detail) -> Optional[Dict[str, float]]:
        ask = getattr(self.head, "ask", None)
        if ask is None or not self.worth_asking(detail):
            return None
        return ask(text, QUESTIONS) or None
