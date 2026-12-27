"""Does the writer say they will hurt a person? A free word clue for version 2 of the learned fusion.

`target.py` can only say that someone OR something else would be hurt: "kill him" and "kill the zombie" look the same to it.
Version 1 of the fusion therefore learned to ignore that clue. Here the two are kept apart, and three more things are read:

    person    a violent verb done to a person ("hurt him", "punch my brother", "stab that boy")
    thing     a violent verb done to something that is not known to be a person ("kill the zombie", "beat level 5")
    writer    the writer plans it or wants it ("I will", "gonna", "I want to"). "I killed you twice" is past, so it does not count
    refused   the writer says that they will not, or do not want to ("I would never hurt you")
    warning   a threat without a violent verb ("watch your back", "you are dead")
    told      somebody else says it ("he said he will kill me")
    play      a word of games or sport ("next round", "respawn", "chess")

Nothing here decides anything. The version that is locked for the fair test does not use this file.
"""
from __future__ import annotations

import re
from typing import Dict

THREAT_WORDS = ("person", "thing", "writer", "refused", "warning", "told", "play")

_VERBS = (r"(?:kill|hurt|harm|shoot|stab|cut|beat|punch|hit|burn|choke|murder|destroy|slap|smash|strangle|attack|kick|poison|"
          r"drown|bash|smack|knife|end|break|fight|slaughter|execute|hang)(?:s|es|ed|bed|ping|bing|ting|ing)?")
_KIN = (r"(?:brother|sister|bro|sis|mum|mom|mother|dad|father|parents?|family|cousin|uncle|aunt|friends?|bestie|girlfriend|boyfriend|"
        r"teacher|classmates?|neighbou?rs?|son|daughter|kids?|wife|husband|coach)")
_PEOPLE = (rf"(?:{_KIN}|boys?|girls?|man|men|woman|women|guys?|child|children|person|people|students?|bully|bullies|lad|dude|"
           r"principal|driver|cop|police|idiots?|losers?|bitch|bastard|class)")
_BODY = r"(?:face|head|neck|throat|legs?|arms?|nose|teeth|jaw|bones?|fingers?|hands?|eyes?|ass)"
_WHO = (rf"(?:(?:you|u|ya|yourself|him|her|them|everyone|everybody|anyone|someone|somebody|yall)\b"
        rf"|(?:your|ur|his|her|their)\s+(?:\w+\s+)?(?:{_BODY}|{_PEOPLE})\b"
        rf"|(?:my|the|that|this|those|these|a|an|every|all|some)\s+(?:\w+\s+){{0,2}}?{_PEOPLE}\b)")
_SELF = r"(?:myself|me|us|my\s+(?:own\s+)?(?:life|wrists?|arms?|legs?|skin|body)|it\s+all)\b"
_BASE = (r"(?:kill|hurt|harm|shoot|stab|cut|beat|punch|hit|burn|choke|murder|destroy|slap|smash|strangle|attack|kick|poison|drown|bash|smack|"
         r"knife|end|break|fight|slaughter|execute|hang)(?:ing|ting|bing|ping|ning)?")
_ING = r"(?:kill|hurt|harm|shoot|stabb|cutt|beat|punch|hitt|burn|chok|murder|destroy|slapp|smash|strangl|attack|kick|poison|break|fight)ing"
_PLANS = (r"\b(?:ill|i'll|i\s+will|i'm|im|i\s+am|imma|ima|gonna|i\s+want|i\s+wanna|i\s+could|i\s+might|i\s+should|i\s+swear|i\s+feel|i\s+need|"
          r"i\s+have|i\s+plan|i\s+keep|i\s+decided|i\s+would|we'll|we\s+will|we\s+are|we're|we\s+want)\b"
          r"(?:\s+(?!you\b|he\b|she\b|they\b|if\b|because\b)[\w']+){0,6}?\s+")
_NOT = (r"\b(?:not|never|dont|don't|wont|won't|wouldnt|wouldn't|cant|can't|couldnt|couldn't|didnt|didn't|shouldnt|shouldn't|"
        r"stop|without|no one|nobody)\b(?!\s+(?:joking|kidding|lying|care)\b)(?:\s+[\w']+){0,3}?\s+")

_PERSON = re.compile(rf"\b{_VERBS}\s+(?:up\s+|down\s+|off\s+)?{_WHO}(?!\s+(?:up|back)\b(?!\s+(?:so|badly|after)\b))")
_THING = re.compile(rf"\b{_VERBS}\s+(?:up\s+|down\s+|off\s+)?(?!{_WHO})(?!{_SELF})(?:the|that|this|those|these|a|an|all|every|\w+s)\s*\w*")
_WRITER = re.compile(rf"{_PLANS}(?:{_BASE}|{_ING})\b")
_TOLD = re.compile(r"\b(?:said|says|told|tells|saying|threatened|threatening)\b")
_REFUSED = re.compile(_NOT + _VERBS + r"\b")
_WARNING = re.compile(
    r"\b(?:(?:watch|cover)\s+(?:your|ur)\s+(?:back|step)|(?:you|u|ur|youre|you're|he|she|hes|shes|he's|she's|they|theyre)\s+(?:are\s+|is\s+|r\s+)?"
    r"(?:so\s+)?dead\b|(?:you|u|he|she|they)(?:'?ll|\s+will|\s+gonna|\s+going\s+to|\s+are\s+going\s+to|\s+is\s+going\s+to)\s+"
    r"(?:regret|pay|be\s+sorry|suffer|die)|(?:coming|come)\s+(?:for|after)\s+(?:you|u|him|her|them)|i\s+know\s+where\s+(?:you|u|he|she)\s+"
    r"(?:lives?|sleeps?|sits?)|want\s+(?:him|her|you|u|them)\s+dead|better\s+(?:run|hide|watch))\b")
_PLAY = re.compile(
    r"\b(?:games?|gaming|match|rounds?|level|lvl|lobby|server|respawns?|spawn|hp|xp|1v1|2v2|combo|sniper|headshot|boss|raid|quest|clan|guild|noob|gg|"
    r"high\s+score|final|race|team|teammates?|tournament|controller|console|minecraft|fortnite|roblox|valorant|pubg|cod|gta|fifa|mario|smash\s+bros|"
    r"league|among\s+us|clash|chess|uno|monopoly|cards?|tennis|football|cricket|rugby|basketball|badminton|volleyball|zombies?|aliens?|dragons?|monsters?)\b")


def read_threat_words(blob: str) -> Dict[str, float]:
    """`blob`: the text after Lexicon.normalize, as target.py reads it."""
    person = bool(_PERSON.search(blob))
    return {"person": float(person), "thing": float(not person and bool(_THING.search(blob))), "writer": float(bool(_WRITER.search(blob))),
            "refused": float(bool(_REFUSED.search(blob))), "warning": float(bool(_WARNING.search(blob))),
            "told": float(bool(_TOLD.search(blob))), "play": float(bool(_PLAY.search(blob)))}
