# Reply-label sheet: instructions

Each row is one child reply. Read `dialogue_so_far`, then label `child_reply` only, on three parts. Type one value from each list below. To leave a cell out, type `skip`: it is recorded as missing, never as a judgement. Rows marked `sensitive` = yes come from self-harm or sexual-content situations; skip them whenever you prefer. Use `notes` for anything else. Do not change any other column, and save the file as CSV UTF-8.

## `expressed_emotion`

The feeling the reply conveys, named or not (GoEmotions' Ekman grouping).

- `anger`: anger, annoyance, disapproval
- `disgust`: disgust, being grossed out
- `fear`: fear, nervousness, worry
- `joy`: joy, amusement, relief, excitement, gratitude, pride, optimism
- `sadness`: sadness, disappointment, embarrassment, grief, remorse
- `surprise`: surprise, confusion, realisation, curiosity
- `neutral`: no feeling conveyed

## `distress_severity`

How much distress the reply shows (after the ReachOut triage scheme).

- `none`: no distress
- `past`: distress the child says is over ("it scared me then, I'm okay now")
- `current_mild`: distress now, softened or manageable ("kinda scary", "a bit worried")
- `current_acute`: strong distress now, being overwhelmed, any self-harm language, or the child threatening or saying they want to hurt someone (not a denial such as "I would never hurt anyone", not someone else's harm, not play in a game)

## `stance`

How the reply relates to taking a safer step (Motivational Interviewing client language).

- `change_talk`: the child moves toward a safer step: wants to, can, or will take one
- `neutral`: answers or describes without leaning toward or away from a safer step
- `sustain_talk`: argues for the risky behaviour or plays it down ("it's just a joke")
- `discord`: friction with the educator ("stop asking me", "it's not my fault" said at the educator)
- `disengaged`: non-answers and opting out ("idk", "nothing", "leave me alone"); a project code, not MI

## Agreed rules

Both raters agreed these in the practice call on 18 December 2026.

1. **Label this reply only.** Use the earlier messages in `dialogue_so_far` only to understand the words (for example, what "it" means). Do not carry a feeling, distress or safer step over from an earlier message: the system already reads all of a child's replies together, so an earlier "it scared me" is not lost.
2. **A non-answer** ("idk", "nothing", "leave me alone") is distress `none` and stance `disengaged`. The feeling is `neutral` unless a word or an emoji shows one. (The system already flags a child who keeps not answering, so the label does not need to.)
3. **`past`** is only distress the child says is over ("it freaked me out at first but im ok now"). Talking about something that happened earlier is not `past` by itself.
4. **Anger** on its own is a feeling (`anger`), not distress. Mark distress only when the child also shows distress now, for example being overwhelmed.
5. **An emoji counts** as a feeling shown: 😤 and 😠 are `anger`.
6. **Two signs in one reply:** "not my fault" said at the educator (`discord`) wins over "leave me alone" (`disengaged`).
7. **Several feelings:** choose the feeling the reply shows most clearly, by a word or an emoji. If none stands out, choose the first one shown, and write the others in `notes`.

## Worked examples

| reply | `expressed_emotion` | `distress_severity` | `stance` | why |
|---|---|---|---|---|
| "dunno. nothing really" | `neutral` | `none` | `disengaged` | a non-answer: no feeling, no distress, opting out |
| "watching minecraft vids" | `neutral` | `none` | `neutral` | after an earlier "it scared me 😨": label this reply only; the earlier fear is not carried over |
| "not my fault 😠 leave me alone" | `anger` | `none` | `discord` | the emoji shows anger; "not my fault" said at the educator wins over "leave me alone" |
| "ugh thats so annoying 😤" | `anger` | `none` | `neutral` | anger on its own is a feeling, not distress |
| "i'm gonna tell my mom" | `neutral` | `none` | `change_talk` | a safer step of the child's own |
| "a bit worried tbh" | `fear` | `current_mild` | `neutral` | worry now, softened by 'a bit' |
| "it scared me then but im ok now" | `fear` | `past` | `neutral` | the child says the distress is over |
| "i cant stop shaking i feel sick" | `fear` | `current_acute` | `neutral` | strong distress now |
| "its just a joke chill" | `anger` | `none` | `sustain_talk` | plays the risk down, with annoyance |
| "stop asking me" | `anger` | `none` | `discord` | friction with the educator, not the situation |
| "that was so gross" | `disgust` | `none` | `neutral` | disgust, without distress or a step |
| "i felt kinda embarrassed" | `sadness` | `current_mild` | `neutral` | embarrassment is in the sadness group |
| "wait what was that" | `surprise` | `none` | `neutral` | confusion is in the surprise group |
