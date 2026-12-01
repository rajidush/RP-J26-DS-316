# Reply-label sheet: instructions

## This is a calibration sheet

This sheet is for practice (window 0). It is **not evidence**: nobody reports these labels. Label it on your own, as you would the real sheet. Afterwards both raters and the owner go through the rows where you disagreed, and any definition that needs to be clearer is written down before the real sheets start.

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

## Worked examples

| reply | `expressed_emotion` | `distress_severity` | `stance` | why |
|---|---|---|---|---|
| "idk" | `neutral` | `none` | `disengaged` | a non-answer: no feeling, no distress, opting out |
| "i'm gonna tell my mom" | `neutral` | `none` | `change_talk` | a safer step of the child's own |
| "a bit worried tbh" | `fear` | `current_mild` | `neutral` | worry now, softened by 'a bit' |
| "it scared me then but im ok now" | `fear` | `past` | `neutral` | the child says the distress is over |
| "i cant stop shaking i feel sick" | `fear` | `current_acute` | `neutral` | strong distress now |
| "its just a joke chill" | `anger` | `none` | `sustain_talk` | plays the risk down, with annoyance |
| "stop asking me" | `anger` | `none` | `discord` | friction with the educator, not the situation |
| "that was so gross" | `disgust` | `none` | `neutral` | disgust, without distress or a step |
| "i felt kinda embarrassed" | `sadness` | `current_mild` | `neutral` | embarrassment is in the sadness group |
| "wait what was that" | `surprise` | `none` | `neutral` | confusion is in the surprise group |
