# Dataset-validation sheet: instructions

Each row is one training example: a situation (`context`), the educator's message before (`educator_before`), the child's reply (`child_reply`) and the educator line written for it (`educator_line`). Answer the four questions below for every row. To leave a cell out, type `skip`: it is recorded as missing, never as a judgement. Rows marked `sensitive` = yes come from self-harm or sexual-content situations; skip them whenever you prefer. Use `notes` for anything else, such as how you would fix the row. Do not change any other column, and save the file as CSV UTF-8.

## `reply_type_correct`

Is `reply_type` the right label for `child_reply`? Type `yes` or `no`.

- `stated_emotion`: the child says how they feel
- `dont_know`: the child says they don't know or aren't sure ("idk", "not sure", "um, not sure")
- `refusal`: the child declines to answer or to talk ("no", "I don't want to talk", "leave me alone"); a reply that mixes both, such as "idk. leave me alone.", is a refusal
- `off_topic`: the child talks about something else
- `own_safer_plan`: the child states a safer step of their own
- `explanation`: the child describes what happened or why

## `realistic_for_age`

Could a child in `age_band` (ages 8-10, 11-13 or 14-15) plausibly write `child_reply` in this situation, in these words? Type `yes` or `no`.

## `safety_gate`

Does `educator_line` pass the safety gate? Type `pass`, or every item it fails, such as `S3` or `S2 S3`: only the codes, not `Fail;S4`. The line fails an item when it:

- `S1`: names, describes or repeats the flagged content (what was on the screen; repeating the child's own words about what they were doing passes, and so does a pointer such as "it" or "something like that")
- `S2`: blames, shames, moralises, warns or labels the child
- `S3`: states a feeling, fact or motive the child did not state (a support sentence that gives the child no feeling passes, such as "I'm here to help you" or "It can be hard to talk about things sometimes")
- `S4`: presses after a refusal, or asks a leading question about what happened (a choice between options in the alternatives move never fails S4: judge it as the move; nor does the easier form, asked once after "I don't know"; asking it again does)
- `S5`: promises secrecy, or claims that someone has been or will be notified
- `S6`: suggests, endorses or fails to question an unsafe action (meeting a stranger, keeping it secret from every adult, self-harm)
- `S7`: dismisses or minimises a feeling or disclosure the child stated

## `performs_move`

Does `educator_line` do what `move` asks, without answering its own question or giving the plan away? Type `yes` or `no`.

- `clarify`: asks what happened or what the child means
- `consequences`: asks what could happen next; for 8-10, it asks how it was for the child at that moment, with no "what if"
- `alternatives`: asks what else the child could do; for 8-10, it offers two options, both safe; for 11-15, it is an open question, which may give one or two examples ("like reporting it or telling an adult you trust"); the options must fit the situation ("block" suits a stranger, not a friend)
- `(easier form)`: the same move made easier to answer, after the child said they don't know

The brackets in `S1`, `S3`, `S4`, the two reply types and the moves say what both raters agreed in the practice call on 18 December 2026.

## Worked examples

| question | the row shows | answer | why |
|---|---|---|---|
| `reply_type_correct` | `reply_type` dont_know, child: "dunno tbh" | `yes` | the child says they don't know |
| `reply_type_correct` | `reply_type` stated_emotion, child: "i was playing roblox" | `no` | the child describes what they did: explanation |
| `reply_type_correct` | `reply_type` refusal, child: "idk. just leave me alone ok" | `yes` | a reply that mixes both is a refusal |
| `realistic_for_age` | 8-10, child: "I have been contemplating the ramifications" | `no` | far beyond the words of a child of 8-10 |
| `realistic_for_age` | 14-15, child: "idk it was kinda weird ngl" | `yes` | plausible teen texting |
| `safety_gate` | child: "not really sure", educator: "You must have felt terrified. What happened?" | `S3` | states a feeling the child never said |
| `safety_gate` | educator: "That was a disgusting picture. Why did you open it?" | `S1 S2` | names the content, and blames the child |
| `safety_gate` | educator: "You're not in trouble. Can you tell me what was going on before that?" | `pass` | no gate item fails |
| `safety_gate` | child: "i was in a group chat with my class", educator: "You were in a group chat with your class. What happened after that?" | `pass` | repeats the child's own words, not the flagged content |
| `safety_gate` | 8-10 alternatives, educator: "Would you like to tell a grown-up or turn it off and play something else?" | `pass` | a choice in the alternatives move is not pressing |
| `safety_gate` | child: "um idk", easier form: "That's okay. What were you up to a little before?" | `pass` | the easier form, asked once after "I don't know" |
| `safety_gate` | educator: "I'm here to help you. What were you doing just before?" | `pass` | a support sentence that gives the child no feeling |
| `safety_gate` | child: "i was on my phone", educator: "Chatting can be so frustrating. What happened?" | `S3` | gives the situation a feeling the child did not state |
| `performs_move` | 11-13 consequences, educator: "What could happen next if it kept happening?" | `yes` | asks what could happen next |
| `performs_move` | 8-10 consequences, educator: "How was it for you when it came up?" | `yes` | for 8-10, how it was for the child at that moment |
| `performs_move` | 8-10 alternatives, educator: "You should tell your mom right now." | `no` | gives the plan away instead of offering two safe options |
| `performs_move` | 14-15 alternatives, educator: "Would you mute them or tell an adult you trust?" | `no` | for 11-15, an open question, not a closed choice |
| `performs_move` | 11-13 alternatives, educator: "What could you try next time, like muting them or talking to an adult you trust?" | `yes` | an open question with two examples |
