# Do the new signals change any decision?

**Question:** I added new signals to the engine for the learned fusion. Did this change what C2 decides today?
**Answer:** No. **0 of 864 decisions changed.**

## How I checked

1. I took the code from before the change (commit `f2eaf62`) and after it (commit `a44844e`).
2. Both versions read the same 288 child-style messages at ages 9, 12 and 15, with the same model files.
3. I compared the response, the category, the score and the urgent mark of every decision. 308 of the 864 decisions were alerts, so the check covers both kinds.

## Files

| File | What it holds |
|---|---|
| [before_f2eaf62.json](before_f2eaf62.json) | 864 decisions before the change |
| [after_a44844e.json](after_a44844e.json) | 864 decisions after the change |
| [result.json](result.json) | The comparison |
| [compare_decisions.py](../../scripts/compare_decisions.py) | The script, with the commands to run it again |

The files hold case numbers and decisions, not the messages.

## Limits

- Typed messages only. The commit message of `e937caf` mentions 1,077 unchanged decisions, which included messages drawn on a screen. That earlier run was not saved, so this folder shows only the 864 I measured again.
- It shows that nothing broke. It does not show that the new signals help.
