# Fully On-Device AI for Detecting Harmful Content and Guiding Children's Digital Safety
**Project code:** J26-DS-316

## Team & component status

| Component | Owner | Status | Folder |
|---|---|---|---|
| 1 - Screen Monitoring | IT23377844 | `component1_screen_monitoring/` |
| 2 - Hate-Speech Detection | IT23209152 | `component2_hate_speech_detection/` |
| 3 - Socratic Educator | IT23155466 | `component3_socratic_educator/` |
| 4 - Behavioral Profiling / XAI | IT23135116 | `component4_profiling_xai/` |



## Run the whole system (this is "the software")

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
python run_demo.py
```

One command, one laptop, no internet required beyond installing the
Python packages once. See `integration/README.md` for what "integrated"
means here and why no server/container setup is needed.

## Run everything's tests

```bash
pytest -v
```

## Shared database (`db/`)

Component outputs are stored through `db/` (SQLAlchemy 2 + Pydantic v2).
Tables link on `session_id`. Only Component 3 is stored so far; see
`db/__init__.py` for how to add Components 1 and 2.

```bash
pip install -r requirements.txt

# Create the tables (default: ./project.db; override with DATABASE_URL,
# e.g. postgresql+psycopg://user:pass@host/dbname)
python -c "from db import init_db; init_db()"

# Load Component 3's exported sessions (C001-C040, with child_id) -- safe to re-run
python scripts/import_comp3_sessions.py

# Run the DB tests (they use a temporary SQLite file, never project.db)
pytest tests -v
```

```python
from db import init_db
from db.comp3 import save_comp3_output, get_escalated_sessions, risk_summary

init_db()
save_comp3_output(record)   # validated against comp3_to_comp4.schema.json
```

`comp3_sessions` also has an optional `child_id` column. It is **not** in the
contract: Component 3's data harness adds it to its exported rows so sessions
can be grouped per child; records without it are still accepted. `init_db()`
adds the column to an existing database automatically (a one-off
`ALTER TABLE`), so an older `project.db` keeps its rows. To start clean
instead, delete `project.db` and re-run the two commands above.

`comp3_sessions` also has `urgent_reason` (ticket 35), optional in the contract:
`none`, `self_harm`, `harm_to_others` or `acute_distress`. `init_db()` adds this
column the same way. A row stored without it, such as every row from before it,
reads back as `None`: its urgency is unknown, not `none`.

## Running the UI

The Parent Dashboard is the Streamlit application for Component 4.

Install the dependencies once with `python -m pip install -r requirements.txt`. Then run these Windows Command Prompt commands:

```cmd
cd /d E:\RP-J26-DS-316
python -m streamlit run ui/app.py --server.address 127.0.0.1
```

- **Emotional Pattern** shows a child's current emotional pattern and recent trend using local Component 3 session records or clearly labeled demo records.
- **Behavioral Anomaly** shows unusual activity, changes from the child's own history, an explanation of the AI assessment, supportive next steps, and independent safety alerts.

### A device's recorded sessions

Component 3 stores each session under the device's `child_id` (the live pipeline uses `device-child-01`).
To show them for a child:

1. On **Child Profiles**, open the child's **Monitoring Records**, choose the device and select
   **Save monitoring records**. The list shows the `child_id`s that have sessions in the database.
2. Select the child in the sidebar (with one active profile, a new browser session selects it).
   **Emotional Pattern** and the **Overview** then use that device's sessions; a pattern needs at
   least 3. Their caption gives the number of sessions and the time of the latest, in the computer's
   local time. **Safety Notifications** lists the device's flagged (escalated) sessions, newest first,
   in two groups: **Urgent Sessions** (urgent reason self harm, harm to others or acute distress; its
   Parent Guidance gives the helplines 1926 and 1333) and **Flagged for Review** (every other flagged
   session; one stored before urgent reasons existed says that its urgency was not recorded). The
   Overview's Safety Alerts card counts them in one line; with no session recorded yet, both say
   "No monitoring sessions have been recorded yet." **Behavioral Anomaly** and **Activity
   Summary** say that daily activity is not connected yet. The dashboard reads the database on each
   rerun: refresh the page to see a new session.

The list puts Component 3's `dialogue_summary` into parent words (`ui/session_alerts.py`); a part it
has no words for is shown as stored. `integration/integration_tests/test_session_alerts_format.py`
runs real Component 3 summaries through it, so it fails if Component 3 changes that format.

A device links to one profile only. The link is kept in the profile database
(`~/.parent-dashboard/child_profiles.db`, or `CHILD_PROFILES_DB_PATH`), never in `project.db`.
Archiving a profile also removes its link, so another profile can take the device; after a
restore, link the device again. Unlinking or archiving a profile never deletes a session.

A device can move from one child's profile to another's, so each page shows a profile only its own
sessions. The profile database keeps every link's period (when it began and ended). A session belongs
to the profile the device was linked to when the session was recorded. A session recorded while the
device was linked to no profile:

- before the device's first link belongs to the first profile linked, so the sessions recorded
  before a parent first links a device are that child's;
- between two links belongs to that profile only if both links are the same profile's (unlinked and
  linked again, or archived, restored and linked again). Between two children's links it is shown to
  neither parent, and it stays stored.

Each time the profile database opens, the periods are matched to the links, because a dashboard
from before the periods changes links without them. A period whose link is gone ends at the earliest
time the records show: when its profile was archived, or when the profile or the device was linked
again. A link made before the periods were kept counts from its link time, with every earlier
session; a handover before it was not recorded (`db/child_profiles.py`, `owned_sessions()`).

The dashboard and the live pipeline both
read `DATABASE_URL` (default `project.db` in the folder they start from), so start both from the
repository root. Give mock runs another `DATABASE_URL`, or they appear as the device's sessions.

Both functions run locally with their saved models. The default session database is `project.db`. PP2 methods and evaluation results are available in the [Function 02 guide](component4_profiling_xai/PP2_FUNCTION02.md) and [optimization report](component4_profiling_xai/PP2_FUNCTION02_OPTIMIZATION.md).

The Emotional Pattern page uses the trained artifacts committed in
`component4_profiling_xai/models/` (about 15 KB), with `scikit-learn==1.6.1`:

- Function 1: `emotional_pattern_kmeans.pkl`, `emotional_pattern_scaler.pkl`,
  `emotional_pattern_metadata.json` (or point `C4_F1_ARTIFACT_DIR` at another folder).

There is no fallback. If a model's files are missing or cannot be loaded
(including a scikit-learn version mismatch), its page shows a red error card
with the reason and the fix, and no result. The sidebar shows
"Function 1 model: loaded / not loaded". A child with fewer than 3 sessions
gets "Not enough data yet" instead of a pattern.

## Git identity (Component 2 / Dilnuka)

Always commit as your GitHub-linked identity so contributions show under **Dilnuka**.
See `docs/git-commit-identity.md`. One-time setup:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_git_identity.ps1
```

## Repo layout

```
├── docs/
│   ├── architecture/            diagrams
│   ├── interface-contracts/     the shared schemas every component is built against
│   ├── git-commit-identity.md   Dilnuka commit/push identity rules
│   └── meeting-notes/
├── component1_screen_monitoring/
├── component2_hate_speech_detection/
├── component3_socratic_educator/
├── component4_profiling_xai/
├── integration/                 wires all 4 together into one runnable program
├── scripts/                     env setup
└── run_demo.py                  <- the single entry point
```

## How each component should be built

1. Work against your own `mock_inputs/` and the shared schema in
   `docs/interface-contracts/` - you should never need another
   component's real code to develop or test your own.
2. Every output your component produces must validate against its
   schema. If you need a new field, add it to the schema first and log
   it in `docs/interface-contracts/CHANGELOG.md` before anyone codes
   against it.
3. Only touch `integration/` once your component is ready to be swapped
   in for its stub.

## Branching

- `main` - protected, always working
- Feature branches per person: `c3/fsm-controller`, `c1/frame-capture`,
  `c2/classifier-v1`, `c4/report-format`, etc.
- Small PRs, one teammate reviews before merge
- Tag `pp1-milestone` the week of the presentation
