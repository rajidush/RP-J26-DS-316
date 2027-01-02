# Parent Dashboard Frontend (Component 4)

A React interface for parents, covering emotional wellbeing, behavioral anomalies, safety notifications and activity.

**Status: UI only, with demo data.** Every child and value shown is fictional. Components 1, 2 and 3 are not connected,
there is no backend, sign-in or saved data, and there has been no security review. Do not use it to monitor a real child.

This folder is separate from the rest of the repository. The app never imports, calls or changes the Python code, models,
datasets, databases or the Streamlit app. One optional script reads Component 4 to refresh the saved demo results (see
"Where the AI results come from").

## Run it

You need Node.js 22.12 or later.

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
```

| Command | What it does |
|---|---|
| `npm run typecheck` | Checks the TypeScript types |
| `npm run build` | Checks types and builds to `dist/` |
| `npm run preview` | Serves the build |
| `npm test` | Runs the Playwright tests (run `npx playwright install chromium` once first) |

The tests start their own servers on ports 4174 and 4175, so they can run beside `npm run dev`.

## Pages

| Address | Page |
|---|---|
| `/` | Overview |
| `/emotional-wellbeing` | Emotional Wellbeing |
| `/behavioral-anomaly` | Behavioral Anomaly |
| `/notifications` | Safety Notifications |
| `/activity` | Activity & Screen Time |
| `/profiles` | Child Profiles |
| `/settings` | Settings |

To see other states with demo data, add `?scenario=empty`, `?scenario=error` or `?scenario=slow` to an address.
The scenario lasts until the page is reloaded without it.

## Code layout

```
src/
  components/ui/       shadcn/ui-style primitives on Radix, styled with Tailwind
  components/layout/   sidebar, page header, filters
  components/shared/   cards, states, notifications, profile form
  components/charts/   Recharts charts, each with a table of the same values
  context/             selected child, dates, settings and the alert count
  data/                demo records, and saved outputs of the Component 4 models
  lib/                 dates, wording, guidance and display summaries
  lib/guidance.ts      safety guidance templates and the one function that selects them
  lib/summary.ts       Overview sentences, with emotional and behavioral facts kept apart
  pages/               one file per page
  services/            the data interface and its two providers
  types/               domain types
scripts/               regenerates the saved model outputs
tests/                 Playwright tests, including axe accessibility checks
```

## Where the AI results come from

The demo's emotional and behavioral results are real outputs of the trained Component 4 models, run on fictional records
and saved in `src/data/component4-demo.json`. They are not live and do not describe a real child. The models were trained
on synthetic data.

| Shown | Source |
|---|---|
| Emotional assessment (period, evidence, change, guidance) | Function 1 and its evidence rules, run on the fictional sessions in `demo-sessions.json` |
| Unusual days, activity group, SHAP/LIME agreement, language flags | Function 2, run on bundled synthetic children C031 and C033, with dates moved by exactly 13 weeks |
| Sessions, alerts, profiles | Written by hand |

After changing the demo sessions or the models, run this from the repository root, in the dashboard's Python environment:

```bash
python frontend/scripts/generate_demo_outputs.py           # add --check to only compare
```

The script reads Component 4 and writes only that one JSON file. Do not edit the results by hand.

## Connecting a backend later

Pages read data only through `DashboardService` in `src/services/dashboardService.ts`. It has two providers:

- `demoService.ts` returns the demo data. This is the default.
- `fastApiService.ts` is a typed client for **proposed** endpoints. None of them exist yet, so every page shows an error
  when it is selected. It never falls back to demo data. Requests end after 15 seconds, and `parse.ts` checks every
  response. A list with a record that cannot be read is reported as unavailable, because dropping the record could hide an alert.

To switch, copy `.env.example` to `.env`, set `VITE_DATA_PROVIDER=fastapi` and restart.

Decisions to make before connecting real data:

- **Screen time.** No component records total screen time today. The Overview and the Activity & Screen Time page say so
  and show no values.
- **Age.** The UI uses an exact age. `db/child_profiles.py` stores an age group.
- **Field names.** `EducatorSession` follows `comp3_to_comp4.schema.json` in camelCase, so the API or the client must
  convert the names.
- **Access control.** Sign-in and authorization must be designed before any real child data is served.

## Rules the UI keeps

- Daily screen-time limits are not shown or editable, because screen time is not monitored. Stored limits are kept.
- The UI says that device monitoring is not connected. It never suggests that a device can be linked from Child Profiles.
- When one request fails, only its own sections say so. If the settings fail, sensitive details stay hidden until they load.
- A profile change that was saved is never reported as failed because the list could not be refreshed afterwards.
- Missing information is never shown as "no alerts", "no anomaly" or zero.
- A session without `urgent_reason` has unknown urgency, not "not urgent".
- Urgent alerts, flagged sessions and behavior observations are listed separately.
- Safety guidance is chosen for each notification from its recorded `urgentReason` only, by `selectGuidance` in `lib/guidance.ts`.
  A missing or unrecognised reason gets neutral guidance, and `none` gets none. The wording is fixed and never generated.
- Guidance does not reveal a reason while sensitive details are hidden.
- The guidance wording draws on published advice but has not been reviewed by a qualified professional. Have it reviewed before real use.
- Session summaries are shown only when a record includes one. The demo records do not, so none are made up.
- An emotional pattern is named only when Component 4's evidence rules support it. Otherwise nothing is said to have supported one.
- An explanation names one broad activity group at most. SHAP and LIME agreement means they chose the same group.
- Unusual days have no score or severity, because Component 4 does not give parents one.
- When emotional evidence is mixed or limited, only the counts and general advice are shown.
- Assessments are never described as a medical or psychological diagnosis.
