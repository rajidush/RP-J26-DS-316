# Step 10: parent-guidance verification baseline

This step changed how parent guidance is chosen (Function 1 and Function 2). It did not
change any model, threshold, feature, SHAP/LIME calculation or reliability gate.

## Which check to use

- **`function01_step09/audit.py` is a historical audit.** It records the Function 1 state at
  the time of step 09 and compares `ui/emotional_evidence.py`, `ui/overview_summary.py` and
  `ui/dashboard_pages/emotional_pattern.py` with the earlier adoption commit
  (`e599b70`). Step 10 intentionally edits `ui/emotional_evidence.py`, so that one comparison
  no longer holds if the old script is re-run. The script and its checks were left exactly as
  they were and are not weakened; its results describe step 09 only.
- **`verify.py` in this folder is the verification baseline for step 10.** It compares the
  working tree with the commit the work started from (`d70f883`).

## What `verify.py` checks

1. Every tracked file under `component4_profiling_xai/src` and `component4_profiling_xai/models`
   (models, scaler, metadata, SHAP/LIME, reliability gates, thresholds) is unchanged.
2. `ui/services.py`, `ui/parent_guidance_view.py`, `ui/overview_summary.py` and
   `ui/dashboard_pages/emotional_pattern.py` are unchanged.
3. The evidence-gate functions inside the two edited modules are source-identical
   (`_original_validation`, `_refine`, `_counts`, `parent_report`, `explanation_text`,
   `temporal_text`, `recent_behavior`).
4. The two intended edits (`ui/emotional_evidence.py`, `ui/legacy_pages/_behavioral_upgrade.py`)
   really differ from the baseline.

Run from the repository root:

    python -m component4_profiling_xai.experiments.parent_guidance_step10.verify

It exits 0 with `"problems": []` when everything holds. `tests/test_parent_guidance_baseline.py`
runs the same check under pytest.
