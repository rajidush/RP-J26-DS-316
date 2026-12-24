# Component 1 Output Schema

**File:** `docs/interface-contracts/component1_output_schema.md`  
**Component:** Component 1 — Screen Monitoring  
**Owner:** IT23377844  
**Status:** Implemented — mirrors `comp1_to_comp3.schema.json`  
**Last updated:** 2026-12-01

---

## Overview

Component 1 emits a **TriggerPayload** each time a captured screen frame is
**flagged** by one of its three detectors, which run on the same in-memory
screenshot:

- the fine-tuned **violence** detector (`violence-vit-screen-ft-v2`), which flags at
  P(violent) ≥ 0.5 (blurred) and blocks at ≥ 0.95
- the pretrained **adult (18+) content** detector (`Falconsai/nsfw_image_detection`),
  which flags *and blocks* at P(nsfw) ≥ 0.50 (no blur tier). It is on by default;
  `run_monitor.py --no-adult` turns it off.
- the pretrained **weapon (gun)** detector (RF-DETR Nano, `Subh775/Threat-Detection-RFDETR`,
  gun class only, whole screen only), which flags at gun score ≥ 0.70 and is **only
  ever blurred, never blocked**. It is on by default; `run_monitor.py --no-weapon`
  turns it off. The trigger is violence ≥ 0.5 **OR** gun ≥ 0.70.

If several fire on one frame, **one** payload is sent for the stronger response
(block > blur; on a tie, violence / adult beat weapon, then the higher score). A
`"weapon"` payload therefore means **only** the gun detector fired. The machine-readable contract
is [`comp1_to_comp3.schema.json`](comp1_to_comp3.schema.json); this document
explains it. If the two ever disagree, **the JSON schema wins**.

- A frame that is **not flagged produces no payload** — the schema describes a
  risk trigger and has no "safe" category.
- No raw image, frame buffer, or file path is ever included — only
  classification metadata.
- Every payload is validated with `jsonschema` (Draft 7, `date-time` format
  checked) before it is emitted (`src/component1.py: validate_payload`).

---

## Fields

| Field | Type | Required | Value emitted by Component 1 |
|---|---|---|---|
| `session_id` | string | ✅ | UUID v4, one per incident (a run of consecutive flagged frames); shared by all 4 components for that incident. |
| `timestamp` | string (`date-time`) | ✅ | Frame capture time, UTC ISO 8601, e.g. `2026-10-07T09:13:18.087781+00:00`. |
| `source_component` | const | ✅ | `"component1_screen_monitoring"` |
| `content_type` | enum: `image`, `video_frame`, `on_screen_text` | ✅ | `"image"` (each sample is a screenshot). |
| `risk_category` | enum: `explicit_visual`, `violence`, `self_harm_imagery`, `unknown_flagged` | ✅ | `"violence"` from the violence model **and from the weapon model**; `"explicit_visual"` from the adult content model. |
| `confidence_score` | number, 0–1 | ✅ | The triggering detector's score: P(violent) (≥ `config.THRESHOLD`, 0.5), P(nsfw) (≥ `config.ADULT_BLOCK_THRESHOLD`, 0.50) or the gun score (≥ `config.WEAPON_GUN_THRESHOLD`, 0.70). |
| `context_metadata.app_or_window` | string | — | Not emitted yet. |
| `context_metadata.duration_visible_ms` | integer | — | ms since the incident's first flagged frame (0 on the first payload). |
| `context_metadata.model_version` | string | — | Model that decided, e.g. `"violence-vit-screen-ft-v2"`, `"nsfw_image_detection"` or `"weapon-threat-rfdetr"` (not listed in the schema; extra keys are allowed). |
| `context_metadata.category` | enum: `violence`, `adult_content`, `weapon` | — | Which model triggered. Always emitted since 2026-11-30. `"weapon"` (since 2026-12-19): only the gun detector fired; `risk_category` is still `"violence"` and Function 2 always **blurs** it, whatever the score. |
| `context_metadata.frame_score` | number, 0–1 | — | Only when the overlay is on (`run_monitor.py --respond`): this frame's own score. In that mode `confidence_score` is the score that **triggered the action on screen** (the frame that showed the overlay, or the last blur → block escalation), so later frames of the same incident report the triggering score in `confidence_score` and their own in `frame_score`. Without `--respond` it is not emitted and `confidence_score` is the frame's own score. |

`category` sits inside `context_metadata`, **not** at the top level. Component 3
builds its `TriggerPayload` dataclass with `TriggerPayload(**payload)`, so a new
top-level key would raise a `TypeError` there. `context_metadata` is a free-form
dict, so Component 3 needs no change. Component 3 should keep using
`risk_category` to decide; `category` is extra detail.

---

## Example Payload

```json
{
  "session_id": "3f1c2a8e-5b7d-4e0a-9c61-2d8f4b9e7a10",
  "timestamp": "2026-10-07T09:13:20.112000+00:00",
  "source_component": "component1_screen_monitoring",
  "content_type": "image",
  "risk_category": "violence",
  "confidence_score": 0.93,
  "context_metadata": { "duration_visible_ms": 2000, "model_version": "violence-vit-screen-ft-v2",
                        "category": "violence" }
}
```

Weapon only (the gun detector fired, the violence model did not):

```json
{
  "session_id": "5c1d2e3f-4a5b-4c6d-8e7f-9a0b1c2d3e4f",
  "timestamp": "2026-12-19T10:00:02.000000+00:00",
  "source_component": "component1_screen_monitoring",
  "content_type": "image",
  "risk_category": "violence",
  "confidence_score": 0.91,
  "context_metadata": { "duration_visible_ms": 0, "model_version": "weapon-threat-rfdetr",
                        "category": "weapon" }
}
```

Adult content (the mock in `component1_screen_monitoring/mock_inputs/sample_trigger.json`
has this shape):

```json
{
  "session_id": "8b0e6d52-1f3a-4c7e-9d21-5a6b7c8d9e0f",
  "timestamp": "2026-11-30T09:13:20.112000+00:00",
  "source_component": "component1_screen_monitoring",
  "content_type": "image",
  "risk_category": "explicit_visual",
  "confidence_score": 0.88,
  "context_metadata": { "duration_visible_ms": 0, "model_version": "nsfw_image_detection",
                        "category": "adult_content" }
}
```

---

## Superseded draft (2026-09-29)

The first draft of this document described a different shape — `flagged`,
`category` (incl. `"safe"`, `"hate_speech"`, `"self_harm"`), `confidence`,
`timestamp`, `frame_reference`. That shape was **never part of the agreed
contract** and is not emitted. Mapping, for anyone who used it:

| Old draft field | Now |
|---|---|
| `flagged` | implicit — a payload is only emitted when flagged |
| `category` | `risk_category` (schema enum; no `"safe"`) |
| `confidence` | `confidence_score` |
| `timestamp` | `timestamp` |
| `frame_reference` | dropped — no reference to raw frames leaves Component 1 |

---

## Change Log

| Date | Author | Change |
|---|---|---|
| 2026-09-29 | IT23377844 | Initial draft — defines five output fields. |
| 2026-10-07 | IT23377844 | Rewritten to mirror `comp1_to_comp3.schema.json`; old draft marked superseded. Real payloads now emitted from the fine-tuned detector. No schema change. |
| 2026-12-19 | IT23377844 | Third model: weapon (gun) detector (RF-DETR Nano, whole screen). Trigger = violence ≥ 0.5 OR gun ≥ 0.70; weapon-only payloads keep `risk_category: "violence"`, set `context_metadata.category: "weapon"` (enum value added to the schema) and are always blurred. Top-level fields unchanged. Pending team review. |
| 2026-12-01 | IT23377844 | `--respond` mode: `confidence_score` = score that triggered the action on screen; new optional `context_metadata.frame_score` = the frame's own score. Added to the schema; top-level fields unchanged. |
| 2026-11-30 | IT23377844 | Second model: adult content (`Falconsai/nsfw_image_detection`) → `risk_category: "explicit_visual"`. New optional `context_metadata.category` (`violence` / `adult_content`), added to the schema; top-level fields unchanged. |
