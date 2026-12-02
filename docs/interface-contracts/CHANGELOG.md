# Interface Contract Changelog

All four component owners must agree here before a schema change is merged.
Log format: `YYYY-MM-DD | schema file | what changed | who proposed | who approved`

---

- 2026-09-23 | comp1_to_comp3.schema.json | Initial version drafted | IT23155466 | Pending team review
- 2026-09-23 | comp2_to_comp3.schema.json | Initial version drafted | IT23155466 | Pending team review
- 2026-09-23 | comp3_to_comp4.schema.json | Initial version drafted | IT23155466 | Pending team review
- 2026-10-07 | comp1_to_comp3.schema.json | Component 1 now emits real schema-valid payloads from the fine-tuned detector; no schema change. | IT23377844 | n/a — no schema change
- 2026-10-11 | comp3_to_comp4.schema.json | Interface gap logged, no schema change: Component 4 Function 1 (`emotional_pattern.py`) also requires `child_id`, which the schema does not carry. For now `integration/comp3_to_comp4.py` validates each record, then adds `child_id` (one device = one child profile; a hardcoded placeholder until a device-config source exists). Function 1 ignores `risk_level` and `dialogue_summary`. Decide as a group: add `child_id` to the schema, or keep it device-side. | IT23155466 | Pending team review (IT23135116)
- 2026-10-11 | comp1_to_comp3, comp2_to_comp3, comp3_to_comp4 .schema.json | No schema change, stricter validation: Component 3's validator now enforces the existing `"format": "date-time"` on `timestamp` (jsonschema had been skipping it; needs `rfc3339-validator`). Inbound triggers from Components 1 and 2 must carry an RFC 3339 timestamp with a UTC offset, e.g. `2026-10-08T16:00:00+00:00`; current producers and mock inputs already do. | IT23155466 | Pending team review (IT23377844, IT23209152, IT23135116)
- 2026-11-30 | comp1_to_comp3.schema.json | Added optional `context_metadata.category` (enum `violence`, `adult_content`): which Component 1 model triggered. Component 1 now also runs an adult content model whose payloads use the existing `risk_category: "explicit_visual"`. Top-level fields unchanged; `category` is not top-level because Component 3 builds `TriggerPayload(**payload)`. Backward compatible: optional, and `context_metadata` already allowed extra keys. | IT23377844 | Pending team review (IT23155466)
- 2026-12-01 | comp1_to_comp3.schema.json | Added optional `context_metadata.frame_score` (number 0–1), sent only when Component 1 runs with the blur/block overlay (`run_monitor.py --respond`). In that mode `confidence_score` is the score that triggered the action on screen, and `frame_score` is the current frame's own score. Top-level fields unchanged; backward compatible (optional, extra `context_metadata` keys already allowed). | IT23377844 | Pending team review (IT23155466)

> Add a new dated row every time a field is added, renamed, or removed. Never silently edit a shared schema — a downstream owner's code will break without warning.
