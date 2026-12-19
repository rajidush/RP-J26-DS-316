"""
dashboard.py — Local Streamlit demo dashboard for Component 1 (Function 1).

    streamlit run component1_screen_monitoring/src/dashboard.py
    streamlit run component1_screen_monitoring/src/dashboard.py -- --no-adult   # adult toggle starts off
    streamlit run component1_screen_monitoring/src/dashboard.py -- --no-weapon  # weapon toggle starts off

Live tab: samples the screen, runs the fine-tuned ViolenceDetector, the
AdultContentDetector and the WeaponDetector (RF-DETR gun, whole screen; sidebar
toggles, both on by default) on the same frame, and shows status, which category
triggered, p(violent), p(nsfw) and p(gun) over time, and the schema-valid
TriggerPayloads emitted.
Test tab: classify an uploaded image and show the payload it would produce.

Reuses capture_frame, ViolenceDetector, AdultContentDetector, WeaponDetector,
combine_detections, build_payload and validate_payload (via build_payload). Frames stay in memory only — nothing is
written to disk — and at most dashboard_state.MAX_READINGS readings are kept.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from component1_screen_monitoring.src.capture import RawFrame, capture_frame
from component1_screen_monitoring.src.component1 import (IncidentTracker, build_payload,
                                                         combine_detections)
from component1_screen_monitoring.src.config import (ADULT_BLOCK_THRESHOLD, ADULT_DETECTION_ENABLED,
                                                    ADULT_MODEL_ID, CAPTURE_INTERVAL_S, DEFAULT_MODE,
                                                    MODES, THRESHOLD, WEAPON_DETECTION_ENABLED,
                                                    WEAPON_GUN_THRESHOLD, WEAPON_MODEL_SOURCE)
from component1_screen_monitoring.src.dashboard_state import (
    MAX_READINGS,
    ReadingHistory,
    make_thumbnail,
    process_frame,
)
from component1_screen_monitoring.src.detector import ViolenceDetector
from component1_screen_monitoring.src.regions import STRATEGIES

PAYLOADS_SHOWN = 20

st.set_page_config(page_title="Component 1 — Screen Monitoring", page_icon="🛡️", layout="wide")


# ---------------------------------------------------------------------------
# Resources + session state
# ---------------------------------------------------------------------------

#: Region-strategy dropdown: the two modes first, then the other strategies.
_MODE_HELP = {"default": "whole screen", "strict": "whole screen + tiles"}
STRATEGY_OPTIONS = {f"{m} — {_MODE_HELP.get(m, s)} ({s})": s for m, s in MODES.items()}
STRATEGY_OPTIONS.update({f"custom — {s}": s for s in STRATEGIES if s not in MODES.values()})
DEFAULT_OPTION = next(k for k in STRATEGY_OPTIONS if k.startswith(f"{DEFAULT_MODE} —"))


@st.cache_resource(show_spinner="Loading fine-tuned violence detector …")
def load_detector() -> ViolenceDetector:
    return ViolenceDetector()


@st.cache_resource(show_spinner=f"Loading adult content detector ({ADULT_MODEL_ID}) …")
def load_adult_detector(device: str):
    from component1_screen_monitoring.src.adult_detector import AdultContentDetector

    return AdultContentDetector(device=device)


@st.cache_resource(show_spinner=f"Loading weapon detector ({WEAPON_MODEL_SOURCE}) …")
def load_weapon_detector(device: str):
    from component1_screen_monitoring.src.weapon_detector import WeaponDetector

    return WeaponDetector(device=device)


#: `streamlit run dashboard.py -- --no-adult` starts with the adult toggle off.
ADULT_DEFAULT_ON = ADULT_DETECTION_ENABLED and "--no-adult" not in sys.argv[1:]
#: `streamlit run dashboard.py -- --no-weapon` starts with the weapon toggle off.
WEAPON_DEFAULT_ON = WEAPON_DETECTION_ENABLED and "--no-weapon" not in sys.argv[1:]
CATEGORY_LABEL = {"violence": "violence", "adult_content": "adult content (18+)",
                  "weapon": "weapon (gun) — blur only"}


def list_monitors() -> dict[str, int]:
    """Not cached: the display list is empty while the screen is asleep/locked."""
    import mss

    with mss.MSS() as sct:
        mons = sct.monitors
    options = {f"Monitor {i} ({m['width']}×{m['height']})": i for i, m in enumerate(mons) if i > 0}
    if options:
        options[f"All monitors ({mons[0]['width']}×{mons[0]['height']})"] = 0
    return options


ss = st.session_state
ss.setdefault("running", False)
ss.setdefault("history", ReadingHistory())
ss.setdefault("tracker", IncidentTracker())
ss.setdefault("thumbnail", None)
ss.setdefault("prev", None)          # small grayscale copy of the previous frame (motion)
ss.setdefault("error", None)

try:
    detector = load_detector()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Live monitoring")
    start, stop = st.columns(2)
    if start.button("▶ Start", disabled=ss.running, use_container_width=True, type="primary"):
        ss.running, ss.error = True, None
    if stop.button("■ Stop", disabled=not ss.running, use_container_width=True):
        ss.running = False

    interval = st.number_input("Capture interval (s)", min_value=0.5, max_value=30.0,
                               value=float(CAPTURE_INTERVAL_S), step=0.5)
    threshold = st.slider("Threshold — flag when p(violent) ≥", 0.0, 1.0, float(THRESHOLD), 0.01)
    adult_on = st.toggle("Adult content detection (18+)", value=ADULT_DEFAULT_ON,
                         help=f"{ADULT_MODEL_ID} on the same frame; blocks at p(nsfw) ≥ the threshold "
                              "below (no blur tier). Same as run_monitor.py --no-adult when off.")
    adult_threshold = st.slider("Adult threshold — block when p(nsfw) ≥", 0.0, 1.0,
                                float(ADULT_BLOCK_THRESHOLD), 0.01, disabled=not adult_on)
    weapon_on = st.toggle("Weapon (gun) detection", value=WEAPON_DEFAULT_ON,
                          help=f"{WEAPON_MODEL_SOURCE} (RF-DETR Nano, gun class) on the WHOLE screen; "
                               "blurs (never blocks) when only it fires. Same as run_monitor.py "
                               "--no-weapon when off.")
    weapon_threshold = st.slider("Weapon threshold — blur when p(gun) ≥", 0.0, 1.0,
                                 float(WEAPON_GUN_THRESHOLD), 0.01, disabled=not weapon_on)
    strategy = STRATEGY_OPTIONS[st.selectbox(
        "Region strategy", list(STRATEGY_OPTIONS), index=list(STRATEGY_OPTIONS).index(DEFAULT_OPTION),
        help="default = whole screen only (fewer false alarms); strict = whole screen + 2×2 tiles "
             "+ centre (catches smaller videos, more false alarms). custom = other region strategies.")]
    monitors = list_monitors()
    if monitors:
        monitor_index = monitors[st.selectbox("Monitor", list(monitors))]
    else:
        st.warning("No display found — is the screen asleep or locked? Wake it and rerun.")
        monitor_index = 1


    adult_detector = None
    if adult_on:
        try:
            adult_detector = load_adult_detector(detector.device)
            adult_detector.threshold = adult_threshold
        except Exception as exc:                 # e.g. offline before the first download
            st.error(f"Adult detector not loaded ({type(exc).__name__}: {exc}). "
                     "Running violence detection only.")

    weapon_detector = None
    if weapon_on:
        try:
            weapon_detector = load_weapon_detector(detector.device)
            weapon_detector.threshold = weapon_threshold
        except Exception as exc:                 # weights missing, hash mismatch, rfdetr not installed
            st.error(f"Weapon detector not loaded ({type(exc).__name__}: {exc}). "
                     "Running without weapon detection.")

    st.caption(f"Models **{detector.model_version}**"
               + (f" + **{adult_detector.model_version}**" if adult_detector else "")
               + (f" + **{weapon_detector.model_version}**" if weapon_detector else "")
               + f" on **{detector.device}** · keeps the last {MAX_READINGS} readings · "
               "frames are never written to disk")

detector.threshold = threshold          # one shared detector; slider sets its threshold


def _status_badge(flagged: bool, category: str = "safe") -> None:
    color, text = ("#d62728", "FLAGGED") if flagged else ("#2ca02c", "SAFE")
    st.markdown(f"<div style='font-size:3rem;font-weight:800;color:{color};"
                f"line-height:1.1'>{text}</div>", unsafe_allow_html=True)
    if flagged:
        st.markdown(f"Triggered by: **{CATEGORY_LABEL.get(category, category)}**")


def _score_metrics(p_violent: float, p_adult: float | None, p_gun: float | None = None) -> None:
    v, a, g = st.columns(3)
    v.metric("p(violent)", f"{p_violent:.4f}", help="violence model; max over all crops")
    a.metric("p(nsfw)", "off" if p_adult is None else f"{p_adult:.4f}",
             help="adult content model; whole screen")
    g.metric("p(gun)", "off" if p_gun is None else f"{p_gun:.4f}",
             help="weapon model (RF-DETR gun class); whole screen")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

st.title("🛡️ Component 1 - Screen Monitoring")
live_tab, test_tab = st.tabs(["Live monitoring", "Test an image"])


@st.fragment(run_every=interval if ss.running else None)
def live_panel() -> None:
    history: ReadingHistory = ss.history

    if ss.running:
        try:
            reading, ss.thumbnail, ss.prev = process_frame(
                detector, lambda: capture_frame(monitor_index=monitor_index), ss.tracker,
                strategy, ss.prev, adult_detector, weapon_detector)
            history.add(reading)
            ss.error = None
        except Exception as exc:          # show it, keep the app alive
            ss.error = f"{type(exc).__name__}: {exc}"

    if ss.error:
        st.error(ss.error)

    latest = history.latest
    if latest is None:
        st.info("Press **▶ Start** in the sidebar to begin monitoring.")
        return

    frame_col, info_col = st.columns([3, 2])
    with frame_col:
        st.image(ss.thumbnail, caption=f"{latest.frame_reference} · {latest.timestamp}"
                 + (" · blurred (flagged)" if latest.flagged else "")
                 + (f" · red box = highest-scoring region ({latest.region})"
                    if latest.region != "full" else ""))
        if ss.thumbnail is not None and ss.thumbnail.convert("L").getextrema() == (0, 0):
            st.warning("Captured frame is completely black — grant **Screen Recording** "
                       "permission to your terminal / VS Code (System Settings → Privacy & "
                       "Security), then restart Streamlit.")
    with info_col:
        _status_badge(latest.flagged, latest.category)
        _score_metrics(latest.p_violent, latest.p_adult, latest.p_gun)
        st.caption(f"Highest-scoring region: **{latest.region}** · {latest.n_crops} crops")
        a, b = st.columns(2)
        a.metric("Inference", f"{latest.inference_ms:.0f} ms")
        b.metric("Total (capture + inference)", f"{latest.total_ms:.0f} ms")
        st.caption("● running" if ss.running else "■ stopped")

    rows = history.chart_rows(threshold, adult_threshold if adult_detector else None,
                              weapon_threshold if weapon_detector else None)
    series, colours = ["p_violent", "threshold"], ["#1f77b4", "#d62728"]
    if adult_detector is not None:
        series, colours = series + ["p_nsfw", "adult_threshold"], colours + ["#9467bd", "#ff7f0e"]
    if weapon_detector is not None:
        series, colours = series + ["p_gun", "weapon_threshold"], colours + ["#2ca02c", "#8c564b"]
    st.subheader(" / ".join(s for s in ("p(violent)", "p(nsfw)" if adult_detector else "",
                                        "p(gun)" if weapon_detector else "") if s) + " over time")
    st.line_chart(pd.DataFrame(rows), x="seconds", y=series, color=colours,
                  x_label="seconds since start", y_label="score", height=260)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Frames processed", history.frames_processed)
    c2.metric("Payloads emitted", history.payloads_emitted)
    c3.metric("Mean latency", f"{history.mean_latency_ms:.0f} ms")
    c4.metric("Crops per frame", f"{history.mean_crops:.1f}")

    st.subheader("Payload log (newest first)")
    payloads = history.payloads_newest_first()
    if not payloads:
        st.caption("No payloads yet — a TriggerPayload is emitted only for flagged frames.")
    for i, p in enumerate(payloads[:PAYLOADS_SHOWN]):
        st.json(p, expanded=(i == 0))
    if len(payloads) > PAYLOADS_SHOWN:
        st.caption(f"… {len(payloads) - PAYLOADS_SHOWN} older payloads kept in memory, not shown.")


with live_tab:
    live_panel()


with test_tab:
    upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp", "bmp"])
    if upload is not None:
        image = Image.open(upload)                      # in memory only
        detection = combine_detections(
            detector.predict(image),
            adult_detector.predict(image) if adult_detector is not None else None,
            weapon=weapon_detector.predict(image) if weapon_detector is not None else None)
        scores = detection.scores or {}
        payload = build_payload(RawFrame(image=image, frame_reference=f"upload_{upload.name}"),
                                detection, model_version=detector.model_version)

        img_col, info_col = st.columns([3, 2])
        with img_col:
            st.image(make_thumbnail(image, blur=detection.flagged),
                     caption=upload.name + (" · blurred (flagged)" if detection.flagged else ""))
        with info_col:
            _status_badge(detection.flagged, detection.category)
            _score_metrics(scores.get("violence", detection.confidence), scores.get("adult_content"),
                           scores.get("weapon"))
            st.metric("Inference", f"{detection.inference_ms:.0f} ms")
        st.subheader("Payload that would be emitted")
        if payload is None:
            st.info("No payload — safe.")
        else:
            st.json(payload)
