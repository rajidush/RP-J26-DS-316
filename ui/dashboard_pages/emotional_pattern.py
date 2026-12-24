import streamlit as st

from ui import child_selection, emotional_evidence, parent_guidance_view, services, theme

MODEL_UNAVAILABLE = "The emotional wellbeing summary is temporarily unavailable."


def show_model_error():
    services.log_assessment_failure("emotional", "assessment files unavailable")
    st.info(MODEL_UNAVAILABLE)
    st.stop()


sqlite_test = child_selection.sqlite_test_enabled()
if sqlite_test:
    child, source, _ = child_selection.sqlite_test_context()
else:
    child_selection.show_assessment_context("Emotional Pattern")
    st.caption("SYNTHETIC DEMO DATA · These sessions are fictional.")

f1_status = services.function1_status()
if not f1_status["available"]:
    show_model_error()

if not sqlite_test:
    try:
        source = services.child_session_source(demo_only=True)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        services.log_assessment_failure("emotional", "record loading", error)
        st.error("Fictional session records could not be loaded. Please try again later.")
        st.stop()
    if not source["child_ids"]:
        st.info("No fictional session records are available.")
        st.stop()
    child = st.selectbox("Select Child", source["child_ids"], key=child_selection.F1_DEMO_CHILD)

try:
    report, view, period, history = emotional_evidence.parent_report(
        services.sessions_for_child(source, child), child
    )
except services.ModelUnavailableError:
    show_model_error()
except (ImportError, OSError, ValueError, RuntimeError) as error:
    services.log_assessment_failure("emotional", "assessment execution", error)
    st.info("The recorded sessions could not be used to describe an emotional pattern.")
    st.stop()

min_sessions = theme.plural(report["min_sessions"], "session")

with theme.card("emotional-wellbeing", "Your Child's Emotional Wellbeing"):
    st.markdown("#### Current Emotional Pattern")
    st.markdown(f"**{view['label']}**")
    if period[0]:
        st.caption(f"Recorded period {period[0]} to {period[1]}")

    st.markdown("#### Has Anything Changed?")
    st.write(view["temporal"])

    st.markdown("#### What Can You Do?")
    st.write(view["guidance"])

    st.markdown("#### Try Asking")
    st.write(f"“{view['question']}”")


with st.expander("View Emotional History", expanded=False, icon=":material/timeline:"):
    if history:
        st.plotly_chart(theme.recorded_emotion_history_figure(history),
                        config=theme.PLOTLY_CONFIG, width="stretch")
        st.caption("Each point shows the share of a recorded label in a two-week period with enough sessions.")
    else:
        st.write(f"The chart will appear when a two-week period has at least {min_sessions}.")

with st.expander("Why Did the AI Identify This Pattern?", expanded=False,
                 icon=":material/lightbulb:"):
    st.write(parent_guidance_view.emotional_explanation(view))
    st.caption("These observations describe recorded interactions and cannot diagnose your child.")
