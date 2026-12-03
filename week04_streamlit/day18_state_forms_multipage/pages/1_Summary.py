import pandas as pd
import streamlit as st

st.title("Batch summary")
if not st.session_state.get("authenticated"):
    st.warning("Please sign in on the Home page first.")
    st.stop()

learners = pd.DataFrame(st.session_state.get("learners", []))
if learners.empty:
    st.info("No learners yet. Add some on the Home page.")
    st.stop()

c1, c2 = st.columns(2)
c1.metric("Learners", len(learners))
c2.metric("Average score", round(learners.score.mean(), 1))
st.bar_chart(learners.groupby("track").score.mean())
