import streamlit as st

st.title("Settings")
if not st.session_state.get("authenticated"):
    st.warning("Please sign in on the Home page first.")
    st.stop()

st.session_state.setdefault("pass_mark", 60)
st.slider("Pass mark", 0, 100, key="pass_mark")  # key= binds the widget to session_state
passed = [l for l in st.session_state.get("learners", []) if l["score"] >= st.session_state.pass_mark]
st.write(f"{len(passed)} learner(s) at or above {st.session_state.pass_mark}")

if st.button("Sign out"):
    st.session_state.authenticated = False
    st.rerun()
