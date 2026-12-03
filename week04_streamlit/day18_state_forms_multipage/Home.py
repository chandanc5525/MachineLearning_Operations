"""Day 18 - Session state, forms and a multipage app.

Run:  streamlit run week04_streamlit/day18_state_forms_multipage/Home.py
Files in pages/ become extra pages in the sidebar automatically.
"""
import streamlit as st

st.set_page_config(page_title="Training batch tracker", layout="wide")

# --- A simple access gate using st.secrets -----------------------------------
# Put the password in .streamlit/secrets.toml (see secrets.toml.example).
try:
    expected = st.secrets["app_password"]
except Exception:  # no secrets.toml yet: fall back to a classroom default
    expected = "letmein"
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("Sign in")
    with st.form("login"):
        pwd = st.text_input("Password", type="password")
        if st.form_submit_button("Enter"):
            st.session_state.authenticated = pwd == expected
            if not st.session_state.authenticated:
                st.error("Wrong password")
            st.rerun()
    st.stop()

# --- Session state survives reruns -------------------------------------------
st.title("Training batch tracker")
st.session_state.setdefault("learners", [])
st.session_state.setdefault("clicks", 0)


def add_click():  # a callback runs before the rerun
    st.session_state.clicks += 1


st.button("Count me", on_click=add_click)
st.write("Button pressed", st.session_state.clicks, "times (this survives reruns)")

st.subheader("Add a learner")
with st.form("add_learner", clear_on_submit=True):  # a form reruns only on submit
    c1, c2, c3 = st.columns(3)
    name = c1.text_input("Name")
    track = c2.selectbox("Track", ["Data Science", "ML Engineering", "Backend"])
    score = c3.number_input("Checkpoint score", 0, 100, 70)
    if st.form_submit_button("Add") and name.strip():
        st.session_state.learners.append({"name": name.strip(), "track": track, "score": score})

st.dataframe(st.session_state.learners)
st.caption("Open the pages in the sidebar. They read the same session_state.")
