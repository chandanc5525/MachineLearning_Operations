"""Day 16 - Streamlit basics.

Run:  streamlit run week04_streamlit/day16_streamlit_basics/app.py

The one rule to remember: every time a widget changes, Streamlit reruns this
whole file from top to bottom.
"""
import streamlit as st

st.set_page_config(page_title="Streamlit basics", layout="wide")
st.title("Streamlit basics")
st.caption("Change any widget and watch the script rerun from the top.")

# Text, Markdown and LaTeX
st.header("1. Text")
st.markdown("Markdown works: **bold**, *italic*, `code`, and [links](https://streamlit.io).")
st.latex(r"\hat y = w^\top x + b")

# Widgets return values like normal Python variables
st.header("2. Widgets")
name = st.text_input("Your name", value="Learner")
years = st.slider("Years of experience", 0, 30, 3)
track = st.selectbox("Track", ["Data Science", "ML Engineering", "Backend"])
agree = st.checkbox("Show a greeting")
if agree:
    st.success(f"Hello {name}: {years} years in, on the {track} track.")

# Layout
st.header("3. Layout")
col1, col2, col3 = st.columns(3)
col1.metric("Batch size", 24)
col2.metric("Sessions", 30, delta="+5 vs last batch")
col3.metric("Pass rate", "91%", delta="-2%")

tab_a, tab_b = st.tabs(["About reruns", "Sidebar"])
with tab_a:
    st.write("Widgets keep their value between reruns, but ordinary variables do not. Day 18 covers `st.session_state`.")
with tab_b:
    st.write("Anything inside `with st.sidebar:` goes into the left panel.")

with st.sidebar:
    st.header("Sidebar")
    theme_note = st.radio("Pick one", ["Option A", "Option B"])
    st.write("You picked", theme_note)
