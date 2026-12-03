# Day 16: Streamlit basics

Handbook: Chapter 16

## Goal

Understand Streamlit's rerun model, use text, LaTeX, widgets and layout, and build a first useful app.

## Files

| File | What it shows |
| --- | --- |
| `app.py` | Text, `st.latex`, input widgets, `st.columns`, `st.metric`, `st.tabs`, sidebar |
| `cheat_sheet_app.py` | Lab: pick a model, see its formula with `st.latex` and its one-line idea |

```bash
streamlit run week04_streamlit/day16_streamlit_basics/app.py
streamlit run week04_streamlit/day16_streamlit_basics/cheat_sheet_app.py
```

## Try it yourself

1. Add a "When to use it" and a "Watch out for" line for every model in the cheat sheet.
2. Put a `print("rerun")` at the top of `app.py` and watch the terminal as you move the slider.
3. Add a counter that increases every time you press a button. Why does it reset? (Day 18 has the fix.)
