# Day 18: State, forms and multipage apps

Handbook: Chapter 18

## Goal

Keep values across reruns with `st.session_state`, batch inputs with forms, react with callbacks, split an app into pages, theme it, and read secrets safely.

## Files

| File | What it shows |
| --- | --- |
| `Home.py` | Password gate with `st.secrets`, a callback counter, a form that appends to session state |
| `pages/1_Summary.py` | A second page reading the same session state |
| `pages/2_Settings.py` | A widget bound to state with `key=`; sign out |
| `.streamlit/config.toml` | Theme colours |
| `.streamlit/secrets.toml.example` | Copy to `secrets.toml` and set `app_password` |

```bash
cd week04_streamlit/day18_state_forms_multipage
streamlit run Home.py
```

Run it from this folder so Streamlit finds `.streamlit/`. Without a secrets file the password is `letmein`.

## Try it yourself

1. Add a "Delete learner" button next to each row.
2. Save the learner list to a CSV on every change, and load it at start-up.
3. Explain why the form stops the app from rerunning on every keystroke.
