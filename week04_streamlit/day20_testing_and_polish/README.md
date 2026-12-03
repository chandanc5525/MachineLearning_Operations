# Day 20: Testing and polish, plus checkpoint 4

Handbook: Chapter 20

## Goal

Test Streamlit apps automatically with `AppTest`, handle errors and slow steps properly, and ship a clean multipage dashboard.

## Files

| File | What it shows |
| --- | --- |
| `test_apps.py` | `AppTest` tests for Days 16, 18 and 19: set widgets, click buttons, check output and session state; a model "sanity" test |

```bash
pytest week04_streamlit/day20_testing_and_polish/test_apps.py
```

## Polish checklist

- `st.spinner` around anything that takes more than a second
- `st.error` with a clear next step, then `st.stop()`, instead of a traceback
- `st.cache_resource` for models and connections, `st.cache_data` for dataframes
- `.streamlit/config.toml` for theme; `secrets.toml` never committed
- Page titles and a consistent layout on every page

## Checkpoint 4 (75 minutes)

Build a multipage dashboard for your checkpoint 3 model with these pages:

1. EDA: the main plots from your report
2. Predict: a form, a probability, and an explanation
3. Model comparison: the CV table from checkpoint 3 as a chart

Include at least 3 `AppTest` tests. All tests must pass.
