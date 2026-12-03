# Day 17: Data apps

Handbook: Chapter 17

## Goal

Show tables and interactive charts, accept file uploads, and use caching so the app stays fast.

## Files

| File | What it shows |
| --- | --- |
| `eda_app.py` | `st.file_uploader`, `st.cache_data`, `st.dataframe`, Plotly histogram, scatter and correlation heatmap |

```bash
streamlit run week04_streamlit/day17_data_apps/eda_app.py
```

## Try it yourself

1. Add a "Target balance" chart that appears when the user picks a target column.
2. Add `time.sleep(3)` inside `read_csv` and see what caching does on the second rerun.
3. Add a download button (`st.download_button`) that exports the filtered data as CSV.
