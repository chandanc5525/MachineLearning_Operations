# Day 30: Demo day

Handbook: Chapter 30

## Format

- 7 minutes demo + 3 minutes Q&A per learner
- Demo from the **live URLs**, not localhost
- Hit `/health` 5 minutes before your slot (free tiers sleep)

## Demo outline (7 minutes)

1. The business problem and who would use this (1 min)
2. Data and the metric you chose, and why (1 min)
3. Models compared, the winner, and its CV score (1.5 min)
4. Live: predict one case in the UI, then explain the result (1.5 min)
5. Live: batch upload, including a row that fails validation (1 min)
6. Architecture: the request flow, the shared schemas, where it runs (1 min)

## Submission checklist

- [ ] GitHub repo link, with a README containing both live links
- [ ] `pytest` green (screenshot or CI badge)
- [ ] `models/*.json` with metrics and library versions
- [ ] No secrets in the repo (`git log -p | grep -i password` comes back clean)
- [ ] One-page write-up: problem, metric, result, limitations, next step

The capstone rubric is in `../../capstone/README.md`.
