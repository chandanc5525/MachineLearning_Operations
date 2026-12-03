# Capstone: a deployed ML application

## Brief

Pick a prediction problem from your own work area (or one of: churn, loan default, employee attrition, house prices). Then ship it end to end:

1. A model chosen by comparing at least 3 candidates with cross-validation, on the right metric
2. A FastAPI service with typed input and output (Pydantic), authentication and tests
3. A Streamlit app that calls the service, with single and batch prediction
4. Both live on the internet, configured through environment variables and secrets

Use `week06_integration_and_deployment/churn_app/` as the reference implementation. Copy the structure, not the model.

## Timeline

| Day | Milestone |
| --- | --- |
| 15 | Checkpoint 3: model and report (this becomes your capstone model) |
| 20 | Checkpoint 4: Streamlit dashboard for it |
| 25 | Checkpoint 5: API skills in place |
| 27–28 | Your model behind your API, your UI calling it |
| 29 | Deployed |
| 30 | Demo |

## Assessment

To pass: 60/100 overall, 80% attendance, and a capstone that runs at a live URL.

| Component | Weight | When |
| --- | --- | --- |
| Daily labs pushed to GitHub | 15% | Days 1–29 |
| Checkpoint 1: regression and classification report | 8% | Day 5 |
| Checkpoint 2: comparing 6 classifiers | 8% | Day 10 |
| Checkpoint 3: end-to-end ML mini project | 8% | Day 15 |
| Checkpoint 4: multipage Streamlit ML dashboard | 8% | Day 20 |
| Checkpoint 5: FastAPI resource with auth and tests | 8% | Day 25 |
| Capstone | 45% | Day 30 |

## Capstone rubric (45 points)

| Criterion | Points | What we look for |
| --- | --- | --- |
| Problem and data | 5 | A clear business question, and EDA that informs the model |
| Model choice and evaluation | 12 | At least 3 models compared with CV; the right metric; the reasoning for the final pick |
| Understanding | 8 | Can explain the chosen model's maths and failure modes in the Q&A |
| API | 8 | `/predict` validates input, returns a probability, and is covered by tests |
| Streamlit UI | 6 | Usable form validated with the shared Pydantic schema; readable result; clean error messages |
| Deployment | 6 | API and UI both live; no secrets in the code; README with links |
