# Machine Learning to Deployed APIs: 6-Week Bootcamp

Thirty sessions, one folder each. Weeks 1–3 teach machine learning one model at a time: intuition, maths, code from scratch, scikit-learn, evaluation. Week 4 builds Streamlit apps, Week 5 builds a FastAPI service, and Week 6 joins them with shared Pydantic schemas and deploys the result.

The companion handbook (PDF) has one chapter per day with the concepts, derivations, use cases and pitfalls. Each day's `README.md` says which chapter it belongs to.

## Setup (once)

```bash
git clone <this repo> && cd ml-fastapi-bootcamp
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .                                       # installs libraries + the shared `bootcamp` package
python week03_boosting_unsupervised_nn/day12_xgboost_lightgbm/01_train_churn_pipeline.py   # model used in weeks 4 and 6
```

Python 3.11 or newer. Run every script from the repo root, e.g.
`python week01_ml_foundations/day02_linear_regression/01_from_scratch.py`. Figures are saved in each day's `outputs/` folder.

To check that everything works on a machine: `python scripts/run_all_lessons.py`.

## Schedule

| Week | Day | Topic | Folder |
| --- | --- | --- | --- |
| 1 | 1 | How machine learning works | `week01_ml_foundations/day01_how_ml_works` |
| 1 | 2 | Linear regression | `week01_ml_foundations/day02_linear_regression` |
| 1 | 3 | Polynomial features and regularisation | `week01_ml_foundations/day03_regularisation` |
| 1 | 4 | Logistic regression | `week01_ml_foundations/day04_logistic_regression` |
| 1 | 5 | Model evaluation · checkpoint 1 | `week01_ml_foundations/day05_model_evaluation` |
| 2 | 6 | K-Nearest Neighbours | `week02_classifiers_and_trees/day06_knn` |
| 2 | 7 | Naive Bayes | `week02_classifiers_and_trees/day07_naive_bayes` |
| 2 | 8 | Support Vector Machines | `week02_classifiers_and_trees/day08_svm` |
| 2 | 9 | Decision trees | `week02_classifiers_and_trees/day09_decision_trees` |
| 2 | 10 | Bagging and random forest · checkpoint 2 | `week02_classifiers_and_trees/day10_random_forest` |
| 3 | 11 | Boosting | `week03_boosting_unsupervised_nn/day11_boosting` |
| 3 | 12 | XGBoost, LightGBM, pipelines, tuning | `week03_boosting_unsupervised_nn/day12_xgboost_lightgbm` |
| 3 | 13 | Clustering | `week03_boosting_unsupervised_nn/day13_clustering` |
| 3 | 14 | PCA | `week03_boosting_unsupervised_nn/day14_pca` |
| 3 | 15 | Neural network basics · checkpoint 3 | `week03_boosting_unsupervised_nn/day15_neural_networks` |
| 4 | 16 | Streamlit basics | `week04_streamlit/day16_streamlit_basics` |
| 4 | 17 | Data apps | `week04_streamlit/day17_data_apps` |
| 4 | 18 | State, forms, multipage | `week04_streamlit/day18_state_forms_multipage` |
| 4 | 19 | ML apps in Streamlit | `week04_streamlit/day19_ml_app` |
| 4 | 20 | Testing and polish · checkpoint 4 | `week04_streamlit/day20_testing_and_polish` |
| 5 | 21 | APIs, HTTP, first app, routing | `week05_fastapi/day21_first_app_and_routing` |
| 5 | 22 | Request bodies, response models, validation | `week05_fastapi/day22_pydantic_and_validation` |
| 5 | 23 | Dependencies, database, errors | `week05_fastapi/day23_database_and_errors` |
| 5 | 24 | Authentication and project structure | `week05_fastapi/day24_auth_and_structure` |
| 5 | 25 | Async, background tasks, testing · checkpoint 5 | `week05_fastapi/day25_async_and_testing` |
| 6 | 26 | Pydantic in depth | `week06_integration_and_deployment/day26_pydantic_in_depth` |
| 6 | 27 | Serving the model with FastAPI | `week06_integration_and_deployment/day27_serving_the_model` |
| 6 | 28 | Streamlit + FastAPI | `week06_integration_and_deployment/day28_streamlit_meets_fastapi` |
| 6 | 29 | Deployment | `week06_integration_and_deployment/day29_deployment` |
| 6 | 30 | Demo day | `week06_integration_and_deployment/day30_demo_day` |

Week 6 code lives in one project, `week06_integration_and_deployment/churn_app/`, which learners copy into their own repository to deploy.

## How each ML day is organised

```
dayNN_topic/
├── README.md            goal, files, exercises
├── 01_from_scratch.py   the model in NumPy, about 30-60 lines
├── 02_sklearn.py        the same model with scikit-learn
├── 03_evaluation.py     metrics and plots for that model
└── outputs/             figures written by the scripts
```

## Shared code

`src/bootcamp/` is installed by `pip install -e .`:

- `bootcamp.data`: the churn, mall-customer and SMS datasets (generated with a fixed seed, so every learner sees the same rows)
- `bootcamp.plots`: consistent figure style; `save(fig, __file__, name)` writes to `outputs/`

## Week 5 and your FastAPI chapters

Week 5 follows the `FastAPI/` chapters of the *FastAPI_BootCamp_For_CorporateProfessionals* repo and builds the same TaskFlow API day by day. Two deliberate differences: passwords use `bcrypt` directly and tokens use `PyJWT` (passlib is unmaintained, and current FastAPI docs use PyJWT), and models use Pydantic v2 `ConfigDict` instead of `class Config`.
