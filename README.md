# Lead Scoring Pipeline

**Lead scoring pipeline that turns raw, leaky CRM data into a live, API-served conversion probability — cutting wasted sales calls by over a third.**

## What this project does

Sales teams calling every inbound lead waste most of their effort on people who were never going to convert. This project takes a raw 9,240-row CRM export (37 messy, partially mislabeled fields) and builds a full pipeline — cleaning, leakage-audited feature engineering, model selection, and hyperparameter tuning — that outputs a conversion probability per lead. The final LightGBM model is deployed as a live FastAPI service with model weights hosted on Hugging Face Hub, plus a Streamlit dashboard for batch scoring and single-lead lookups. It's built to be handed to a sales team, not just benchmarked in a notebook.

## Key result

- **2.13x lift**: leads in the top 30% of model scores capture 63.8% of actual conversions, vs. 30% from random dialing
- **38% fewer calls for the same conversions**: capturing 80% of conversions needs only 42% of leads scored, instead of 80% with no model
- **0.8898 test ROC-AUC** (train ROC-AUC 0.9024, a 0.0135 gap — no meaningful overfitting)

## How it works

- **EDA (phased):** target/missingness analysis → univariate → bivariate vs. target → inter-feature relationships, all done before any preprocessing decisions were locked in
- **Leakage audit:** ran a dedicated audit pass and excluded 3 features that leak post-outcome information
- **Cleaning:** snake_case renaming, Yes/No → Int8, `"Select"` placeholders → NaN, rare categorical levels collapsed into `"Other"`, missingness flags created for MNAR/MAR columns, corrected an inverted ordinal encoding bug in the Asymmetrique index fields
- **Custom sklearn transformers:** `DataCleaner`, `RareCategoryCollapser`, `Winsorizer`, wired into two parallel `ColumnTransformer` pipelines — one for linear models (Yeo-Johnson + scaling), one for tree models (raw numerics)
- **Split:** stratified 80/20 (7,392 train / 1,848 test) to preserve the 38.5% conversion rate on both sides
- **Model selection:** Logistic Regression → Decision Tree → Random Forest → LightGBM (GridSearch) → LightGBM (Optuna), each step benchmarked on the same test set
- **Serving:** final model + preprocessing pipeline pushed to Hugging Face Hub, served through a FastAPI app with single/batch/CSV prediction endpoints, fronted by a Streamlit dashboard (metric cards, Plotly charts, sidebar single-lead form)

## The interesting part

The first full pipeline hit ~0.95 AUC — which was the signal something was wrong, not something to celebrate. A leakage audit traced it to three fields (`tags`, `lead_quality`, `last_activity`) that were effectively recording the outcome of the sales process, not information available at lead intake. Dropping them brought the ceiling down to a more honest ~0.89, which is the number that will actually hold up in production. Separately, the Asymmetrique ordinal scores turned out to have their scale inverted in the raw data (`High` encoded as 1, `Low` as 3) — caught during preprocessing and flipped before it silently taught the model the opposite of the intended signal.

## Results

| Model                         | Test ROC-AUC |
| ----------------------------- | ------------ |
| Logistic Regression           | 0.8528       |
| Decision Tree (depth=8)       | 0.8683       |
| Random Forest                 | 0.8827       |
| LightGBM (GridSearch)         | 0.8864       |
| **LightGBM (Optuna) — final** | **0.8898**   |

**Final model detail (LightGBM, Optuna-tuned, test set):**

| Metric         | Value  |
| -------------- | ------ |
| ROC-AUC        | 0.8898 |
| PR-AUC         | 0.8430 |
| F1             | 0.7649 |
| Train ROC-AUC  | 0.9024 |
| Train/Test gap | 0.0135 |

**Honest limitations:**

- Minor residual temporal leakage risk in `last_notable_activity` (Δ AUC ≈ 0.003 — measured, not just assumed away)
- Asymmetrique scores are 45.6% missing; assumed available at lead intake but not independently verified
- Dataset is 95.8% India-centric — generalization to other markets is untested
- No interaction feature engineering yet; estimated remaining headroom is ~0.91–0.92 AUC

## Tech stack

- **Data / modeling:** Python, pandas, scikit-learn (custom transformers), LightGBM, Optuna
- **Serving:** FastAPI, Hugging Face Hub (model storage)
- **Dashboard:** Streamlit, Plotly
- **Testing:** pytest (19 passing tests)

## Try it live

* **Interactive Dashboard:** [lead-scoring-dashboard.streamlit.app](https://lead-scoring-dashboard.streamlit.app/) — Explore live predictions, adjust parameters, and view score distributions.
* **Scoring API & Swagger Docs:** [fluxy477-lead-scoring-api.hf.space/docs](https://fluxy477-lead-scoring-api.hf.space/docs) — Test endpoints directly (`/predict/single`, `/predict/batch`, or `/predict/csv`).

## Current status & next steps

Modeling and API deployment are done and live. The Streamlit dashboard is built (batch scoring, metric cards, single-lead form) and working locally; next steps are:

1. Deploy the dashboard to Streamlit Community Cloud
2. Write client-facing handoff documentation (how to read a score, retraining cadence, known limitations above)
