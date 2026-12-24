# Lead Scoring Pipeline

**Lead scoring pipeline that turns raw, leaky CRM data into a live, API-served conversion probability — cutting the calls needed to reach 80% of conversions roughly in half.**

## Try it live

* **Interactive Dashboard:** [lead-scoring-dashboard.streamlit.app](https://lead-scoring-dashboard.streamlit.app/) — Explore live predictions, adjust parameters, and view score distributions.
* **Scoring API & Swagger Docs:** [fluxy477-lead-scoring-api.hf.space/docs](https://fluxy477-lead-scoring-api.hf.space/docs) — Test endpoints directly (`/predict/single`, `/predict/batch`, or `/predict/csv`).

## What this project does

Sales teams calling every inbound lead waste most of their effort on people who were never going to convert. This project takes a raw 9,240-row CRM export (37 messy, partially mislabeled fields) and builds a full pipeline — cleaning, leakage-audited feature engineering, model selection, and hyperparameter tuning — that outputs a conversion probability per lead. The final LightGBM model is served by the FastAPI app in [`api/`](api/) and deployed on Hugging Face Spaces, plus a Streamlit dashboard for batch scoring and single-lead lookups. It's built to be handed to a sales team, not just benchmarked in a notebook.

## Key result

Measured on the 1,848-lead test split with the model in this repo. Reproduce with `python scripts/evaluate.py`.

- **2.11x lift**: leads in the top 30% of model scores capture 63.2% of actual conversions, vs. 30% from random dialing
- **Half the calls for the same conversions**: capturing 80% of conversions needs only 42% of leads called, instead of 80% with no model
- **0.8857 test ROC-AUC**

## How it works

- **EDA (phased):** target/missingness analysis → univariate → bivariate vs. target → inter-feature relationships, all done before any preprocessing decisions were locked in
- **Leakage audit:** ran a dedicated audit pass and excluded 3 features that leak post-outcome information
- **Cleaning:** snake_case renaming, Yes/No → Int8, `"Select"` placeholders → NaN, rare categorical levels collapsed into `"Other"`, missingness flags created for MNAR/MAR columns, corrected an inverted ordinal encoding bug in the Asymmetrique index fields
- **Custom sklearn transformers:** `DataCleaner`, `RareCategoryCollapser`, `Winsorizer`, wired into two parallel `ColumnTransformer` pipelines — one for linear models (Yeo-Johnson + scaling), one for tree models (raw numerics)
- **Split:** stratified 80/20 (7,392 train / 1,848 test) to preserve the 38.5% conversion rate on both sides
- **Model selection:** Logistic Regression → Decision Tree → Random Forest → LightGBM (GridSearch) → LightGBM (Optuna), each step benchmarked on the same test set
- **Serving:** final model + preprocessing pipeline served through a FastAPI app with single/batch/CSV prediction endpoints, fronted by a Streamlit dashboard (metric cards, Plotly charts, sidebar single-lead form)

## The interesting part

The first full pipeline hit ~0.95 AUC — which was the signal something was wrong, not something to celebrate. A leakage audit traced it to three fields (`tags`, `lead_quality`, `last_activity`) that were effectively recording the outcome of the sales process, not information available at lead intake. Dropping them brought the ceiling down to a more honest ~0.89, which is the number that will actually hold up in production. Separately, the Asymmetrique ordinal scores turned out to have their scale inverted in the raw data (`High` encoded as 1, `Low` as 3) — caught during preprocessing and flipped before it silently taught the model the opposite of the intended signal.

## Results

There are two training runs. The table below is the run saved in the notebook. The model shipped in `models/` comes from an earlier Optuna run and scores slightly lower:

| Metric (test set) | Shipped model | Notebook run |
| ----------------- | ------------- | ------------ |
| ROC-AUC           | 0.8857        | 0.8898       |
| PR-AUC            | 0.8362        | 0.8430       |
| F1                | 0.7666        | 0.7649       |

**Notebook run, by model:**

| Model                         | Test ROC-AUC |
| ----------------------------- | ------------ |
| Logistic Regression           | 0.8528       |
| Decision Tree (depth=8)       | 0.8683       |
| Random Forest                 | 0.8827       |
| LightGBM (GridSearch)         | 0.8864       |
| **LightGBM (Optuna) — final** | **0.8898**   |

**Notebook run, final model (LightGBM, Optuna-tuned):**

| Metric                              | Value  |
| ----------------------------------- | ------ |
| Test ROC-AUC                        | 0.8898 |
| Test PR-AUC                         | 0.8430 |
| Test F1                             | 0.7649 |
| Cross-validated ROC-AUC (train set) | 0.9024 |

**Honest limitations:**

- `last_notable_activity` carried a temporal leakage risk, so it is excluded from the model
- Asymmetrique scores are 45.6% missing; assumed available at lead intake but not independently verified
- Dataset is 95.8% India-centric — generalization to other markets is untested
- No interaction feature engineering yet; estimated remaining headroom is ~0.91–0.92 AUC

## Tech stack

- **Data / modeling:** Python, pandas, scikit-learn (custom transformers), LightGBM, Optuna
- **Serving:** FastAPI, Hugging Face Hub (model storage)
- **Dashboard:** Streamlit, Plotly
- **Testing:** pytest (API endpoints, data cleaning and shipped-model metrics)

## Run it locally

Python 3.11:

```bash
pip install -r requirements-dev.txt
pytest
uvicorn api.main:app --reload
```

Then open http://localhost:8000/docs. To use Docker instead: `docker build -t lead-scoring . && docker run -p 7860:7860 lead-scoring`.

| Path | What it holds |
| ---- | ------------- |
| `Lead Scoring.ipynb` | EDA, leakage audit, training and evaluation |
| `api/` | FastAPI app, request schemas and the custom transformers |
| `models/` | Trained pipeline and decision threshold |
| `scripts/evaluate.py` | Scores the shipped model on the test split |
| `tests/` | pytest suite |

The dashboard lives in [Streamlit-dashboard](https://github.com/Fluxy47/Streamlit-dashboard).

## Current status
Modeling and API deployment are done. See [HANDOFF.md](HANDOFF.md) for how to read a score and when to retrain.
