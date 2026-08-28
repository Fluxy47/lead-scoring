# Lead Scoring — Handoff Guide

This is the non-technical guide to using the lead scoring model day-to-day. If you're a sales/ops user, read "How to read a score" and "Using the model." If you're an interviewer or engineer picking this up, the whole doc is written for you too — nothing here assumes you've read the notebook.

## What this model does

Every lead gets a **score between 0 and 1**, which is the model's estimate of the probability that lead converts. It does not tell you _why_ a specific lead will or won't convert — it's a prioritization tool, not a lead-by-lead explanation engine. Its job is to answer one question: **if I can only call N leads today, which N should they be?**

## How to read a score

- **Higher score = more likely to convert.** A score of 0.82 means the model estimates an 82% chance this lead converts, based on patterns in historical data — not a guarantee.
- **Don't treat scores as hard cutoffs.** A lead at 0.61 and a lead at 0.58 are not meaningfully different; the model is a ranking tool first, a probability estimate second.
- **Use scores to rank and triage, not to auto-reject.** The model has never seen leads that don't fit the training data's patterns (new lead sources, new campaigns, etc.), so a low score on an unusual lead is a reason to double-check, not to discard it outright.
- **What "good" looks like, from testing:** scoring and calling the top 30% of leads by score captures 63.8% of all conversions — more than double what calling the same number of leads at random would get (2.13x lift). If the team only has capacity to call 42% of incoming leads on a given day, sorting by score and taking the top 42% captures roughly 80% of that day's conversions.
- There is no single "hot lead" threshold baked into the model. The right cutoff depends on how many leads your team can actually call in a day — pick the top X% that matches your daily call capacity, using the ranking above as your reference.

## Using the model

**API** (for integrating into a CRM or internal tool): live at [fluxy477-lead-scoring-api.hf.space/docs](https://fluxy477-lead-scoring-api.hf.space/docs)

- `POST /predict/single` — score one lead, returns a probability
- `POST /predict/batch` — score a list of leads in one request
- `POST /predict/csv` — upload a CSV of leads, get scores back for all of them

**Dashboard** (for a non-technical user who just wants to see scores): the Streamlit app supports batch scoring from a file upload, a single-lead form for one-off checks, and summary charts of your current lead pool's score distribution.

**Required fields:** the model expects the same fields captured at lead intake in the original CRM export (lead source, time on site, occupation, etc. — see the API docs for the full schema and field names). Leads missing most of these fields will still get a score, but it will be less reliable.

## Known limitations (read before trusting this in production)

- **Trained on India-centric data.** 95.8% of the training leads were from one geographic market. If your lead pool looks meaningfully different (different country mix, different lead sources), expect the model to be less reliable until it's retrained on your own data.
- **One field carries minor leakage risk.** `last_notable_activity` has a small, measured chance of encoding information that wouldn't be known at the moment you'd actually want to score a lead (Δ AUC ≈ 0.003 — small, but real).
- **45.6% of leads are missing Asymmetrique engagement scores.** The model assumes these are missing at random and available at intake; if your intake process doesn't reliably collect them, scores may be less accurate for leads missing this data.
- **This is a ranking tool, not a certainty machine.** Test performance is 0.89 ROC-AUC — strong, but it will be wrong on individual leads regularly. Don't let a single low or high score override a rep's judgment on a lead they know something about.

## Retraining cadence

There's no fixed retrain schedule built into the system yet — treat this as a recommendation, not something currently automated:

- **Retrain when your lead sources or funnel change** (new marketing channels, new intake form fields, a new market) — the model was trained on one snapshot of your process and won't adapt on its own.
- **Watch for drift, not just a calendar date.** If the conversion rate among top-scored leads starts drifting noticeably from the ~64%-of-conversions-in-top-30% benchmark above, that's the signal to retrain, not a fixed number of months.
- **At minimum, spot-check quarterly** — pull a sample of scored leads, compare predicted vs. actual outcomes, and confirm the model hasn't quietly degraded.

## Who to contact / where the code lives

Model code, training pipeline, and full technical writeup are in the project repo's `README.md`. This document only covers day-to-day usage — see the README for architecture, metrics, and the leakage audit if you need the technical detail.
