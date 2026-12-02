# lead-scoring-ml

[![CI](https://github.com/0xHooman/lead-scoring-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/0xHooman/lead-scoring-ml/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?logo=scikitlearn&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Which WhatsApp lead should a salesperson call first?** This project predicts how likely each lead is to convert. It explains every score in plain words, and serves it over an API.

It's modelled on the CRM I build, where 200–300 leads arrive every day and callers can't reach them all. The data is **synthetic**: real customer data never leaves a CRM. The generator reproduces the behaviour that matters (reply speed, engagement, lead source, diminishing returns, interactions), and it plants a data-leakage trap on purpose.

## Results

Held-out test set: the **last 20% of leads in time** (4,000 leads, 28.9% conversion rate).

| Model | ROC-AUC | PR-AUC | Brier ↓ | Lift @ top 10% | Conversions in top 20% |
|---|---|---|---|---|---|
| **Logistic regression (chosen)** | **0.820** | **0.653** | **0.150** | **2.74×** | **46%** |
| Gradient boosting | 0.815 | 0.646 | 0.152 | 2.70× | 46% |
| Gradient boosting + isotonic calibration | 0.817 | 0.642 | 0.152 | 2.65× | 46% |
| *Leakage trap: model on `stage_at_export`* | *1.000* | | | | |

**What this means for a sales team:** working only the top 10% of leads by score finds **2.7 times** as many buyers as working leads at random. The top 20% contains **46% of all conversions**.

### What the model learned

Permutation importance, measured as the drop in ROC-AUC when each feature is shuffled on the test set:

| Feature | AUC drop | Reading |
|---|---|---|
| First-response time | 0.099 | By far the strongest signal: **reply fast** |
| Asked the price | 0.041 | Buying intent |
| Lead source | 0.034 | Referrals and click-to-WhatsApp ads beat bulk imports |
| Messages from the customer | 0.029 | Engagement, with diminishing returns |
| Follow-ups | 0.019 | About 3 help; too many hurt |

### Calibration

A score of "30%" should mean about 30% of those leads convert. Predicted vs actual, by score decile:

| Predicted | 1% | 3% | 8% | 13% | 19% | 27% | 35% | 44% | 57% | 76% |
|---|---|---|---|---|---|---|---|---|---|---|
| **Actual** | 1% | 4% | 8% | 14% | 22% | 29% | 36% | 42% | 55% | 79% |

## Decisions worth noting

1. **A time-based split, not a random one.** The model will score tomorrow's leads, so it's tested on leads that came after everything it trained on. A random split leaks future patterns and flatters the score.
2. **Leakage is caught, not just avoided.** `stage_at_export` is written after the outcome is known (paid leads sit in "payment received"). A model on that column alone scores a "perfect" 1.000. The pipeline bans it, a test asserts it never becomes a feature, and the report shows the trap so the next person doesn't fall into it.
3. **The simple model won, so it ships.** With good features (log-transformed counts, cyclical time of day), the signal is close to additive. Gradient boosting couldn't beat logistic regression, so the pipeline chooses by **Brier score on the future holdout** rather than by sophistication. Logistic regression is also cheaper to run and easier to explain.
4. **Business metrics, not just AUC.** Lift and capture answer "how much time does this save callers?". Calibration answers "can I trust the number?".
5. **Every score comes with reasons.** For each lead, every feature is swapped in turn for its typical value, and the change in probability gives reason codes such as *"replied fast"*, *"asked the price"* or *"weak lead source"*. Those are things a salesperson can act on.
6. **Training and serving share one pipeline.** Feature engineering lives inside the scikit-learn `Pipeline` that gets saved, so the API can't drift from training.

## Use it

```bash
pip install -e ".[dev]"
python -m leadscore.train           # trains, compares, saves artifacts/model.joblib + reports/metrics.json
pytest                              # 13 tests
uvicorn leadscore.api:app --reload  # http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/score -H 'content-type: application/json' -d '{
  "source": "ctwa_ad", "service": "audio_ad", "city_tier": "tier2", "hour": 20, "weekday": 2,
  "first_response_min": 3, "msgs_in": 7, "msgs_out": 9,
  "sent_voice_note": true, "asked_price": true, "demo_viewed": false, "followups": 2
}'
```

```json
{
  "probability": 0.8661,
  "band": "hot",
  "reasons": [
    { "feature": "asked_price", "impact": 0.1721, "reason": "asked the price" },
    { "feature": "first_response_min", "impact": 0.1627, "reason": "replied fast" },
    { "feature": "sent_voice_note", "impact": 0.1164, "reason": "sent a voice note" }
  ]
}
```

## Layout

```
src/leadscore/
  data.py      synthetic leads + the leakage trap + time split
  features.py  ColumnTransformer: one-hot, log1p, cyclical time
  train.py     baseline vs boosting vs calibrated; picks by Brier; writes the report
  metrics.py   ROC/PR-AUC, Brier, lift, capture, calibration table
  explain.py   permutation importance + per-lead reason codes
  api.py       FastAPI /score with validated input
tests/         13 tests: determinism, no leakage, time split, signal, calibration, API
```

## Limits

Synthetic data proves the method, not the numbers. On real CRM data I'd expect lower lift, drift between ad campaigns, and label delay: a lead isn't "lost" until weeks later. Those call for retraining on a schedule and monitoring calibration over time.

## Licence

MIT
