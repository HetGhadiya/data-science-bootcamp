# Week 6 - Sequence Models (RNN / LSTM / GRU)

Two sequence problems, each with baselines first:
1. **Forecasting** monthly Airline Passengers (1949-1960): naive, seasonal-naive, LSTM (raw and log + seasonal-difference pipelines), SARIMA.
2. **Text classification** on the SMS Spam Collection: LSTM / GRU / BiLSTM with class-imbalance handling, vs a TF-IDF + logistic regression baseline.

## Contents
| Path | Description |
|---|---|
| `week6_sequence_models.ipynb` | Everything: theory, data prep, baselines, both models, stretch tasks, report |
| `weights/` | Saved models (`lstm_spam.pt`, `spam_vocab.json`, `lstm_forecaster_*.pt`), created by the notebook |
| `outputs/` | Plots and metric tables (CSV), created by the notebook |

## Results (fill in after running)
**Forecasting** (test = last 24 months; same window for every method)

| Method | One-step MAE / RMSE | 24-month recursive MAE / RMSE |
|---|---|---|
| Naive | _fill_ | _fill_ |
| Seasonal naive | _fill_ | _fill_ |
| LSTM (best pipeline) | _fill_ | _fill_ |
| SARIMA (stretch) | _fill_ | _fill_ |

**Spam classifier** (spam class, test set)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| LSTM | _fill_ | _fill_ | _fill_ |
| BiLSTM | _fill_ | _fill_ | _fill_ |
| TF-IDF + LogReg | _fill_ | _fill_ | _fill_ |

![forecast](outputs/forecast_vs_actual.png)
![spam curve](outputs/spam_training_curve.png)

## Did the LSTM beat the baseline? Why?
1. _fill in_
2. _fill in_
3. _fill in_

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook week6_sequence_models.ipynb
```
Models are tiny, so CPU is fine. Set `QUICK_TEST = True` in the first cell for a fast smoke test. The SMS data downloads automatically from UCI; if you are offline, place `SMSSpamCollection` (UCI) or `spam.csv` (Kaggle) in `data/`.
