# AAVAIL 30-day revenue forecast (IBM AI Enterprise Workflow capstone)

Predicts the total revenue for the **30 days starting on a given date**, for all
countries combined or for any of the top-10 countries by revenue.

## Layout

| File | Purpose |
|---|---|
| `data_ingestion.py` | `load_data()` reads the monthly JSON files and unifies the inconsistent column names (`StreamID`/`stream_id`, `TimesViewed`/`times_viewed`, `total_price`/`price`); `build_series()` makes daily time-series |
| `features.py` | look-back features (7/14/28/70-day revenue, same window last year, recent invoices and views) and the 30-day target |
| `model.py` | compares a naive baseline, random forest and gradient boosting with time-series cross-validation; saves the best per series; `predict()` |
| `logger.py` | CSV train/predict logs |
| `app.py` | Flask API: `POST /train`, `POST\|GET /predict`, `GET /logs/<train\|predict>` |
| `eda.py`, `model_comparison.py`, `monitoring.py` | plots written to `plots/` |
| `unittests/`, `run_tests.py` | unit tests for the API, model and logger, run with one command |
| `Dockerfile` | containerised API |

## Setup
The data is in the course starter repo: https://github.com/aavail/ai-workflow-capstone

Put the course data in `data/cs-train/` and `data/cs-production/`, then:

```
pip install -r requirements.txt
python model.py            # train production models (about 1 minute)
python run_tests.py        # all unit tests
python app.py              # API on http://localhost:8080
```

## API examples

```
curl -X POST localhost:8080/predict -H "Content-Type: application/json" \
     -d '{"country": "all", "date": "2019-07-15"}'
curl -X POST localhost:8080/predict -H "Content-Type: application/json" \
     -d '{"country": "United Kingdom", "date": "2019-07-15"}'
curl localhost:8080/logs/predict
```

`date` can be any day from 70 days after the first date in the data up to the day
after the last date (the features use only data before that day). Add
`"mode": "test"` to any request to use the separate test models and logs.

## Docker

```
docker build -t aavail-forecast .
docker run -p 8080:8080 aavail-forecast
```

## Testing and isolation

`python run_tests.py` runs everything. Tests train and predict in **test mode**,
which reads and writes only `models/test/` and `logs/test/`. Each test module
also snapshots the production `models/` and `logs/` files and asserts they are
unchanged afterwards.

## Monitoring

`python monitoring.py` treats `cs-production` as new days arriving. It predicts
each day with the production model, compares with what actually happened, and
reports RMSE against the naive baseline (plot: `plots/monitoring-all.png`).

## Findings

* Revenue is dominated by the UK (about 90% of the total).
* For the all-countries series and for most countries the learned models beat
  the naive baseline in cross-validation. For Norway and Spain the baseline wins
  (the series are small and spiky), so the baseline is the model that ships there.
* On the new production days (not trained on) the all-countries model has an
  RMSE of about 48k against 64k for the baseline, but it under-predicts the
  autumn 2019 surge. With only one earlier year of data, the model cannot learn
  the yearly seasonal peak well; more history would help.
