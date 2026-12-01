"""
Train and serve the 30-day revenue forecasting models.

One model is trained for the 'all countries' series and for each of the top-10
countries.  For each series three candidates are compared with time-series
cross-validation: a naive baseline, a random forest and gradient boosting.
The best of the three (lowest cross-validated RMSE) is refit on all data and saved.
"""
import os
import time
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

from data_ingestion import build_series, slug
from features import FEATURE_COLUMNS, MIN_HISTORY_DAYS, engineer_features, training_frame
from logger import update_predict_log, update_train_log

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, 'data', 'cs-train')
MODEL_VERSION = '1.0'
TEST_TAGS = ('all', 'united_kingdom')   # the subset trained in test mode


class NaiveBaseline(BaseEstimator, RegressorMixin):
    """Predict that the next 30 days look like the last 28 days (scaled to 30)."""
    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.asarray(X['previous_28']) * 30.0 / 28.0


CANDIDATES = {
    'baseline': NaiveBaseline(),
    'random_forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'gradient_boosting': GradientBoostingRegressor(random_state=42),
}


def model_dir(test=False):
    path = os.path.join(BASE_DIR, 'models')
    return os.path.join(path, 'test') if test else path


def model_path(tag, test=False):
    return os.path.join(model_dir(test), 'model-{}-v{}.joblib'.format(tag, MODEL_VERSION))


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def compare_models(X, y, n_splits=4):
    """
    Cross-validate every candidate.  gap=30 keeps the overlapping 30-day
    targets of the training and validation folds from leaking into each other.
    Returns a DataFrame with one row per model.
    """
    cv = TimeSeriesSplit(n_splits=n_splits, gap=30)
    rows = []
    for name, estimator in CANDIDATES.items():
        scores_rmse, scores_mae = [], []
        for train_idx, val_idx in cv.split(X):
            fitted = clone(estimator).fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = fitted.predict(X.iloc[val_idx])
            scores_rmse.append(rmse(y.iloc[val_idx], pred))
            scores_mae.append(float(mean_absolute_error(y.iloc[val_idx], pred)))
        rows.append({'model': name, 'rmse': float(np.mean(scores_rmse)),
                     'mae': float(np.mean(scores_mae))})
    return pd.DataFrame(rows)


@lru_cache(maxsize=2)
def _cached_series(data_dir):
    return build_series(data_dir)


def train(data_dir=None, test=False):
    """
    Train and save the models.  test=True trains only a small subset and writes
    to the test model/log folders, never to the production ones.
    Returns a dict summarising each trained series.
    """
    data_dir = data_dir or DEFAULT_DATA_DIR
    series = _cached_series(data_dir)
    if test:
        series = {k: v for k, v in series.items() if k in TEST_TAGS}

    os.makedirs(model_dir(test), exist_ok=True)
    summary, comparisons = {}, []
    for tag, daily in series.items():
        start = time.time()
        X, y = training_frame(daily)
        comparison = compare_models(X, y, n_splits=3 if test else 4)
        # the baseline may win on small/spiky series (e.g. Norway); then it is what we ship
        ranked = comparison.sort_values('rmse')
        best_name = ranked.iloc[0]['model']
        best_rmse = float(ranked.iloc[0]['rmse'])
        baseline_rmse = float(comparison.loc[comparison['model'] == 'baseline', 'rmse'].iloc[0])

        final = clone(CANDIDATES[best_name]).fit(X, y)
        joblib.dump({'model': final, 'model_name': best_name, 'tag': tag,
                     'series': daily, 'version': MODEL_VERSION,
                     'rmse': best_rmse, 'baseline_rmse': baseline_rmse},
                    model_path(tag, test))

        runtime = time.time() - start
        update_train_log(tag, best_name, best_rmse, baseline_rmse, runtime,
                         MODEL_VERSION, test=test)
        summary[tag] = {'model': best_name, 'rmse': round(best_rmse, 2),
                        'baseline_rmse': round(baseline_rmse, 2),
                        'runtime_seconds': round(runtime, 2)}
        comparisons.append(comparison.assign(tag=tag))

    pd.concat(comparisons).to_csv(os.path.join(model_dir(test), 'comparison.csv'), index=False)
    return summary


def load_model(tag, test=False):
    path = model_path(tag, test)
    if not os.path.exists(path):
        raise FileNotFoundError("no trained model for '{}' - run train first".format(tag))
    return joblib.load(path)


def predict(country, date, test=False):
    """
    Predict total revenue for the 30 days starting at `date`.
    country: a country name (e.g. 'United Kingdom') or 'all'
    date: 'YYYY-MM-DD'.  Allowed from 70 days after the first date in the data
    up to the day after the last date in the data.
    """
    start = time.time()
    tag = 'all' if country is None else slug(country)
    bundle = load_model(tag, test)

    try:
        target_date = pd.Timestamp(date)
    except (ValueError, TypeError):
        raise ValueError("date must look like YYYY-MM-DD, got: {}".format(date))

    daily = bundle['series']
    first, last = daily['date'].min(), daily['date'].max()
    earliest = first + pd.Timedelta(days=MIN_HISTORY_DAYS)
    latest = last + pd.Timedelta(days=1)
    if not earliest <= target_date <= latest:
        raise ValueError("date must be between {} and {}".format(
            earliest.date(), latest.date()))

    if target_date == latest:   # tomorrow: add an empty row so features can be built
        empty = {c: 0 for c in daily.columns if c != 'date'}
        daily = pd.concat([daily, pd.DataFrame([dict(empty, date=target_date)])],
                          ignore_index=True)

    features = engineer_features(daily)
    row = features.loc[[target_date], FEATURE_COLUMNS].copy()
    row['previous_year'] = row['previous_year'].fillna(0)
    y_pred = float(bundle['model'].predict(row)[0])

    actual = features.loc[target_date, 'target']
    runtime = time.time() - start
    update_predict_log(tag, str(target_date.date()), y_pred, runtime,
                       bundle['version'], test=test)
    return {'country': tag, 'date': str(target_date.date()),
            'y_pred': round(y_pred, 2),
            'actual': None if pd.isna(actual) else round(float(actual), 2),
            'model': bundle['model_name'], 'model_version': bundle['version'],
            'runtime_seconds': round(runtime, 4)}


if __name__ == '__main__':
    import json
    print(json.dumps(train(), indent=2))
