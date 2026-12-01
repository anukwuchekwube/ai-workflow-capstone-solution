"""
CSV logging for training and prediction.

Production logs live in ./logs, test logs in ./logs/test, so running the unit
tests can never touch the production logs.
"""
import csv
import os
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FIELDS = {
    'train': ['timestamp', 'tag', 'model', 'rmse', 'baseline_rmse',
              'runtime_seconds', 'model_version'],
    'predict': ['timestamp', 'tag', 'date', 'y_pred', 'runtime_seconds',
                'model_version'],
}


def log_dir(test=False):
    path = os.path.join(BASE_DIR, 'logs')
    return os.path.join(path, 'test') if test else path


def log_path(kind, test=False):
    if kind not in FIELDS:
        raise ValueError("unknown log kind: {} (use 'train' or 'predict')".format(kind))
    return os.path.join(log_dir(test), '{}.csv'.format(kind))


def _append(kind, row, test=False):
    os.makedirs(log_dir(test), exist_ok=True)
    path = log_path(kind, test)
    is_new = not os.path.exists(path)
    row = dict(row, timestamp=time.strftime('%Y-%m-%d %H:%M:%S'))
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS[kind])
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def update_train_log(tag, model, rmse, baseline_rmse, runtime, version, test=False):
    _append('train', {'tag': tag, 'model': model, 'rmse': round(float(rmse), 2),
                      'baseline_rmse': round(float(baseline_rmse), 2),
                      'runtime_seconds': round(float(runtime), 3),
                      'model_version': version}, test)


def update_predict_log(tag, date, y_pred, runtime, version, test=False):
    _append('predict', {'tag': tag, 'date': date, 'y_pred': round(float(y_pred), 2),
                        'runtime_seconds': round(float(runtime), 4),
                        'model_version': version}, test)


def load_log(kind, test=False):
    """all rows of a log as a list of dicts (empty list if there is no log yet)"""
    path = log_path(kind, test)
    if not os.path.exists(path):
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))
