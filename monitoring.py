"""
Performance monitoring (run: python monitoring.py)

The production model is trained on cs-train (up to 2019-07-31).  The newer
cs-production data plays the role of "new days arriving".  For every day in
that window whose 30-day outcome is now known, this script compares what the
model predicted with what actually happened, against the naive baseline, and
writes a plot plus a CSV to ./plots.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import model
from data_ingestion import load_data, to_daily
from features import FEATURE_COLUMNS, engineer_features

OUT = 'plots'


def monitor(tag='all', train_dir=None, prod_dir=None):
    train_dir = train_dir or model.DEFAULT_DATA_DIR
    prod_dir = prod_dir or os.path.join(model.BASE_DIR, 'data', 'cs-production')
    bundle = model.load_model(tag)
    train_end = bundle['series']['date'].max()

    df = pd.concat([load_data(train_dir), load_data(prod_dir)], ignore_index=True)
    country = None if tag == 'all' else next(
        c for c in df['country'].unique() if c.strip().lower().replace(' ', '_') == tag)
    f = engineer_features(to_daily(df, country=country))
    f['previous_year'] = f['previous_year'].fillna(0)
    f = f.dropna(subset=FEATURE_COLUMNS + ['target'])

    f['predicted'] = bundle['model'].predict(f[FEATURE_COLUMNS])
    f['baseline'] = f['previous_28'] * 30 / 28
    new = f[f.index > train_end]   # days the model has never seen
    result = {
        'tag': tag, 'days_monitored': len(new),
        'model_rmse': model.rmse(new['target'], new['predicted']),
        'baseline_rmse': model.rmse(new['target'], new['baseline']),
        'model_mae': float(np.mean(np.abs(new['target'] - new['predicted']))),
        'mean_actual': float(new['target'].mean()),
    }
    return f, train_end, result


def main():
    os.makedirs(OUT, exist_ok=True)
    f, train_end, r = monitor('all')
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(f.index, f['target'], color='black', linewidth=2, label='actual 30-day revenue')
    ax.plot(f.index, f['predicted'], color='royalblue', label='model prediction')
    ax.plot(f.index, f['baseline'], color='grey', linestyle='--', label='naive baseline')
    ax.axvspan(train_end, f.index.max(), color='gold', alpha=0.2, label='new data (not trained on)')
    ax.set(title='Monitoring: predicted vs actual 30-day revenue (all countries)', ylabel='30-day revenue')
    ax.text(f.index.min(), ax.get_ylim()[1] * 0.97, 'in-sample (model was trained on this period)',
            va='top', fontsize=8, color='grey')
    ax.legend(loc='upper left')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'monitoring-all.png'), dpi=120); plt.close(fig)

    pd.DataFrame([r]).to_csv(os.path.join(OUT, 'monitoring-summary.csv'), index=False)
    print('days monitored:   {}'.format(r['days_monitored']))
    print('model RMSE:       {:,.0f}'.format(r['model_rmse']))
    print('baseline RMSE:    {:,.0f}'.format(r['baseline_rmse']))
    print('model MAE:        {:,.0f}  (mean actual {:,.0f})'.format(r['model_mae'], r['mean_actual']))


if __name__ == '__main__':
    main()
