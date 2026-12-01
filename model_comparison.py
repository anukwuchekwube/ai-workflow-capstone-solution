"""
Compare the learned models with the naive baseline (run: python model_comparison.py)
Needs ./models/comparison.csv from a production training run (python model.py).
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone

import model
from data_ingestion import build_series
from features import training_frame

OUT = 'plots'


def main():
    os.makedirs(OUT, exist_ok=True)

    # 1. cross-validated RMSE of all three candidates for every series
    table = pd.read_csv(os.path.join(model.model_dir(), 'comparison.csv'))
    pivot = table.pivot(index='tag', columns='model', values='rmse')
    pivot = pivot.loc[pivot['baseline'].sort_values(ascending=False).index]
    ax = pivot[['baseline', 'random_forest', 'gradient_boosting']].plot.bar(
        figsize=(11, 4.5), color=['lightgrey', 'royalblue', 'darkorange'])
    ax.set(title='Cross-validated RMSE by model (lower is better)', ylabel='RMSE', xlabel='')
    ax.figure.tight_layout(); ax.figure.savefig(os.path.join(OUT, 'model-comparison-rmse.png'), dpi=120)
    plt.close(ax.figure)
    print(pivot.round(0).to_string())

    # 2. hold-out forecast for all countries: last 90 usable days, actual vs models vs baseline
    daily = build_series(model.DEFAULT_DATA_DIR)['all']
    X, y = training_frame(daily)
    split = len(X) - 90
    gap = 30   # keep overlapping target windows apart
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(y.index[split:], y.iloc[split:], color='black', linewidth=2, label='actual')
    styles = {'baseline': ('grey', '--'), 'random_forest': ('royalblue', '-'),
              'gradient_boosting': ('darkorange', '-')}
    for name, estimator in model.CANDIDATES.items():
        fitted = clone(estimator).fit(X.iloc[:split - gap], y.iloc[:split - gap])
        pred = fitted.predict(X.iloc[split:])
        color, ls = styles[name]
        ax.plot(y.index[split:], pred, color=color, linestyle=ls,
                label='{} (RMSE {:,.0f})'.format(name, model.rmse(y.iloc[split:], pred)))
    ax.set(title='Hold-out: next-30-day revenue, all countries', ylabel='30-day revenue')
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'model-vs-baseline-holdout.png'), dpi=120)
    plt.close(fig)
    print('plots written to ./{}'.format(OUT))


if __name__ == '__main__':
    main()
