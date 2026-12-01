"""
Feature engineering for the 30-day revenue forecast.

For a date d the model predicts total revenue over [d, d+29].  Every feature
only uses information from BEFORE d, so a prediction for d can be made on the
morning of d.
"""
import pandas as pd

FEATURE_COLUMNS = ['previous_7', 'previous_14', 'previous_28', 'previous_70',
                   'previous_year', 'recent_invoices', 'recent_views']
MIN_HISTORY_DAYS = 70   # the longest look-back window


def engineer_features(daily):
    """
    daily: DataFrame from data_ingestion.to_daily().
    Returns a DataFrame indexed by date with FEATURE_COLUMNS plus 'target'.
    The target is NaN for the last 29 days (the future is not known yet).
    """
    s = daily.set_index('date')
    revenue = s['revenue']
    f = pd.DataFrame(index=s.index)
    for n in (7, 14, 28, 70):
        f['previous_{}'.format(n)] = revenue.rolling(n).sum().shift(1)
    # the same 30-day window one year earlier: [d-365, d-336]
    f['previous_year'] = revenue.rolling(30).sum().shift(336)
    f['recent_invoices'] = s['unique_invoices'].rolling(30).mean().shift(1)
    f['recent_views'] = s['total_views'].rolling(30).mean().shift(1)
    # revenue over [d, d+29]
    f['target'] = revenue.rolling(30).sum().shift(-29)
    return f


def training_frame(daily):
    """X, y for training: drops rows with too little history or unknown target"""
    f = engineer_features(daily)
    f = f.dropna(subset=['previous_70', 'recent_invoices', 'recent_views', 'target']).copy()
    f['previous_year'] = f['previous_year'].fillna(0)   # no earlier year available
    return f[FEATURE_COLUMNS], f['target']
