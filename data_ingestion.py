"""
Data ingestion for the AAVAIL revenue-forecasting capstone.

Reads every monthly JSON file in a directory, unifies the inconsistent column
names, and turns the transaction rows into daily time-series (one for all
countries combined plus one for each of the top-N countries by revenue).
"""
import glob
import os
import re

import pandas as pd

REQUIRED_COLUMNS = ['country', 'customer_id', 'day', 'invoice', 'month',
                    'price', 'stream_id', 'times_viewed', 'year']

# some files use different names for the same field
COLUMN_RENAMES = {'StreamID': 'stream_id',
                  'TimesViewed': 'times_viewed',
                  'total_price': 'price'}


def slug(country):
    """'United Kingdom' -> 'united_kingdom'; 'all' stays 'all'"""
    return re.sub(r'\s+', '_', str(country).strip().lower())


def load_data(data_dir):
    """
    Load all *.json files in data_dir into one transaction DataFrame with a
    clean set of columns and an 'invoice_date' column.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError("data directory does not exist: {}".format(data_dir))
    files = sorted(glob.glob(os.path.join(data_dir, '*.json')))
    if not files:
        raise FileNotFoundError("no .json files found in: {}".format(data_dir))

    frames = []
    for path in files:
        df = pd.read_json(path)
        df = df.rename(columns=COLUMN_RENAMES)
        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError("{} is missing columns: {}".format(
                os.path.basename(path), sorted(missing)))
        frames.append(df[REQUIRED_COLUMNS])

    df = pd.concat(frames, ignore_index=True)
    df['invoice_date'] = pd.to_datetime(dict(year=df['year'].astype(int),
                                             month=df['month'].astype(int),
                                             day=df['day'].astype(int)))
    # some invoice ids contain letters; keep digits only so they match
    df['invoice'] = df['invoice'].astype(str).str.replace(r'\D+', '', regex=True)
    return df.sort_values('invoice_date').reset_index(drop=True)


def to_daily(df, country=None):
    """
    Aggregate transactions to one row per calendar day.  Days without any
    transactions are kept (with zeros) so the series has no gaps.  Every
    series uses the same date range as the full data, so they line up.
    """
    start, end = df['invoice_date'].min(), df['invoice_date'].max()
    sub = df
    if country is not None:
        sub = df[df['country'] == country]
        if sub.empty:
            raise ValueError("country not found: {}".format(country))

    daily = sub.groupby('invoice_date').agg(
        revenue=('price', 'sum'),
        purchases=('invoice', 'size'),
        unique_invoices=('invoice', 'nunique'),
        unique_streams=('stream_id', 'nunique'),
        total_views=('times_viewed', 'sum'))
    daily = daily.reindex(pd.date_range(start, end), fill_value=0)
    daily.index.name = 'date'
    return daily.reset_index()


def top_countries(df, n=10):
    """names of the n countries with the highest total revenue"""
    return df.groupby('country')['price'].sum().sort_values(ascending=False).index[:n].tolist()


def build_series(data_dir, top_n=10):
    """
    Returns a dict {'all': daily_df, 'united_kingdom': daily_df, ...}
    """
    df = load_data(data_dir)
    series = {'all': to_daily(df)}
    for country in top_countries(df, top_n):
        series[slug(country)] = to_daily(df, country=country)
    return series


if __name__ == '__main__':
    import sys
    directory = sys.argv[1] if len(sys.argv) > 1 else os.path.join('data', 'cs-train')
    for name, ts in build_series(directory).items():
        print(name, ts.shape, ts['date'].min().date(), ts['date'].max().date())
