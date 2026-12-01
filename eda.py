"""Exploratory plots -> ./plots   (run: python eda.py)"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data_ingestion import load_data, to_daily, top_countries

DATA_DIR = os.path.join('data', 'cs-train')
OUT = 'plots'


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load_data(DATA_DIR)
    daily = to_daily(df).set_index('date')

    # 1. daily revenue and its 30-day average
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily.index, daily['revenue'], color='lightsteelblue', label='daily revenue')
    ax.plot(daily.index, daily['revenue'].rolling(30).mean(), color='navy', label='30-day average')
    ax.set(title='Daily revenue, all countries', ylabel='revenue')
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'eda-daily-revenue.png'), dpi=120); plt.close(fig)

    # 2. revenue by top-10 country (the UK dominates, so also show without it)
    top = df.groupby('country')['price'].sum().sort_values(ascending=False)[:10]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    top.plot.barh(ax=axes[0], color='royalblue'); axes[0].invert_yaxis()
    axes[0].set_title('Total revenue, top 10 countries')
    top.iloc[1:].plot.barh(ax=axes[1], color='darkorange'); axes[1].invert_yaxis()
    axes[1].set_title('Same, without the UK')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'eda-revenue-by-country.png'), dpi=120); plt.close(fig)

    # 3. monthly revenue of the five biggest countries other than the UK
    monthly = (df[df['country'].isin(top_countries(df, 6)[1:])]
               .assign(month=lambda d: d['invoice_date'].dt.to_period('M'))
               .pivot_table(index='month', columns='country', values='price', aggfunc='sum'))
    ax = monthly.plot(figsize=(11, 4), marker='o')
    ax.set(title='Monthly revenue, countries ranked 2-6', ylabel='revenue')
    ax.figure.tight_layout(); ax.figure.savefig(os.path.join(OUT, 'eda-monthly-by-country.png'), dpi=120); plt.close(ax.figure)

    # 4. average revenue by weekday
    weekday = daily['revenue'].groupby(daily.index.day_name()).mean().reindex(
        ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
    ax = weekday.plot.bar(figsize=(7, 4), color='slategrey')
    ax.set(title='Average daily revenue by weekday', ylabel='revenue')
    ax.figure.tight_layout(); ax.figure.savefig(os.path.join(OUT, 'eda-weekday.png'), dpi=120); plt.close(ax.figure)
    print('EDA plots written to ./{}'.format(OUT))


if __name__ == '__main__':
    main()
