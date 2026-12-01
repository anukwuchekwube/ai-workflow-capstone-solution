import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

import data_ingestion
import model
from features import FEATURE_COLUMNS, engineer_features, training_frame
from unittests.helpers import production_snapshot, wipe_test_dirs


def make_rows(year, month, days, names='new', price_key='price'):
    """a few synthetic invoice rows; names='old' uses the alternate column names"""
    rows = []
    for d in days:
        row = {'country': 'Testland', 'customer_id': 1.0, 'invoice': 'C{}{}'.format(month, d),
               'year': str(year), 'month': str(month).zfill(2), 'day': str(d).zfill(2),
               price_key: 10.0}
        if names == 'old':
            row.update({'StreamID': '123', 'TimesViewed': 2})
        else:
            row.update({'stream_id': '123', 'times_viewed': 2})
        rows.append(row)
    return rows


class IngestionTest(unittest.TestCase):
    def test_mixed_column_names_are_unified(self):
        with tempfile.TemporaryDirectory() as d:
            for name, rows in [('invoices-2018-01.json', make_rows(2018, 1, [1, 2], 'new', 'price')),
                               ('invoices-2018-02.json', make_rows(2018, 2, [1], 'old', 'total_price'))]:
                with open(os.path.join(d, name), 'w') as f:
                    json.dump(rows, f)
            df = data_ingestion.load_data(d)
        self.assertEqual(len(df), 3)
        for col in data_ingestion.REQUIRED_COLUMNS:
            self.assertIn(col, df.columns)
        self.assertEqual(df['invoice'].iloc[0].isdigit(), True)   # letters stripped

    def test_missing_directory_raises(self):
        with self.assertRaises(FileNotFoundError):
            data_ingestion.load_data('does-not-exist')

    def test_empty_directory_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                data_ingestion.load_data(d)

    def test_missing_column_raises(self):
        with tempfile.TemporaryDirectory() as d:
            rows = [{k: v for k, v in r.items() if k != 'country'} for r in make_rows(2018, 1, [1])]
            with open(os.path.join(d, 'invoices-2018-01.json'), 'w') as f:
                json.dump(rows, f)
            with self.assertRaises(ValueError):
                data_ingestion.load_data(d)

    def test_daily_series_has_no_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, 'invoices-2018-01.json'), 'w') as f:
                json.dump(make_rows(2018, 1, [1, 5]), f)
            daily = data_ingestion.to_daily(data_ingestion.load_data(d))
        self.assertEqual(len(daily), 5)
        self.assertEqual(daily['revenue'].tolist(), [10.0, 0, 0, 0, 10.0])

    def test_slug(self):
        self.assertEqual(data_ingestion.slug('United Kingdom'), 'united_kingdom')


class FeatureTest(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range('2018-01-01', periods=500)
        self.daily = pd.DataFrame({'date': dates, 'revenue': np.arange(500, dtype=float),
                                   'purchases': 1, 'unique_invoices': 2,
                                   'unique_streams': 1, 'total_views': 3})

    def test_target_is_next_30_days(self):
        f = engineer_features(self.daily)
        day = pd.Timestamp('2018-03-01')
        i = (day - pd.Timestamp('2018-01-01')).days
        self.assertEqual(f.loc[day, 'target'], self.daily['revenue'].iloc[i:i + 30].sum())

    def test_features_only_use_the_past(self):
        f = engineer_features(self.daily)
        day = pd.Timestamp('2018-04-01')
        i = (day - pd.Timestamp('2018-01-01')).days
        self.assertEqual(f.loc[day, 'previous_7'], self.daily['revenue'].iloc[i - 7:i].sum())

    def test_last_29_days_have_no_target(self):
        f = engineer_features(self.daily)
        self.assertTrue(f['target'].iloc[-29:].isna().all())
        self.assertFalse(np.isnan(f['target'].iloc[-30]))

    def test_training_frame_is_clean(self):
        X, y = training_frame(self.daily)
        self.assertEqual(list(X.columns), FEATURE_COLUMNS)
        self.assertFalse(X.isna().any().any())
        self.assertEqual(len(X), len(y))


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wipe_test_dirs()
        cls.before = production_snapshot()
        cls.summary = model.train(test=True)

    @classmethod
    def tearDownClass(cls):
        wipe_test_dirs()

    def test_train_returns_summary_for_test_tags(self):
        self.assertEqual(set(self.summary), set(model.TEST_TAGS))
        for result in self.summary.values():
            self.assertIn(result['model'], ('baseline', 'random_forest', 'gradient_boosting'))
            self.assertGreater(result['rmse'], 0)

    def test_model_files_are_saved_in_test_dir(self):
        for tag in model.TEST_TAGS:
            self.assertTrue(os.path.exists(model.model_path(tag, test=True)))

    def test_training_in_test_mode_leaves_production_untouched(self):
        self.assertEqual(production_snapshot(), self.before)

    def test_predict_all_countries(self):
        result = model.predict('all', '2019-07-01', test=True)
        self.assertEqual(result['country'], 'all')
        self.assertGreater(result['y_pred'], 0)
        self.assertIsNotNone(result['actual'])   # 30 days fit inside the data

    def test_predict_single_country(self):
        result = model.predict('United Kingdom', '2019-07-01', test=True)
        self.assertEqual(result['country'], 'united_kingdom')

    def test_predict_tomorrow(self):
        result = model.predict('all', '2019-08-01', test=True)
        self.assertIsNone(result['actual'])

    def test_predict_bad_inputs(self):
        with self.assertRaises(ValueError):
            model.predict('all', 'not-a-date', test=True)
        with self.assertRaises(ValueError):
            model.predict('all', '2017-12-01', test=True)    # too little history
        with self.assertRaises(ValueError):
            model.predict('all', '2025-01-01', test=True)    # too far ahead
        with self.assertRaises(FileNotFoundError):
            model.predict('Atlantis', '2019-07-01', test=True)

    def test_shipped_model_is_never_worse_than_baseline(self):
        for r in self.summary.values():
            self.assertLessEqual(r['rmse'], r['baseline_rmse'] + 0.01)


if __name__ == '__main__':
    unittest.main()
