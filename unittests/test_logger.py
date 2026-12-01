import unittest

import logger
from unittests.helpers import production_snapshot, wipe_test_dirs


class LoggerTest(unittest.TestCase):
    def setUp(self):
        wipe_test_dirs()
        self.before = production_snapshot()

    def tearDown(self):
        wipe_test_dirs()

    def test_no_log_yet_returns_empty_list(self):
        self.assertEqual(logger.load_log('train', test=True), [])

    def test_train_log_row_is_written(self):
        logger.update_train_log('all', 'random_forest', 100.0, 120.0, 1.5, '1.0', test=True)
        rows = logger.load_log('train', test=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['tag'], 'all')
        self.assertEqual(rows[0]['model'], 'random_forest')
        self.assertEqual(float(rows[0]['rmse']), 100.0)
        self.assertEqual(float(rows[0]['baseline_rmse']), 120.0)

    def test_predict_log_appends_rows(self):
        logger.update_predict_log('all', '2019-01-01', 5000.5, 0.01, '1.0', test=True)
        logger.update_predict_log('germany', '2019-01-02', 700.0, 0.02, '1.0', test=True)
        rows = logger.load_log('predict', test=True)
        self.assertEqual([r['tag'] for r in rows], ['all', 'germany'])
        self.assertEqual(rows[0]['date'], '2019-01-01')

    def test_header_written_only_once(self):
        for _ in range(3):
            logger.update_predict_log('all', '2019-01-01', 1.0, 0.0, '1.0', test=True)
        with open(logger.log_path('predict', test=True)) as f:
            lines = f.read().strip().splitlines()
        self.assertEqual(len(lines), 4)   # header + 3 rows

    def test_unknown_log_kind_raises(self):
        with self.assertRaises(ValueError):
            logger.load_log('nonsense', test=True)

    def test_test_logging_does_not_touch_production_logs(self):
        logger.update_train_log('all', 'random_forest', 1, 1, 1, '1.0', test=True)
        logger.update_predict_log('all', '2019-01-01', 1, 1, '1.0', test=True)
        self.assertEqual(production_snapshot(), self.before)


if __name__ == '__main__':
    unittest.main()
