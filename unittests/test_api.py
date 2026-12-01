import unittest

import app as api
import logger
from unittests.helpers import production_snapshot, wipe_test_dirs


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wipe_test_dirs()
        cls.before = production_snapshot()
        cls.client = api.app.test_client()
        cls.train_response = cls.client.post('/train', json={'mode': 'test'})

    @classmethod
    def tearDownClass(cls):
        wipe_test_dirs()

    def test_index(self):
        self.assertEqual(self.client.get('/').status_code, 200)

    def test_train_endpoint(self):
        self.assertEqual(self.train_response.status_code, 200)
        self.assertIn('all', self.train_response.get_json()['trained'])

    def test_predict_all_countries(self):
        r = self.client.post('/predict', json={'country': 'all', 'date': '2019-07-01', 'mode': 'test'})
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body['country'], 'all')
        self.assertGreater(body['y_pred'], 0)

    def test_predict_specific_country(self):
        r = self.client.post('/predict', json={'country': 'United Kingdom', 'date': '2019-07-01', 'mode': 'test'})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()['country'], 'united_kingdom')

    def test_predict_defaults_to_all_countries(self):
        r = self.client.post('/predict', json={'date': '2019-07-01', 'mode': 'test'})
        self.assertEqual(r.get_json()['country'], 'all')

    def test_predict_via_query_string(self):
        r = self.client.get('/predict?country=all&date=2019-07-01&mode=test')
        self.assertEqual(r.status_code, 200)

    def test_missing_date_is_400(self):
        r = self.client.post('/predict', json={'country': 'all', 'mode': 'test'})
        self.assertEqual(r.status_code, 400)

    def test_bad_date_is_400(self):
        r = self.client.post('/predict', json={'date': 'tomorrow-ish', 'mode': 'test'})
        self.assertEqual(r.status_code, 400)

    def test_unknown_country_is_404(self):
        r = self.client.post('/predict', json={'country': 'Atlantis', 'date': '2019-07-01', 'mode': 'test'})
        self.assertEqual(r.status_code, 404)

    def test_logs_endpoint(self):
        self.client.post('/predict', json={'date': '2019-07-01', 'mode': 'test'})
        r = self.client.get('/logs/predict?mode=test')
        self.assertEqual(r.status_code, 200)
        self.assertGreaterEqual(len(r.get_json()['rows']), 1)
        r = self.client.get('/logs/train?mode=test')
        self.assertGreaterEqual(len(r.get_json()['rows']), 1)

    def test_unknown_log_kind_is_400(self):
        self.assertEqual(self.client.get('/logs/nonsense').status_code, 400)

    def test_api_test_mode_leaves_production_untouched(self):
        self.client.post('/predict', json={'date': '2019-07-01', 'mode': 'test'})
        self.assertEqual(production_snapshot(), self.before)


if __name__ == '__main__':
    unittest.main()
