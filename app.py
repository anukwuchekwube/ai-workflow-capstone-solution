"""
Flask API:  POST /train   POST|GET /predict   GET /logs/<train|predict>
Add "mode": "test" (JSON body or ?mode=test) to use the test models and logs.
"""
import pandas as pd
from flask import Flask, jsonify, request

import logger
import model

app = Flask(__name__)


def _payload():
    data = request.get_json(silent=True) or {}
    data.update(request.args.to_dict())
    return data


def _is_test(data):
    return str(data.get('mode', '')).lower() == 'test'


@app.route('/')
def index():
    return jsonify({'service': 'AAVAIL 30-day revenue forecast',
                    'endpoints': ['POST /train', 'POST /predict', 'GET /logs/<train|predict>']})


@app.route('/train', methods=['POST'])
def train():
    data = _payload()
    try:
        summary = model.train(test=_is_test(data))
    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 404
    return jsonify({'trained': summary})


@app.route('/predict', methods=['POST', 'GET'])
def predict():
    data = _payload()
    if 'date' not in data:
        return jsonify({'error': "'date' is required (YYYY-MM-DD)"}), 400
    country = data.get('country', 'all')
    try:
        result = model.predict(country, data['date'], test=_is_test(data))
    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 404
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    return jsonify(result)


@app.route('/logs/<kind>', methods=['GET'])
def logs(kind):
    try:
        rows = logger.load_log(kind, test=_is_test(_payload()))
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    return jsonify({'kind': kind, 'rows': rows})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)
