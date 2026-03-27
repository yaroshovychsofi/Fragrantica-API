from pathlib import Path
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.main import app


client = TestClient(app)


def test_health():
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json()['status'] == 'ok'


def test_random_sample():
    response = client.get('/sample/random')
    assert response.status_code == 200
    body = response.json()
    for key in ['brand', 'country', 'rating_count', 'year', 'mainaccord1', 'mainaccord2', 'mainaccord3', 'mainaccord4', 'mainaccord5']:
        assert key in body


def test_predict_gender():
    payload = client.get('/sample/random').json()
    response = client.post('/predict/gender', json=payload)
    assert response.status_code == 200
    assert 'prediction' in response.json()


def test_predict_high_rating():
    payload = client.get('/sample/random').json()
    response = client.post('/predict/high-rating', json=payload)
    assert response.status_code == 200
    assert 'prediction' in response.json()
