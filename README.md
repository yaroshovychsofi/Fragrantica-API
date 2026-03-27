# Lab 6 FastAPI Backend

REST API for deployment of two machine learning models:
- `gender` classification
- `high_rating` binary classification

## Project structure

```
lab6_fastapi_backend/
├── app/
│   ├── main.py
│   ├── model_service.py
│   └── schemas.py
├── models/
│   ├── gender_model.pkl
│   └── high_rating_model.pkl
├── feature_columns.json
├── sample_payload.json
├── model_metrics.json
└── requirements.txt
```

## Run locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API docs:
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`

## Example request

```json
{
  "brand": "avon",
  "country": "usa",
  "rating_count": 119,
  "year": 2011,
  "mainaccord1": "floral",
  "mainaccord2": "woody",
  "mainaccord3": "fruity",
  "mainaccord4": "powdery",
  "mainaccord5": "citrus"
}
```

## Endpoints

- `GET /health`
- `GET /features`
- `POST /predict/gender`
- `POST /predict/high-rating`

## Example cURL

```bash
curl -X POST "http://127.0.0.1:8000/predict/gender"       -H "Content-Type: application/json"       -d @sample_payload.json
```


## Random sample endpoint for SwiftUI shuffle

The API now exposes:

- `GET /sample/random`

It returns one valid record with the same fields as `PredictionRequest`, so the iOS app can fill the form from the backend instead of relying on a bundled JSON file.
