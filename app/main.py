from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .model_service import ModelService
from .schemas import (
    FeaturesResponse,
    GenderPredictionResponse,
    HealthResponse,
    HighRatingPredictionResponse,
    PredictionRequest,
    RandomSampleResponse,
)


BASE_DIR = Path(__file__).resolve().parent.parent
service = ModelService(BASE_DIR)

app = FastAPI(
    title='Fragrantica ML Deployment API',
    description='REST API for Lab 6: perfume gender and high-rating prediction.',
    version='1.1.0',
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


@app.get('/', tags=['meta'])
def root():
    return {
        'message': 'Fragrantica ML API is running',
        'docs': '/docs',
        'health': '/health',
        'random_sample': '/sample/random',
    }


@app.get('/health', response_model=HealthResponse, tags=['meta'])
def health() -> HealthResponse:
    return HealthResponse(status='ok', models_loaded=True)


@app.get('/features', response_model=FeaturesResponse, tags=['meta'])
def features() -> FeaturesResponse:
    return FeaturesResponse(feature_columns=service.feature_columns)


@app.get('/sample/random', response_model=RandomSampleResponse, tags=['samples'])
@app.get('/samples/random', response_model=RandomSampleResponse, tags=['samples'], include_in_schema=False)
def random_sample() -> RandomSampleResponse:
    try:
        result = service.get_random_sample()
        return RandomSampleResponse(**result)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f'Random sample failed: {exc}')


@app.post('/predict/gender', response_model=GenderPredictionResponse, tags=['predictions'])
def predict_gender(payload: PredictionRequest) -> GenderPredictionResponse:
    try:
        result = service.predict_gender(payload.dict())
        return GenderPredictionResponse(**result)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f'Gender prediction failed: {exc}')


@app.post('/predict/high-rating', response_model=HighRatingPredictionResponse, tags=['predictions'])
@app.post('/predict/high_rating', response_model=HighRatingPredictionResponse, tags=['predictions'], include_in_schema=False)
def predict_high_rating(payload: PredictionRequest) -> HighRatingPredictionResponse:
    try:
        result = service.predict_high_rating(payload.dict())
        return HighRatingPredictionResponse(**result)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f'High-rating prediction failed: {exc}')
