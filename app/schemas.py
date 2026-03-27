from typing import Dict, Optional
from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    brand: str = Field(..., example='avon')
    country: str = Field(..., example='usa')
    rating_count: int = Field(..., ge=0, example=119)
    year: int = Field(..., ge=1800, le=2100, example=2011)
    mainaccord1: str = Field(..., example='floral')
    mainaccord2: str = Field(..., example='woody')
    mainaccord3: str = Field(..., example='fruity')
    mainaccord4: str = Field(..., example='powdery')
    mainaccord5: str = Field(..., example='citrus')


class GenderPredictionResponse(BaseModel):
    prediction: str
    probability: Optional[float] = None
    class_probabilities: Optional[Dict[str, float]] = None


class HighRatingPredictionResponse(BaseModel):
    prediction: int
    label: str
    probability: Optional[float] = None


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool


class FeaturesResponse(BaseModel):
    feature_columns: list[str]


class RandomSampleResponse(BaseModel):
    brand: str
    country: str
    rating_count: int
    year: int
    mainaccord1: str
    mainaccord2: str
    mainaccord3: str
    mainaccord4: str
    mainaccord5: str
