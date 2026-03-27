import json
import pickle
import random
from pathlib import Path
from typing import Any, Dict

import pandas as pd


class ModelService:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.models_dir = base_dir / 'models'
        self.gender_model = self._load_pickle('gender_model.pkl')
        self.high_rating_model = self._load_pickle('high_rating_model.pkl')
        self._patch_sklearn_compatibility(self.gender_model)
        self._patch_sklearn_compatibility(self.high_rating_model)
        self.feature_columns = self._load_feature_columns()
        self.prediction_samples = self._load_prediction_samples()

    def _load_pickle(self, filename: str):
        path = self.models_dir / filename
        with path.open('rb') as f:
            return pickle.load(f)

    def _load_feature_columns(self) -> list[str]:
        path = self.base_dir / 'feature_columns.json'
        with path.open('r', encoding='utf-8') as f:
            return json.load(f)

    def _load_prediction_samples(self) -> list[Dict[str, Any]]:
        path = self.base_dir / 'prediction_samples.json'
        if not path.exists():
            fallback_path = self.base_dir / 'sample_payload.json'
            if fallback_path.exists():
                with fallback_path.open('r', encoding='utf-8') as f:
                    return [json.load(f)]
            return []
        with path.open('r', encoding='utf-8') as f:
            return json.load(f)

    def _patch_sklearn_compatibility(self, model: Any) -> None:
        classifier = getattr(model, 'named_steps', {}).get('classifier') if hasattr(model, 'named_steps') else None
        if classifier is None:
            return

        class_name = classifier.__class__.__name__
        if class_name == 'LogisticRegression' and not hasattr(classifier, 'multi_class'):
            classifier.multi_class = 'auto'

    def _normalize_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        normalized = payload.copy()
        for key in ['brand', 'country', 'mainaccord1', 'mainaccord2', 'mainaccord3', 'mainaccord4', 'mainaccord5']:
            normalized[key] = str(normalized[key]).strip().lower()
        normalized['rating_count'] = int(normalized['rating_count'])
        normalized['year'] = int(normalized['year'])
        return normalized

    def _to_frame(self, payload: Dict[str, Any]) -> pd.DataFrame:
        normalized = self._normalize_payload(payload)
        return pd.DataFrame([normalized], columns=self.feature_columns)

    def get_random_sample(self) -> Dict[str, Any]:
        if not self.prediction_samples:
            raise RuntimeError('No prediction samples available.')
        return self._normalize_payload(random.choice(self.prediction_samples))

    def predict_gender(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        frame = self._to_frame(payload)
        prediction = self.gender_model.predict(frame)[0]
        result: Dict[str, Any] = {'prediction': str(prediction)}

        if hasattr(self.gender_model, 'predict_proba'):
            probabilities = self.gender_model.predict_proba(frame)[0]
            classes = [str(cls) for cls in self.gender_model.named_steps['classifier'].classes_]
            probs = {label: round(float(prob), 4) for label, prob in zip(classes, probabilities)}
            result['class_probabilities'] = probs
            result['probability'] = probs[str(prediction)]

        return result

    def predict_high_rating(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        frame = self._to_frame(payload)
        prediction = int(self.high_rating_model.predict(frame)[0])
        result: Dict[str, Any] = {
            'prediction': prediction,
            'label': 'high rating' if prediction == 1 else 'not high rating',
        }

        if hasattr(self.high_rating_model, 'predict_proba'):
            probability = float(self.high_rating_model.predict_proba(frame)[0][1])
            result['probability'] = round(probability, 4)

        return result
