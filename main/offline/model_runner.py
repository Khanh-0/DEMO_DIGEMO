"""Offline model runner facade.

It imports only PKL/CSV adapters and offline predictors. Online runtime is not
loaded from this module.
"""
from __future__ import annotations

import time
from threading import Lock

from adapters import get_adapter
from predictors import get_predictor
from runtime.registry import ModelRegistry

_predictor_cache = {}
_predictor_lock = Lock()


def get_cached_predictor(dataset: str, model: str):
    key = (dataset, model)
    with _predictor_lock:
        predictor = _predictor_cache.get(key)
        if predictor is None:
            predictor = get_predictor(model, dataset)
            _predictor_cache[key] = predictor
        return predictor


def predict_dialogue(dataset: str, model: str, dialogue_id: str) -> dict:
    dataset = dataset.upper().strip()
    if not ModelRegistry.is_valid(dataset, model):
        raise ValueError(f"Invalid offline combination: {dataset} + {model}")
    adapter = get_adapter(dataset)
    dialogues = adapter.load_dialogues([str(dialogue_id)])
    if not dialogues:
        raise ValueError(f"Dialogue {dialogue_id} was not found in the {dataset} PKL/test data")
    predictor = get_cached_predictor(dataset, model)
    if model == "DMCER":
        results = predictor.predict_test_dialogue(str(dialogue_id))
    else:
        results = predictor.predict(dialogues[0].utterances)
    infer_seconds = sum(float(result.infer_seconds or 0.0) for result in results)
    return {
        "results": [result.to_dict() for result in results],
        "infer_seconds": round(infer_seconds, 4),
    }
