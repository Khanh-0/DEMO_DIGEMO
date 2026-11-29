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


def _aggregate_results(results, truth_by_utterance):
    total = len(results)
    correct = 0
    counts = {}
    for result in results:
        counts[result.emotion] = counts.get(result.emotion, 0) + 1
        truth = truth_by_utterance.get(str(result.utterance_id))
        if truth and str(result.emotion).lower() == str(truth).lower():
            correct += 1
    return {
        "utterances": total,
        "correct": correct,
        "accuracy": round(correct / total, 6) if total else 0.0,
        "label_counts": counts,
        "infer_seconds": round(sum(float(result.infer_seconds or 0.0) for result in results), 4),
    }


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


def predict_full_dataset(dataset: str, model: str, progress=None, limit_dialogues=None) -> dict:
    """Run one model over its complete PKL test split and return aggregate metrics only."""
    dataset = dataset.upper().strip()
    if not ModelRegistry.is_valid(dataset, model):
        raise ValueError(f"Invalid offline combination: {dataset} + {model}")

    adapter = get_adapter(dataset)
    dialogue_ids = [str(dialogue_id) for dialogue_id in adapter.get_test_dialogue_ids()]
    if limit_dialogues is not None:
        dialogue_ids = dialogue_ids[:max(0, int(limit_dialogues))]
    predictor = get_cached_predictor(dataset, model)
    aggregate = {"dialogues_total": len(dialogue_ids), "dialogues_processed": 0, "dialogues_failed": 0,
                 "utterances": 0, "correct": 0, "infer_seconds": 0.0, "label_counts": {}, "errors": []}

    for index, dialogue_id in enumerate(dialogue_ids, start=1):
        try:
            dialogues = adapter.load_dialogues([dialogue_id])
            if not dialogues:
                raise ValueError(f"Dialogue {dialogue_id} was not found in the {dataset} PKL/test data")
            dialogue = dialogues[0]
            truth_by_utterance = {str(utterance.utterance_id): utterance.emotion_name for utterance in dialogue.utterances}
            results = predictor.predict_test_dialogue(dialogue_id) if model == "DMCER" else predictor.predict(dialogue.utterances)
            summary = _aggregate_results(results, truth_by_utterance)
            aggregate["utterances"] += summary["utterances"]
            aggregate["correct"] += summary["correct"]
            aggregate["infer_seconds"] += summary["infer_seconds"]
            for label, count in summary["label_counts"].items():
                aggregate["label_counts"][label] = aggregate["label_counts"].get(label, 0) + count
        except Exception as exc:
            aggregate["dialogues_failed"] += 1
            if len(aggregate["errors"]) < 5:
                aggregate["errors"].append({"dialogue_id": dialogue_id, "error": str(exc)})
        finally:
            aggregate["dialogues_processed"] = index
            if progress:
                progress(dict(aggregate))

    aggregate["infer_seconds"] = round(aggregate["infer_seconds"], 4)
    aggregate["accuracy"] = round(aggregate["correct"] / aggregate["utterances"], 6) if aggregate["utterances"] else 0.0
    return aggregate
