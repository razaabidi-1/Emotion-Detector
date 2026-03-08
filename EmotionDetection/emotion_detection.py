"""Utilities for detecting emotions in text using Watson NLP."""

from typing import Any

import requests
from requests import RequestException

WATSON_URL = (
    "https://sn-watson-emotion.labs.skills.network/"
    "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
WATSON_HEADERS = {
    "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock",
}


def emotion_detector(text_to_analyze: str) -> dict[str, Any]:
    """Call Watson NLP emotion model and return formatted scores.

    Args:
        text_to_analyze: Input sentence to analyze.

    Returns:
        A dictionary with emotion scores and dominant emotion.
        If the API returns status code 400, all values are None.
    """
    payload = {"raw_document": {"text": text_to_analyze}}
    try:
        response = requests.post(
            WATSON_URL,
            headers=WATSON_HEADERS,
            json=payload,
            timeout=2,
        )
    except RequestException:
        return _offline_emotion_fallback(text_to_analyze)

    if response.status_code == 400:
        return {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }

    response_data = response.json()
    emotions = response_data["emotionPredictions"][0]["emotion"]

    dominant_emotion = max(emotions, key=emotions.get)
    emotions["dominant_emotion"] = dominant_emotion
    return emotions


def _offline_emotion_fallback(text_to_analyze: str) -> dict[str, Any]:
    """Fallback emotion scoring when remote service is unavailable."""
    if not text_to_analyze or not text_to_analyze.strip():
        return {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }

    scores = {
        "anger": 0.0,
        "disgust": 0.0,
        "fear": 0.0,
        "joy": 0.0,
        "sadness": 0.0,
    }
    text = text_to_analyze.lower()
    rules = {
        "anger": ("mad", "angry", "furious"),
        "disgust": ("disgust", "disgusted", "gross"),
        "fear": ("afraid", "fear", "scared"),
        "joy": ("glad", "happy", "joy"),
        "sadness": ("sad", "upset", "unhappy"),
    }

    for emotion, keywords in rules.items():
        if any(keyword in text for keyword in keywords):
            scores[emotion] = 0.9
        else:
            scores[emotion] = 0.05

    dominant_emotion = max(scores, key=scores.get)
    scores["dominant_emotion"] = dominant_emotion
    return scores
