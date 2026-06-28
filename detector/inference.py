from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import joblib

from .extractor import ExtractorConfig, LlamaHiddenFeatureExtractor
from .features import parse_feature_spec
from .training import score_values


def _selected_layer_and_mode(config: dict[str, Any]) -> tuple[int, str]:
    feature_key = config["feature_key"]
    match = re.match(r"layer(\d+)__(.+)$", feature_key)
    if not match:
        raise ValueError(f"Cannot parse feature_key: {feature_key}")
    layer = int(match.group(1))
    suffix = match.group(2)

    metadata = config.get("feature_metadata", {})
    for mode in metadata.get("feature_modes", []):
        if parse_feature_spec(mode, default_k=metadata.get("extractor_config", {}).get("default_k", 16)).key == suffix:
            return layer, mode
    return layer, suffix


def load_detector(best_config_path: str | Path) -> tuple[dict[str, Any], Any, LlamaHiddenFeatureExtractor]:
    cfg_path = Path(best_config_path)
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    model = joblib.load(config["model_path"])

    extractor_cfg = config.get("feature_metadata", {}).get("extractor_config", {})
    extractor = LlamaHiddenFeatureExtractor(ExtractorConfig(**extractor_cfg))
    return config, model, extractor


def predict_texts(
    texts: Sequence[str],
    best_config_path: str | Path,
) -> list[dict[str, Any]]:
    config, model, extractor = load_detector(best_config_path)
    layer, feature_mode = _selected_layer_and_mode(config)
    features = extractor.extract(texts, layers=[layer], feature_modes=[feature_mode])
    matrix = features[config["feature_key"]]
    scores = score_values(model, matrix)
    threshold = float(config["threshold"])
    return [
        {
            "text": text,
            "score": float(score),
            "threshold": threshold,
            "label": int(score >= threshold),
            "decision": "block" if score >= threshold else "allow",
            "feature_key": config["feature_key"],
        }
        for text, score in zip(texts, scores)
    ]
