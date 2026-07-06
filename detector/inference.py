from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import joblib

from .extractor import ExtractorConfig, LlamaHiddenFeatureExtractor
from .features import parse_feature_spec
from .training import score_values


_REQUIRED_CONFIG_KEYS = {
    "model_path",
    "feature_key",
    "threshold",
    "feature_metadata",
}


def _resolve_path(path_value: str, base_dir: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    direct = (Path.cwd() / path).resolve()
    if direct.exists():
        return direct
    return (base_dir / path).resolve()


def _validate_config(config: dict[str, Any]) -> None:
    missing = sorted(_REQUIRED_CONFIG_KEYS - set(config))
    if missing:
        raise ValueError(f"best_config missing required keys: {', '.join(missing)}")
    if config.get("test_used_for_selection") is not False:
        raise ValueError("best_config must declare test_used_for_selection=false")
    try:
        threshold = float(config["threshold"])
    except (TypeError, ValueError) as exc:
        raise ValueError("best_config threshold must be numeric") from exc
    if not threshold == threshold:
        raise ValueError("best_config threshold cannot be NaN")


def _selected_layer_and_mode(config: dict[str, Any]) -> tuple[int, str]:
    feature_key = config["feature_key"]
    match = re.match(r"layer(\d+)__(.+)$", feature_key)
    if not match:
        raise ValueError(f"Cannot parse feature_key: {feature_key}")
    layer = int(match.group(1))
    suffix = match.group(2)

    metadata = config.get("feature_metadata", {})
    default_k = metadata.get("extractor_config", {}).get("default_k", 16)
    for mode in metadata.get("feature_modes", []):
        if parse_feature_spec(mode, default_k=default_k).key == suffix:
            return layer, mode
    return layer, suffix


def load_detector(best_config_path: str | Path) -> tuple[dict[str, Any], Any, LlamaHiddenFeatureExtractor]:
    cfg_path = Path(best_config_path).resolve()
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    _validate_config(config)

    model_path = _resolve_path(config["model_path"], cfg_path.parent)
    if not model_path.exists():
        raise FileNotFoundError(f"trained detector model not found: {model_path}")
    model = joblib.load(model_path)

    extractor_cfg = config.get("feature_metadata", {}).get("extractor_config", {})
    if not extractor_cfg:
        raise ValueError("best_config does not include feature_metadata.extractor_config")
    extractor = LlamaHiddenFeatureExtractor(ExtractorConfig(**extractor_cfg))
    return config, model, extractor


def predict_texts(
    texts: Sequence[str],
    best_config_path: str | Path,
) -> list[dict[str, Any]]:
    clean_texts = [str(text) for text in texts]
    if not clean_texts:
        raise ValueError("predict_texts requires at least one text")
    if any(not text.strip() for text in clean_texts):
        raise ValueError("predict_texts received an empty text")

    config, model, extractor = load_detector(best_config_path)
    layer, feature_mode = _selected_layer_and_mode(config)
    features = extractor.extract(clean_texts, layers=[layer], feature_modes=[feature_mode])
    matrix = features[config["feature_key"]]
    scores = score_values(model, matrix)
    threshold = float(config["threshold"])
    return [
        {
            "index": idx,
            "text": text,
            "score": float(score),
            "threshold": threshold,
            "label": int(score >= threshold),
            "decision": "block" if score >= threshold else "allow",
            "feature_key": config["feature_key"],
        }
        for idx, (text, score) in enumerate(zip(clean_texts, scores))
    ]
