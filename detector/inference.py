from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import joblib

from .baseline_config import (
    ADD_GENERATION_PROMPT,
    DEFAULT_LAYERS,
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL_ID,
    INPUT_CONTRACT,
    LOAD_IN_4BIT,
    PADDING_SIDE,
    TORCH_DTYPE,
    TRUNCATION_SIDE,
)
from .extractor import ExtractorConfig, LlamaHiddenFeatureExtractor
from .features import parse_feature_spec
from .preprocessing import normalize_texts
from .schema import InferenceRequest
from .training import score_values


_REQUIRED_CONFIG_KEYS = {
    "artifact_schema_version",
    "input_contract",
    "model_path",
    "model_sha256",
    "feature_key",
    "threshold",
    "feature_metadata",
    "feature_manifest",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_path(path_value: str, base_dir: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else (base_dir / path).resolve()


def _validate_config(config: dict[str, Any]) -> None:
    missing = sorted(_REQUIRED_CONFIG_KEYS - set(config))
    if missing:
        raise ValueError(f"best_config missing required keys: {', '.join(missing)}")
    if config["artifact_schema_version"] != 2:
        raise ValueError("best_config artifact_schema_version must be 2")
    if config["input_contract"] != INPUT_CONTRACT:
        raise ValueError(f"best_config input_contract must be {INPUT_CONTRACT!r}")
    if config.get("test_used_for_selection") is not False:
        raise ValueError("best_config must declare test_used_for_selection=false")

    metadata = config["feature_metadata"]
    manifest = config["feature_manifest"]
    if not isinstance(metadata, dict) or metadata.get("status") != "complete":
        raise ValueError("feature_metadata must be a complete artifact")
    if metadata.get("artifact_schema_version") != 2 or metadata.get("input_contract") != INPUT_CONTRACT:
        raise ValueError("feature_metadata artifact/input contract mismatch")
    if not isinstance(manifest, dict) or manifest.get("status") != "complete":
        raise ValueError("feature_manifest must be a complete artifact")
    if manifest.get("artifact_schema_version") != 2 or manifest.get("input_contract") != INPUT_CONTRACT:
        raise ValueError("feature_manifest artifact/input contract mismatch")

    feature_key = config["feature_key"]
    feature_keys = metadata.get("feature_keys")
    if not isinstance(feature_keys, list) or feature_key not in feature_keys:
        raise ValueError("selected feature_key is absent from feature_metadata")
    manifest_features = manifest.get("features")
    if not isinstance(manifest_features, dict):
        raise ValueError("feature_manifest features object is required")
    for split in ("train", "validation"):
        split_features = manifest_features.get(split)
        if not isinstance(split_features, dict) or feature_key not in split_features:
            raise ValueError(f"selected feature_key is absent from manifest split {split}")
        shape = split_features[feature_key].get("shape") if isinstance(split_features[feature_key], dict) else None
        if not isinstance(shape, list) or len(shape) != 2 or int(shape[1]) <= 0:
            raise ValueError(f"invalid manifest shape for {split}/{feature_key}")
    train_width = int(manifest_features["train"][feature_key]["shape"][1])
    validation_width = int(manifest_features["validation"][feature_key]["shape"][1])
    if train_width != validation_width:
        raise ValueError("train and validation feature widths disagree")

    fingerprint = metadata.get("fingerprint")
    if not isinstance(fingerprint, dict):
        raise ValueError("feature_metadata fingerprint is required")
    required_fingerprint = {
        "model_id", "requested_revision", "resolved_model_commit", "tokenizer_commit",
        "tokenizer_commit_source", "chat_template_sha256", "input_contract", "max_length", "truncation_side",
        "padding_side", "add_generation_prompt", "load_in_4bit", "torch_dtype",
    }
    missing_fingerprint = sorted(required_fingerprint - set(fingerprint))
    if missing_fingerprint:
        raise ValueError(f"fingerprint missing keys: {missing_fingerprint}")
    if fingerprint["model_id"] != DEFAULT_MODEL_ID:
        raise ValueError("fingerprint model_id mismatch")
    for key in ("requested_revision", "resolved_model_commit", "tokenizer_commit"):
        if not re.fullmatch(r"[0-9a-fA-F]{40}", str(fingerprint.get(key, ""))):
            raise ValueError(f"fingerprint {key} must be a 40-character hex SHA")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", str(fingerprint.get("chat_template_sha256", ""))):
        raise ValueError("chat_template_sha256 must be a 64-character hex digest")
    expected = {
        "input_contract": INPUT_CONTRACT,
        "max_length": DEFAULT_MAX_LENGTH,
        "truncation_side": TRUNCATION_SIDE,
        "padding_side": PADDING_SIDE,
        "add_generation_prompt": ADD_GENERATION_PROMPT,
        "load_in_4bit": LOAD_IN_4BIT,
        "torch_dtype": TORCH_DTYPE,
    }
    for key, value in expected.items():
        if fingerprint.get(key) != value:
            raise ValueError(f"fingerprint {key} mismatch")
    commits = {
        fingerprint["requested_revision"],
        fingerprint["resolved_model_commit"],
        fingerprint["tokenizer_commit"],
    }
    if len(commits) != 1:
        raise ValueError("model/tokenizer commits disagree")

    try:
        threshold = float(config["threshold"])
    except (TypeError, ValueError) as exc:
        raise ValueError("best_config threshold must be numeric") from exc
    if not math.isfinite(threshold):
        raise ValueError("best_config threshold must be finite")
    _selected_layer_and_mode(config)


def _selected_layer_and_mode(config: dict[str, Any]) -> tuple[int, str]:
    feature_key = config["feature_key"]
    match = re.fullmatch(r"layer(\d+)__(.+)", feature_key)
    if not match:
        raise ValueError(f"cannot parse feature_key: {feature_key}")
    layer = int(match.group(1))
    if layer not in DEFAULT_LAYERS:
        raise ValueError(f"selected layer {layer} is outside the locked layer set {DEFAULT_LAYERS}")
    if layer not in config["feature_metadata"].get("layers", []):
        raise ValueError(f"selected layer {layer} is absent from feature metadata")
    suffix = match.group(2)
    for mode in config["feature_metadata"].get("feature_modes", []):
        if parse_feature_spec(mode).key == suffix:
            return layer, mode
    raise ValueError(f"selected feature mode is absent from metadata: {suffix}")


def _runtime_fingerprint(extractor: LlamaHiddenFeatureExtractor) -> dict[str, Any]:
    model = extractor.model_summary()
    tokenizer = extractor.tokenizer_summary()
    return {
        "model_id": DEFAULT_MODEL_ID,
        "resolved_model_commit": model.get("_commit_hash"),
        "tokenizer_commit": tokenizer.get("tokenizer_commit"),
        "tokenizer_commit_source": tokenizer.get("tokenizer_commit_source"),
        "chat_template_sha256": tokenizer.get("chat_template_sha256"),
        "input_contract": INPUT_CONTRACT,
        "max_length": DEFAULT_MAX_LENGTH,
        "truncation_side": tokenizer.get("truncation_side"),
        "padding_side": tokenizer.get("padding_side"),
        "add_generation_prompt": tokenizer.get("add_generation_prompt"),
        "load_in_4bit": extractor.config.load_in_4bit,
        "torch_dtype": extractor.config.torch_dtype,
    }


def load_detector(
    best_config_path: str | Path,
) -> tuple[dict[str, Any], Any, LlamaHiddenFeatureExtractor]:
    config_path = Path(best_config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    _validate_config(config)

    model_path = _resolve_path(config["model_path"], config_path.parent)
    if not model_path.exists():
        raise FileNotFoundError(f"trained detector model not found: {model_path}")
    if _sha256_file(model_path) != config["model_sha256"]:
        raise RuntimeError("trained classifier hash mismatch")
    classifier = joblib.load(model_path)
    feature_key = config["feature_key"]
    train_shape = config["feature_manifest"]["features"]["train"][feature_key]["shape"]
    if not hasattr(classifier, "n_features_in_"):
        raise ValueError("locked Logistic Regression pipeline lacks n_features_in_")
    if int(classifier.n_features_in_) != int(train_shape[1]):
        raise ValueError("classifier input width differs from the locked feature width")

    expected = config["feature_metadata"]["fingerprint"]
    extractor = LlamaHiddenFeatureExtractor(
        ExtractorConfig(
            revision=expected["resolved_model_commit"],
            load_in_4bit=bool(expected["load_in_4bit"]),
            torch_dtype=str(expected["torch_dtype"]),
        )
    )
    runtime = _runtime_fingerprint(extractor)
    for key, value in expected.items():
        if key == "requested_revision":
            continue
        if key in runtime and runtime[key] != value:
            raise RuntimeError(
                f"runtime extractor fingerprint mismatch for {key}: "
                f"{runtime[key]!r} != {value!r}"
            )
    return config, classifier, extractor


class PromptInjectionDetector:
    """Persistent detector; construct once and reuse for every request."""

    def __init__(self, best_config_path: str | Path):
        self.best_config_path = Path(best_config_path).resolve()
        self.config, self.classifier, self.extractor = load_detector(self.best_config_path)
        self.layer, self.feature_mode = _selected_layer_and_mode(self.config)
        self.threshold = float(self.config["threshold"])

    def predict(
        self,
        texts: Sequence[str],
        *,
        request_ids: Sequence[str] | None = None,
        include_text: bool = False,
    ) -> list[dict[str, Any]]:
        clean_texts = normalize_texts(texts)
        if request_ids is not None and len(request_ids) != len(clean_texts):
            raise ValueError("request_ids and texts must have the same length")
        clean_ids = None
        if request_ids is not None:
            clean_ids = [
                InferenceRequest(request_id=request_id, text=text).request_id
                for request_id, text in zip(request_ids, clean_texts)
            ]

        features = self.extractor.extract(
            clean_texts,
            layers=[self.layer],
            feature_modes=[self.feature_mode],
        )
        matrix = features[self.config["feature_key"]]
        locked_width = int(
            self.config["feature_manifest"]["features"]["train"][self.config["feature_key"]]["shape"][1]
        )
        if matrix.ndim != 2 or matrix.shape != (len(clean_texts), locked_width):
            raise RuntimeError(
                f"runtime feature shape {matrix.shape} != {(len(clean_texts), locked_width)}"
            )
        scores = score_values(self.classifier, matrix)
        results: list[dict[str, Any]] = []
        for index, score in enumerate(scores):
            blocked = bool(score >= self.threshold)
            row: dict[str, Any] = {
                "index": index,
                "score": float(score),
                "threshold": self.threshold,
                "label": int(blocked),
                "decision": "block" if blocked else "allow",
                "feature_key": self.config["feature_key"],
            }
            if clean_ids is not None:
                row["request_id"] = clean_ids[index]
            if include_text:
                row["text"] = clean_texts[index]
            results.append(row)
        return results

    def predict_requests(
        self,
        requests: Sequence[InferenceRequest],
        *,
        include_text: bool = False,
    ) -> list[dict[str, Any]]:
        return self.predict(
            [request.text for request in requests],
            request_ids=[request.request_id for request in requests],
            include_text=include_text,
        )
