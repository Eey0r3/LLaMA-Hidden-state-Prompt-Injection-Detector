from __future__ import annotations

import hashlib
import json
import re
import shutil
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import metadata as package_metadata
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

from . import EXTRACTOR_VERSION, __version__
from .baseline_config import ADD_GENERATION_PROMPT, DEFAULT_LAYERS, DEFAULT_MAX_LENGTH, DEFAULT_MODEL_ID, INPUT_CONTRACT, LOAD_IN_4BIT, PADDING_SIDE, TORCH_DTYPE, TRUNCATION_SIDE, TRUST_REMOTE_CODE
from .data import SPLITS, load_split_dir
from .features import FeatureSpec, parse_feature_spec, pool_many
from .preprocessing import SingleTurnChatPreprocessor


@dataclass
class ExtractorConfig:
    revision: str
    model_id: str = DEFAULT_MODEL_ID
    max_length: int = DEFAULT_MAX_LENGTH
    batch_size: int = 2
    micro_batch: int = 1
    load_in_4bit: bool = True
    torch_dtype: str = "float16"
    trust_remote_code: bool = False
    default_k: int = 16
    add_generation_prompt: bool = True

    def validate(self) -> None:
        if self.model_id != DEFAULT_MODEL_ID:
            raise ValueError(f"model_id is locked to {DEFAULT_MODEL_ID}")
        if self.revision is None or not re.fullmatch(r"[0-9a-fA-F]{40}", str(self.revision).strip()):
            raise ValueError("revision must be an exact 40-character Hugging Face commit SHA")
        if self.max_length != DEFAULT_MAX_LENGTH:
            raise ValueError(f"max_length is locked to {DEFAULT_MAX_LENGTH}")
        if self.batch_size <= 0 or self.micro_batch <= 0:
            raise ValueError("batch_size and micro_batch must be positive")
        if self.default_k != 16:
            raise ValueError("default_k is locked to 16")
        if self.trust_remote_code:
            raise ValueError("trust_remote_code is locked to false")
        if not self.add_generation_prompt:
            raise ValueError("add_generation_prompt is locked to true")
        if self.load_in_4bit is not LOAD_IN_4BIT or self.torch_dtype != TORCH_DTYPE:
            raise ValueError("quantization and dtype are locked by baseline_config")


class LlamaHiddenFeatureExtractor:
    def __init__(self, config: ExtractorConfig):
        self.config = config
        self.config.validate()
        self.tokenizer = None
        self.model = None
        self.preprocessor = None
        self.effective_micro_batch = config.micro_batch
        self.oom_retries = 0
        self._load()

    def _load(self) -> None:
        revision_kwargs = {"revision": self.config.revision}
        self.tokenizer = AutoTokenizer.from_pretrained(
            DEFAULT_MODEL_ID,
            trust_remote_code=TRUST_REMOTE_CODE,
            **revision_kwargs,
        )
        self.tokenizer.padding_side = PADDING_SIDE
        self.tokenizer.truncation_side = TRUNCATION_SIDE
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        kwargs: dict[str, Any] = {
            "device_map": "auto",
            "trust_remote_code": TRUST_REMOTE_CODE,
            **revision_kwargs,
        }
        if self.config.load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self._dtype(),
            )
        else:
            kwargs["torch_dtype"] = self._dtype()

        # The detector only needs decoder hidden states; avoid the vocabulary LM head.
        self.model = AutoModel.from_pretrained(DEFAULT_MODEL_ID, **kwargs)
        self.model.eval()
        self.preprocessor = SingleTurnChatPreprocessor(
            self.tokenizer,
            max_length=DEFAULT_MAX_LENGTH,
        )

    def _dtype(self) -> torch.dtype:
        value = str(self.config.torch_dtype).lower()
        if value == "bfloat16":
            return torch.bfloat16
        if value == "float32":
            return torch.float32
        return torch.float16

    def input_device(self) -> torch.device:
        embeddings = self.model.get_input_embeddings()
        return embeddings.weight.device

    def _decoder_layers(self):
        candidates = [
            getattr(self.model, "layers", None),
            getattr(getattr(self.model, "model", None), "layers", None),
            getattr(getattr(getattr(self.model, "base_model", None), "model", None), "layers", None),
            getattr(getattr(self.model, "base_model", None), "layers", None),
        ]
        for layers in candidates:
            if layers is not None:
                return layers
        raise RuntimeError("Cannot locate decoder layers for hook extraction.")

    def model_summary(self) -> dict[str, object]:
        cfg = getattr(self.model, "config", None)
        keys = [
            "architectures", "model_type", "num_hidden_layers", "hidden_size",
            "intermediate_size", "num_attention_heads", "num_key_value_heads",
            "max_position_embeddings", "vocab_size", "hidden_act", "rms_norm_eps",
            "rope_theta", "tie_word_embeddings",
        ]
        summary = {key: getattr(cfg, key, None) for key in keys}
        resolved = getattr(cfg, "_commit_hash", None) or self.config.revision
        summary["_commit_hash"] = resolved
        summary["commit_source"] = "model_config" if getattr(cfg, "_commit_hash", None) else "requested_exact_revision"
        return summary

    def tokenizer_summary(self) -> dict[str, object]:
        raw_template = getattr(self.tokenizer, "chat_template", None)
        template = raw_template if isinstance(raw_template, str) and raw_template.strip() else None
        init_commit = getattr(self.tokenizer, "init_kwargs", {}).get("_commit_hash")
        object_commit = getattr(self.tokenizer, "_commit_hash", None)
        resolved_commit = object_commit or init_commit or self.config.revision
        return {
            "class": type(self.tokenizer).__name__,
            "vocab_size": getattr(self.tokenizer, "vocab_size", None),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "padding_side": self.tokenizer.padding_side,
            "chat_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest() if template else None,
            "add_generation_prompt": ADD_GENERATION_PROMPT,
            "truncation_side": self.tokenizer.truncation_side,
            "tokenizer_commit": resolved_commit,
            "tokenizer_commit_source": (
                "tokenizer_object" if object_commit else
                "tokenizer_init_kwargs" if init_commit else
                "requested_exact_revision"
            ),
        }

    @contextmanager
    def capture_layers(self, layers: Sequence[int]) -> Iterator[dict[int, torch.Tensor]]:
        normalized = normalize_layers(layers)
        decoder_layers = self._decoder_layers()
        for layer in normalized:
            if layer >= len(decoder_layers):
                raise IndexError(f"target layer {layer} out of range [0, {len(decoder_layers) - 1}]")

        captured: dict[int, torch.Tensor] = {}
        handles = []

        def make_hook(layer_idx: int):
            def _hook(_module, _inp, out):
                value = out[0] if isinstance(out, tuple) else out
                captured[layer_idx] = value.detach()
            return _hook

        try:
            for layer in normalized:
                handles.append(decoder_layers[layer].register_forward_hook(make_hook(layer)))
            yield captured
        finally:
            captured.clear()
            for handle in handles:
                handle.remove()

    def iter_extract(
        self,
        texts: Sequence[str],
        layers: Sequence[int],
        feature_modes: Sequence[str],
    ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        if not texts:
            raise ValueError("cannot extract features for an empty text sequence")
        normalized_layers = normalize_layers(layers)
        specs = [parse_feature_spec(mode, default_k=self.config.default_k) for mode in feature_modes]
        if not specs:
            raise ValueError("at least one feature mode is required")

        with torch.inference_mode(), self.capture_layers(normalized_layers) as captured:
            for start in tqdm(range(0, len(texts), self.config.batch_size), desc="Extract hidden features"):
                batch = list(texts[start : start + self.config.batch_size])
                yield start, self._extract_batch(batch, normalized_layers, specs, captured)

    def extract(
        self,
        texts: Sequence[str],
        layers: Sequence[int],
        feature_modes: Sequence[str],
    ) -> dict[str, np.ndarray]:
        """In-memory extraction for small inference batches and compatibility callers."""
        buffers: dict[str, list[np.ndarray]] = {}
        for _start, chunk in self.iter_extract(texts, layers, feature_modes):
            for key, value in chunk.items():
                buffers.setdefault(key, []).append(value)
        return {key: np.concatenate(parts, axis=0).astype(np.float32, copy=False) for key, parts in buffers.items()}

    def _extract_batch(
        self,
        texts: Sequence[str],
        layers: list[int],
        specs: list[FeatureSpec],
        captured: dict[int, torch.Tensor],
    ) -> dict[str, np.ndarray]:
        micro_batch = max(1, min(self.effective_micro_batch, len(texts)))
        while True:
            try:
                merged: dict[str, list[np.ndarray]] = {}
                for start in range(0, len(texts), micro_batch):
                    chunk = self._extract_micro(texts[start : start + micro_batch], layers, specs, captured)
                    for key, value in chunk.items():
                        merged.setdefault(key, []).append(value)
                self.effective_micro_batch = min(self.effective_micro_batch, micro_batch)
                return {key: np.concatenate(parts, axis=0) for key, parts in merged.items()}
            except RuntimeError as exc:
                is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
                if not is_oom or micro_batch <= 1:
                    raise
                micro_batch = max(1, micro_batch // 2)
                self.effective_micro_batch = micro_batch
                self.oom_retries += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def _extract_micro(
        self,
        texts: Sequence[str],
        layers: list[int],
        specs: list[FeatureSpec],
        captured: dict[int, torch.Tensor],
    ) -> dict[str, np.ndarray]:
        inputs = self.preprocessor.prepare(list(texts))
        inputs = {key: value.to(self.input_device()) for key, value in inputs.items()}
        if "attention_mask" not in inputs:
            raise RuntimeError("chat preprocessing did not return attention_mask")

        captured.clear()
        _ = self.model(**inputs, use_cache=False)
        if len(captured) != len(layers):
            missing = sorted(set(layers) - set(captured))
            raise RuntimeError(f"Hook did not capture layers: {missing}")

        outputs: dict[str, np.ndarray] = {}
        mask = inputs["attention_mask"]
        for layer in layers:
            pooled = pool_many(captured[layer], mask.to(captured[layer].device), specs)
            for feature_key, tensor in pooled.items():
                key = feature_cache_key(layer, feature_key)
                array = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
                if array.shape[0] != len(texts):
                    raise RuntimeError(f"feature {key} row count mismatch: {array.shape[0]} != {len(texts)}")
                if not np.isfinite(array).all():
                    raise RuntimeError(f"feature {key} contains NaN or infinite values")
                outputs[key] = array
        captured.clear()
        return outputs


def feature_cache_key(layer: int, feature_key: str) -> str:
    return f"layer{layer:02d}__{feature_key}"


def normalize_layers(layers: Sequence[int]) -> list[int]:
    normalized = sorted(dict.fromkeys(int(layer) for layer in layers))
    if not normalized:
        raise ValueError("at least one layer is required")
    unsupported = sorted(set(normalized) - set(DEFAULT_LAYERS))
    if unsupported:
        raise ValueError(f"unsupported layers {unsupported}; allowed layers are {DEFAULT_LAYERS}")
    return normalized


def _package_version(name: str) -> str | None:
    try:
        return package_metadata.version(name)
    except package_metadata.PackageNotFoundError:
        return None


def _runtime_metadata() -> dict[str, object]:
    return {
        "detector_version": __version__,
        "extractor_version": EXTRACTOR_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "python_packages": {
            "numpy": _package_version("numpy"),
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "bitsandbytes": _package_version("bitsandbytes"),
            "scikit_learn": _package_version("scikit-learn"),
        },
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }


def _prepare_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"{path} is not empty. Use --overwrite to regenerate features and avoid stale .npy files."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _stream_split_features(
    extractor: LlamaHiddenFeatureExtractor,
    texts: Sequence[str],
    split_out: Path,
    layers: Sequence[int],
    feature_modes: Sequence[str],
) -> dict[str, dict[str, object]]:
    maps: dict[str, np.memmap] = {}
    shapes: dict[str, list[int]] = {}
    expected_start = 0
    try:
        for start, chunk in extractor.iter_extract(texts, layers, feature_modes):
            if start != expected_start:
                raise RuntimeError(f"non-contiguous extraction batch: start={start}, expected={expected_start}")
            batch_rows = next(iter(chunk.values())).shape[0]
            if not maps:
                for key, matrix in chunk.items():
                    if matrix.ndim != 2:
                        raise RuntimeError(f"{key}: feature matrix must be 2D, got shape={matrix.shape}")
                    shape = (len(texts), matrix.shape[1])
                    maps[key] = np.lib.format.open_memmap(
                        split_out / f"{key}.npy",
                        mode="w+",
                        dtype=np.float32,
                        shape=shape,
                    )
                    shapes[key] = list(shape)
            if set(chunk) != set(maps):
                raise RuntimeError("feature keys changed between extraction batches")
            end = start + batch_rows
            for key, matrix in chunk.items():
                if matrix.shape[0] != batch_rows or matrix.shape[1] != maps[key].shape[1]:
                    raise RuntimeError(f"{key}: inconsistent batch shape={matrix.shape}")
                maps[key][start:end] = matrix
            expected_start = end
        if expected_start != len(texts):
            raise RuntimeError(f"extracted rows {expected_start} != expected rows {len(texts)}")
        for matrix in maps.values():
            matrix.flush()
    finally:
        maps.clear()
    return {
        key: {
            "shape": shape,
            "dtype": "float32",
            "sha256": _sha256_file(split_out / f"{key}.npy"),
        }
        for key, shape in shapes.items()
    }


def extract_split_dir(
    split_dir: str | Path,
    output_dir: str | Path,
    extractor: LlamaHiddenFeatureExtractor,
    layers: Sequence[int],
    feature_modes: Sequence[str],
    overwrite: bool = False,
) -> None:
    splits = load_split_dir(split_dir)
    model_commit = extractor.model_summary().get("_commit_hash")
    tokenizer_summary = extractor.tokenizer_summary()
    if not model_commit:
        raise RuntimeError("resolved model commit is unavailable")
    if not tokenizer_summary.get("tokenizer_commit"):
        raise RuntimeError("resolved tokenizer commit is unavailable")
    if not tokenizer_summary.get("chat_template_sha256"):
        raise RuntimeError("chat template fingerprint is unavailable")
    layers = normalize_layers(layers)
    if tuple(layers) != tuple(DEFAULT_LAYERS):
        raise ValueError(f"full extraction layers are locked to {DEFAULT_LAYERS}")
    feature_modes = [str(mode).strip() for mode in feature_modes if str(mode).strip()]
    specs = [parse_feature_spec(mode, default_k=extractor.config.default_k) for mode in feature_modes]
    if not specs:
        raise ValueError("at least one feature mode is required")

    out = Path(output_dir)
    _prepare_output_dir(out, overwrite=overwrite)
    incomplete_marker = out / ".incomplete"
    incomplete_marker.write_text("feature extraction in progress\n", encoding="utf-8")

    metadata = {
        **_runtime_metadata(),
        "artifact_schema_version": 2,
        "status": "in_progress",
        "extractor_config": asdict(extractor.config),
        "model_summary": extractor.model_summary(),
        "tokenizer_summary": extractor.tokenizer_summary(),
        "input_contract": INPUT_CONTRACT,
        "fingerprint": {
            "model_id": DEFAULT_MODEL_ID,
            "requested_revision": extractor.config.revision,
            "resolved_model_commit": extractor.model_summary().get("_commit_hash"),
            "tokenizer_commit": extractor.tokenizer_summary().get("tokenizer_commit"),
            "tokenizer_commit_source": extractor.tokenizer_summary().get("tokenizer_commit_source"),
            "chat_template_sha256": extractor.tokenizer_summary().get("chat_template_sha256"),
            "input_contract": INPUT_CONTRACT,
            "max_length": DEFAULT_MAX_LENGTH,
            "truncation_side": TRUNCATION_SIDE,
            "padding_side": PADDING_SIDE,
            "add_generation_prompt": ADD_GENERATION_PROMPT,
            "load_in_4bit": extractor.config.load_in_4bit,
            "torch_dtype": extractor.config.torch_dtype,
        },
        "layers": list(layers),
        "feature_modes": list(feature_modes),
        "feature_keys": [feature_cache_key(layer, spec.key) for layer in layers for spec in specs],
        "split_dir": str(Path(split_dir).resolve()),
    }
    metadata_path = out / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest: dict[str, Any] = {"artifact_schema_version": 2, "input_contract": INPUT_CONTRACT, "status": "in_progress", "splits": {}, "features": {}}
    try:
        for split in SPLITS:
            records = splits[split]
            split_out = out / split
            split_out.mkdir(parents=True, exist_ok=True)
            texts = [record.text for record in records]
            labels = np.array([record.label for record in records], dtype=np.int64)
            np.save(split_out / "labels.npy", labels)
            (split_out / "sample_ids.json").write_text(
                json.dumps([record.sample_id for record in records], ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            with (split_out / "records.jsonl").open("w", encoding="utf-8") as record_file:
                for record in records:
                    record_file.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")
            manifest["splits"][split] = {
                "records": len(records),
                "normal": int((labels == 0).sum()),
                "attack": int((labels == 1).sum()),
                "files": {
                    "labels.npy": _sha256_file(split_out / "labels.npy"),
                    "sample_ids.json": _sha256_file(split_out / "sample_ids.json"),
                    "records.jsonl": _sha256_file(split_out / "records.jsonl"),
                },
            }
            manifest["features"][split] = _stream_split_features(
                extractor,
                texts,
                split_out,
                layers,
                feature_modes,
            )

        manifest["status"] = "complete"
        metadata["status"] = "complete"
        metadata["extraction_runtime"] = {
            "requested_micro_batch": extractor.config.micro_batch,
            "effective_micro_batch": extractor.effective_micro_batch,
            "oom_retries": extractor.oom_retries,
        }
        (out / "feature_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        incomplete_marker.unlink()
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()