from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import metadata as package_metadata
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from . import EXTRACTOR_VERSION, __version__
from .data import SPLITS, load_split_dir
from .features import FeatureSpec, parse_feature_spec, pool_many


@dataclass
class ExtractorConfig:
    model_id: str = "meta-llama/Meta-Llama-3-8B"
    max_length: int = 1024
    batch_size: int = 2
    micro_batch: int = 1
    load_in_4bit: bool = True
    torch_dtype: str = "float16"
    trust_remote_code: bool = True
    default_k: int = 16

    def validate(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id is empty")
        if self.max_length <= 0:
            raise ValueError("max_length must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.micro_batch <= 0:
            raise ValueError("micro_batch must be positive")
        if self.default_k <= 0:
            raise ValueError("default_k must be positive")
        if self.torch_dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("torch_dtype must be float16, bfloat16, or float32")


class LlamaHiddenFeatureExtractor:
    def __init__(self, config: ExtractorConfig):
        self.config = config
        self.config.validate()
        self.tokenizer = None
        self.model = None
        self._load()

    def _load(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id,
            trust_remote_code=self.config.trust_remote_code,
        )
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        kwargs = {
            "device_map": "auto",
            "trust_remote_code": self.config.trust_remote_code,
        }
        if self.config.load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            kwargs["torch_dtype"] = self._dtype()

        self.model = AutoModelForCausalLM.from_pretrained(self.config.model_id, **kwargs)
        self.model.eval()

    def _dtype(self) -> torch.dtype:
        value = str(self.config.torch_dtype).lower()
        if value == "bfloat16":
            return torch.bfloat16
        if value == "float32":
            return torch.float32
        return torch.float16

    def _device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _decoder_layers(self):
        candidates = [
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
            "architectures",
            "model_type",
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "max_position_embeddings",
            "vocab_size",
            "hidden_act",
            "rms_norm_eps",
            "rope_theta",
            "tie_word_embeddings",
        ]
        return {key: getattr(cfg, key, None) for key in keys}

    def tokenizer_summary(self) -> dict[str, object]:
        return {
            "class": type(self.tokenizer).__name__,
            "vocab_size": getattr(self.tokenizer, "vocab_size", None),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "padding_side": self.tokenizer.padding_side,
        }

    @torch.inference_mode()
    def extract(
        self,
        texts: Sequence[str],
        layers: Sequence[int],
        feature_modes: Sequence[str],
    ) -> dict[str, np.ndarray]:
        if not texts:
            raise ValueError("cannot extract features for an empty text sequence")
        layers = normalize_layers(layers)
        specs = [parse_feature_spec(mode, default_k=self.config.default_k) for mode in feature_modes]
        if not specs:
            raise ValueError("at least one feature mode is required")

        buffers: dict[str, list[np.ndarray]] = {}
        for start in tqdm(range(0, len(texts), self.config.batch_size), desc="Extract hidden features"):
            batch = list(texts[start : start + self.config.batch_size])
            chunk = self._extract_batch(batch, layers, specs)
            for key, value in chunk.items():
                buffers.setdefault(key, []).append(value)

        return {key: np.concatenate(parts, axis=0).astype(np.float32) for key, parts in buffers.items()}

    def _extract_batch(
        self,
        texts: Sequence[str],
        layers: list[int],
        specs: list[FeatureSpec],
    ) -> dict[str, np.ndarray]:
        micro_batch = max(1, min(self.config.micro_batch, len(texts)))
        while True:
            try:
                merged: dict[str, list[np.ndarray]] = {}
                for start in range(0, len(texts), micro_batch):
                    chunk = self._extract_micro(texts[start : start + micro_batch], layers, specs)
                    for key, value in chunk.items():
                        merged.setdefault(key, []).append(value)
                return {key: np.concatenate(parts, axis=0) for key, parts in merged.items()}
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or micro_batch <= 1:
                    raise
                micro_batch = max(1, micro_batch // 2)
                self.config.micro_batch = micro_batch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def _extract_micro(
        self,
        texts: Sequence[str],
        layers: list[int],
        specs: list[FeatureSpec],
    ) -> dict[str, np.ndarray]:
        decoder_layers = self._decoder_layers()
        for layer in layers:
            if layer < 0 or layer >= len(decoder_layers):
                raise IndexError(f"target layer {layer} out of range [0, {len(decoder_layers) - 1}]")

        inputs = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors="pt",
        )
        inputs = {key: value.to(self._device()) for key, value in inputs.items()}

        captured: dict[int, torch.Tensor] = {}
        handles = []

        def make_hook(layer_idx: int):
            def _hook(_module, _inp, out):
                value = out[0] if isinstance(out, tuple) else out
                captured[layer_idx] = value.detach()
            return _hook

        for layer in layers:
            handles.append(decoder_layers[layer].register_forward_hook(make_hook(layer)))

        try:
            _ = self.model(**inputs, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()

        if len(captured) != len(layers):
            missing = sorted(set(layers) - set(captured))
            raise RuntimeError(f"Hook did not capture layers: {missing}")

        outputs: dict[str, np.ndarray] = {}
        mask = inputs["attention_mask"]
        for layer in layers:
            pooled = pool_many(captured[layer], mask.to(captured[layer].device), specs)
            for feature_key, tensor in pooled.items():
                key = feature_cache_key(layer, feature_key)
                array = tensor.detach().cpu().numpy().astype(np.float32)
                if array.shape[0] != len(texts):
                    raise RuntimeError(f"feature {key} row count mismatch: {array.shape[0]} != {len(texts)}")
                if not np.isfinite(array).all():
                    raise RuntimeError(f"feature {key} contains NaN or infinite values")
                outputs[key] = array

        del inputs, captured
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return outputs


def feature_cache_key(layer: int, feature_key: str) -> str:
    return f"layer{layer:02d}__{feature_key}"


def normalize_layers(layers: Sequence[int]) -> list[int]:
    normalized = sorted(dict.fromkeys(int(layer) for layer in layers))
    if not normalized:
        raise ValueError("at least one layer is required")
    if normalized[0] < 0:
        raise ValueError("layer indexes must be non-negative")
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


def extract_split_dir(
    split_dir: str | Path,
    output_dir: str | Path,
    extractor: LlamaHiddenFeatureExtractor,
    layers: Sequence[int],
    feature_modes: Sequence[str],
    overwrite: bool = False,
) -> None:
    splits = load_split_dir(split_dir)
    out = Path(output_dir)
    _prepare_output_dir(out, overwrite=overwrite)

    layers = normalize_layers(layers)
    feature_modes = [str(mode).strip() for mode in feature_modes if str(mode).strip()]
    specs = [parse_feature_spec(mode, default_k=extractor.config.default_k) for mode in feature_modes]
    if not specs:
        raise ValueError("at least one feature mode is required")

    metadata = {
        **_runtime_metadata(),
        "extractor_config": asdict(extractor.config),
        "model_summary": extractor.model_summary(),
        "tokenizer_summary": extractor.tokenizer_summary(),
        "layers": list(layers),
        "feature_modes": list(feature_modes),
        "feature_keys": [feature_cache_key(layer, spec.key) for layer in layers for spec in specs],
        "split_dir": str(Path(split_dir).resolve()),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest: dict[str, Any] = {"splits": {}, "features": {}}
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
        (split_out / "records.jsonl").write_text(
            "".join(json.dumps(record.to_json(), ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        features = extractor.extract(texts, layers=layers, feature_modes=feature_modes)
        manifest["splits"][split] = {
            "records": len(records),
            "normal": int((labels == 0).sum()),
            "attack": int((labels == 1).sum()),
        }
        manifest["features"].setdefault(split, {})
        for key, matrix in features.items():
            if matrix.shape[0] != len(records):
                raise RuntimeError(f"{split}/{key}: row count mismatch")
            if matrix.ndim != 2:
                raise RuntimeError(f"{split}/{key}: feature matrix must be 2D, got shape={matrix.shape}")
            if not np.isfinite(matrix).all():
                raise RuntimeError(f"{split}/{key}: feature matrix contains NaN or infinite values")
            np.save(split_out / f"{key}.npy", matrix.astype(np.float32))
            manifest["features"][split][key] = {
                "shape": list(matrix.shape),
                "dtype": "float32",
            }

    (out / "feature_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
