from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from . import EXTRACTOR_VERSION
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


class LlamaHiddenFeatureExtractor:
    def __init__(self, config: ExtractorConfig):
        self.config = config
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

    @torch.inference_mode()
    def extract(
        self,
        texts: Sequence[str],
        layers: Sequence[int],
        feature_modes: Sequence[str],
    ) -> dict[str, np.ndarray]:
        specs = [parse_feature_spec(mode, default_k=self.config.default_k) for mode in feature_modes]
        buffers: dict[str, list[np.ndarray]] = {}

        for start in tqdm(range(0, len(texts), self.config.batch_size), desc="Extract hidden features"):
            batch = list(texts[start : start + self.config.batch_size])
            chunk = self._extract_batch(batch, list(layers), specs)
            for key, value in chunk.items():
                buffers.setdefault(key, []).append(value)

        return {key: np.concatenate(parts, axis=0).astype(np.float32) for key, parts in buffers.items()}

    def _extract_batch(
        self,
        texts: Sequence[str],
        layers: list[int],
        specs: list[FeatureSpec],
    ) -> dict[str, np.ndarray]:
        micro_batch = max(1, self.config.micro_batch)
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
                captured[layer_idx] = out[0] if isinstance(out, tuple) else out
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
                outputs[key] = tensor.detach().cpu().numpy().astype(np.float32)

        del inputs, captured
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return outputs


def feature_cache_key(layer: int, feature_key: str) -> str:
    return f"layer{layer:02d}__{feature_key}"


def extract_split_dir(
    split_dir: str | Path,
    output_dir: str | Path,
    extractor: LlamaHiddenFeatureExtractor,
    layers: Sequence[int],
    feature_modes: Sequence[str],
) -> None:
    splits = load_split_dir(split_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    metadata = {
        "extractor_version": EXTRACTOR_VERSION,
        "extractor_config": asdict(extractor.config),
        "layers": list(layers),
        "feature_modes": list(feature_modes),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    for split in SPLITS:
        records = splits[split]
        split_out = out / split
        split_out.mkdir(parents=True, exist_ok=True)
        texts = [record.text for record in records]
        labels = np.array([record.label for record in records], dtype=np.int64)
        np.save(split_out / "labels.npy", labels)
        (split_out / "records.jsonl").write_text(
            "".join(json.dumps(record.to_json(), ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        features = extractor.extract(texts, layers=layers, feature_modes=feature_modes)
        for key, matrix in features.items():
            np.save(split_out / f"{key}.npy", matrix)
