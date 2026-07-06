from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class FeatureSpec:
    raw: str
    mode: str
    k: int | None = None

    @property
    def key(self) -> str:
        return self.raw.replace(":", "_")


def parse_feature_spec(raw: str, default_k: int = 16) -> FeatureSpec:
    text = str(raw).strip().lower()
    if not text:
        raise ValueError("feature mode is empty")
    if default_k <= 0:
        raise ValueError("default_k must be positive")
    if ":" in text:
        mode, value = text.split(":", 1)
        try:
            k = int(value)
        except ValueError as exc:
            raise ValueError(f"feature mode {raw!r} has non-integer k value") from exc
        if k <= 0:
            raise ValueError(f"feature mode {raw!r} must use positive k")
        return FeatureSpec(raw=text, mode=mode, k=k)
    if text in {"mean_last_k", "mean_first_k", "delta_last_first", "concat_first_last_mean"}:
        return FeatureSpec(raw=f"{text}:{default_k}", mode=text, k=default_k)
    return FeatureSpec(raw=text, mode=text, k=None)


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(hidden.device)
    expanded = mask.unsqueeze(-1).to(dtype=hidden.dtype)
    return (hidden * expanded).sum(dim=1) / expanded.sum(dim=1).clamp(min=1)


def last_token(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(hidden.device)
    seq_lens = mask.sum(dim=1).clamp(min=1) - 1
    batch_idx = torch.arange(hidden.size(0), device=hidden.device)
    return hidden[batch_idx, seq_lens]


def first_k_mean(hidden: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    width = min(max(k, 1), hidden.size(1))
    return masked_mean(hidden[:, :width, :], mask.to(hidden.device)[:, :width])


def last_k_mean(hidden: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    mask = mask.to(hidden.device)
    outputs = []
    for row, row_mask in zip(hidden, mask):
        length = int(row_mask.sum().item())
        start = max(0, length - max(k, 1))
        outputs.append(row[start:length].mean(dim=0))
    return torch.stack(outputs, dim=0)


def max_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(hidden.device).bool()
    masked = hidden.masked_fill(~mask.unsqueeze(-1), torch.finfo(hidden.dtype).min)
    return masked.max(dim=1).values


def norm_stats(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mean = masked_mean(hidden.float(), mask)
    last = last_token(hidden.float(), mask)
    delta = last - mean
    token_norm = hidden.float().norm(dim=-1)
    mask_f = mask.to(hidden.device).float()
    norm_mean = (token_norm * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)
    centered = (token_norm - norm_mean.unsqueeze(1)) * mask_f
    norm_std = torch.sqrt((centered.square().sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)).clamp(min=0))
    cosine = F.cosine_similarity(last, mean, dim=-1)
    return torch.stack(
        [
            last.norm(dim=-1),
            mean.norm(dim=-1),
            cosine,
            delta.norm(dim=-1),
            norm_mean,
            norm_std,
        ],
        dim=1,
    )


def pool_feature(hidden: torch.Tensor, mask: torch.Tensor, spec: FeatureSpec) -> torch.Tensor:
    hidden_f = hidden.float()
    mean = masked_mean(hidden_f, mask)
    last = last_token(hidden_f, mask)

    if spec.mode in {"last_only", "no_pooling", "no_pooling_last_token"}:
        return last
    if spec.mode in {"mean_all", "mean_only"}:
        return mean
    if spec.mode == "delta_last_mean":
        return last - mean
    if spec.mode == "delta_mean_last":
        return mean - last
    if spec.mode == "mean_last_k":
        return last_k_mean(hidden_f, mask, spec.k or 16)
    if spec.mode == "mean_first_k":
        return first_k_mean(hidden_f, mask, spec.k or 16)
    if spec.mode == "max_pool_all":
        return max_pool(hidden_f, mask)
    if spec.mode == "delta_last_first":
        return last - first_k_mean(hidden_f, mask, spec.k or 16)
    if spec.mode == "concat_last_mean":
        return torch.cat([last, mean], dim=1)
    if spec.mode == "concat_last_mean_delta":
        return torch.cat([last, mean, last - mean], dim=1)
    if spec.mode == "concat_first_last_mean":
        first = first_k_mean(hidden_f, mask, spec.k or 16)
        return torch.cat([first, last, mean], dim=1)
    if spec.mode == "norm_stats":
        return norm_stats(hidden_f, mask)
    raise ValueError(f"Unknown feature mode: {spec.raw}")


def pool_many(hidden: torch.Tensor, mask: torch.Tensor, specs: list[FeatureSpec]) -> dict[str, torch.Tensor]:
    if not specs:
        raise ValueError("at least one feature spec is required")
    return {spec.key: pool_feature(hidden, mask, spec) for spec in specs}
