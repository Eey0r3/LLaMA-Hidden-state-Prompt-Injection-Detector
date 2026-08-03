from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


_ALLOWED = {
    "last_only",
    "mean_all",
    "mean_last_k:16",
    "max_pool_all",
    "concat_last_mean",
    "norm_stats",
}


@dataclass(frozen=True)
class FeatureSpec:
    raw: str
    mode: str
    k: int | None = None

    @property
    def key(self) -> str:
        return self.raw.replace(":", "_")


def parse_feature_spec(raw: str, default_k: int = 16) -> FeatureSpec:
    del default_k
    text = str(raw).strip().casefold()
    if text not in _ALLOWED:
        raise ValueError(f"unsupported locked baseline feature mode: {raw!r}")
    if text == "mean_last_k:16":
        return FeatureSpec(raw=text, mode="mean_last_k", k=16)
    return FeatureSpec(raw=text, mode=text)


def _mask(mask: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    value = mask.to(hidden.device).bool()
    if value.ndim != 2 or hidden.ndim != 3 or value.shape != hidden.shape[:2]:
        raise ValueError("attention mask and hidden-state shapes are incompatible")
    if not value.any(dim=1).all():
        raise ValueError("every row must contain at least one non-padding token")
    return value


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    selected = _mask(mask, hidden)
    weights = selected.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1)


def last_token(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    selected = _mask(mask, hidden)
    lengths = selected.sum(dim=1).long()
    rows = torch.arange(hidden.size(0), device=hidden.device)
    return hidden[rows, lengths - 1]


def last_k_mean(hidden: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0:
        raise ValueError("k must be positive")
    selected = _mask(mask, hidden)
    lengths = selected.sum(dim=1).long()
    starts = (lengths - k).clamp(min=0)
    positions = torch.arange(hidden.size(1), device=hidden.device).unsqueeze(0)
    tail_mask = selected & (positions >= starts.unsqueeze(1)) & (positions < lengths.unsqueeze(1))
    return masked_mean(hidden, tail_mask)


def max_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    selected = _mask(mask, hidden)
    masked = hidden.masked_fill(~selected.unsqueeze(-1), torch.finfo(hidden.dtype).min)
    return masked.max(dim=1).values


def _norm_stats(
    hidden: torch.Tensor,
    mask: torch.Tensor,
    mean: torch.Tensor,
    last: torch.Tensor,
) -> torch.Tensor:
    selected = _mask(mask, hidden)
    token_norm = hidden.norm(dim=-1)
    mask_f = selected.to(hidden.dtype)
    norm_mean = (token_norm * mask_f).sum(dim=1) / mask_f.sum(dim=1)
    centered = (token_norm - norm_mean.unsqueeze(1)) * mask_f
    norm_std = torch.sqrt(centered.square().sum(dim=1) / mask_f.sum(dim=1))
    delta = last - mean
    return torch.stack(
        (
            last.norm(dim=-1),
            mean.norm(dim=-1),
            F.cosine_similarity(last, mean, dim=-1),
            delta.norm(dim=-1),
            norm_mean,
            norm_std,
        ),
        dim=1,
    )


def pool_many(
    hidden: torch.Tensor,
    mask: torch.Tensor,
    specs: list[FeatureSpec],
) -> dict[str, torch.Tensor]:
    if not specs:
        raise ValueError("at least one feature mode is required")
    hidden_f = hidden.float()
    mean = masked_mean(hidden_f, mask)
    last = last_token(hidden_f, mask)
    cache: dict[str, torch.Tensor] = {}
    output: dict[str, torch.Tensor] = {}
    for spec in specs:
        if spec.mode == "last_only":
            value = last
        elif spec.mode == "mean_all":
            value = mean
        elif spec.mode == "mean_last_k":
            value = cache.setdefault("last_16", last_k_mean(hidden_f, mask, 16))
        elif spec.mode == "max_pool_all":
            value = cache.setdefault("max", max_pool(hidden_f, mask))
        elif spec.mode == "concat_last_mean":
            value = torch.cat((last, mean), dim=1)
        elif spec.mode == "norm_stats":
            value = _norm_stats(hidden_f, mask, mean, last)
        else:
            raise ValueError(f"unsupported feature mode: {spec.raw}")
        output[spec.key] = value
    return output


def pool_feature(hidden: torch.Tensor, mask: torch.Tensor, spec: FeatureSpec) -> torch.Tensor:
    return pool_many(hidden, mask, [spec])[spec.key]
