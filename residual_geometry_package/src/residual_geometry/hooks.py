from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from residual_geometry.online import RunningCovariance


class ResidualStatsStore:
    """Lazy per-layer streaming covariance store."""

    def __init__(self, *, sample_limit: int = 512, dtype: torch.dtype = torch.float32):
        self.sample_limit = sample_limit
        self.dtype = dtype
        self.stats: dict[int, RunningCovariance] = {}

    @torch.no_grad()
    def update(self, layer_idx: int, value: Any) -> None:
        tensor = first_tensor(value)
        if tensor is None or tensor.ndim < 2:
            return
        dim = int(tensor.shape[-1])
        stat = self.stats.get(layer_idx)
        if stat is None:
            stat = RunningCovariance(dim=dim, dtype=self.dtype, sample_limit=self.sample_limit)
            self.stats[layer_idx] = stat
        stat.update(tensor)


def register_residual_input_hooks(
    blocks: Sequence[torch.nn.Module],
    layers: Sequence[int],
    store: ResidualStatsStore,
) -> list[torch.utils.hooks.RemovableHandle]:
    handles: list[torch.utils.hooks.RemovableHandle] = []
    layer_set = set(layers)

    def make_hook(layer_idx: int):
        def hook(module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
            if inputs:
                store.update(layer_idx, inputs[0])

        return hook

    for idx, block in enumerate(blocks):
        if idx in layer_set:
            handles.append(block.register_forward_pre_hook(make_hook(idx)))
    return handles


def get_transformer_blocks(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Locate common transformer block containers."""

    candidates = [
        ("transformer", "h"),
        ("model", "layers"),
        ("gpt_neox", "layers"),
        ("decoder", "layers"),
    ]
    for parent_name, child_name in candidates:
        parent = getattr(model, parent_name, None)
        if parent is not None and hasattr(parent, child_name):
            return list(getattr(parent, child_name))

    for attr in ["layers", "blocks", "h"]:
        value = getattr(model, attr, None)
        if value is not None:
            return list(value)

    raise ValueError(
        f"Could not locate transformer blocks for {type(model).__name__}. "
        "Pass a model with .transformer.h, .model.layers, .gpt_neox.layers, .layers, or .blocks."
    )


def get_input_device(model: torch.nn.Module) -> torch.device:
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_layers(layers: str | Sequence[int], num_blocks: int) -> list[int]:
    if layers == "all":
        return list(range(num_blocks))
    if isinstance(layers, str):
        return [int(part.strip()) for part in layers.split(",") if part.strip()]
    out = [int(layer) for layer in layers]
    invalid = [layer for layer in out if layer < 0 or layer >= num_blocks]
    if invalid:
        raise ValueError(f"Layer indices out of range for {num_blocks} blocks: {invalid}")
    return out


def first_tensor(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, Mapping):
        for item in value.values():
            tensor = first_tensor(item)
            if tensor is not None:
                return tensor
    if isinstance(value, (tuple, list)):
        for item in value:
            tensor = first_tensor(item)
            if tensor is not None:
                return tensor
    return None


def move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    return value
