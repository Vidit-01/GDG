from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pandas as pd
import torch

from residual_geometry.diagnostics import normalization_ablation_metrics
from residual_geometry.hooks import (
    ResidualStatsStore,
    get_input_device,
    get_transformer_blocks,
    move_to_device,
    parse_layers,
    register_residual_input_hooks,
)
from residual_geometry.metrics import compute_metrics_from_stats
from residual_geometry.moe import MoERouterStats
from residual_geometry.results import AnalysisResults


def analyze_model(
    model_name: str | torch.nn.Module | None = None,
    dataloader: Iterable[Any] | None = None,
    *,
    model: torch.nn.Module | None = None,
    max_tokens: int | None = 100_000,
    metrics: str | Sequence[str] | None = "default",
    diagnostics: Sequence[str] | None = None,
    layers: str | Sequence[int] = "all",
    hook_point: str = "residual_input",
    save_mode: str | None = None,
    save_dir: str | None = None,
    sample_limit: int = 512,
    novelty_k: int = 32,
    device: str | torch.device | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
    trust_remote_code: bool = False,
    output_router_logits: bool | str = "auto",
    run_name: str | None = None,
) -> AnalysisResults:
    """Analyze residual-stream covariance geometry for a transformer model.

    Parameters
    ----------
    model_name:
        Either a HuggingFace model id or an already loaded ``torch.nn.Module``.
        Passing the model object here is supported to match the rough API used
        in the paper workflow.
    dataloader:
        Iterable of batches. Dict batches with ``input_ids`` are preferred.
    model:
        Explicit loaded model. If supplied, it takes precedence over
        ``model_name``.
    max_tokens:
        Maximum token budget. Full batches are processed until this budget is
        reached; the recorded metadata reports the actual observed tokens.
    metrics:
        ``"default"``, ``None``, or ``[]`` computes the default spectral metrics.
        The list form is reserved for future metric subsets.
    diagnostics:
        Optional diagnostics. Currently supports ``"normalization_ablation"``.
    layers:
        ``"all"`` or a sequence of integer block indices.
    save_mode:
        ``None``, ``"json"``, ``"csv"``, or ``"bundle"``.
    save_dir:
        Output directory for saved artifacts.
    """

    if dataloader is None:
        raise ValueError("dataloader is required; pass tokenized batches for the model.")
    if hook_point != "residual_input":
        raise ValueError("Only hook_point='residual_input' is currently supported by analyze_model.")

    metric_names = _normalize_metrics(metrics)
    diagnostic_names = set(diagnostics or [])
    unknown_diagnostics = diagnostic_names - {"normalization_ablation"}
    if unknown_diagnostics:
        raise ValueError(f"Unknown diagnostics: {sorted(unknown_diagnostics)}")

    model_obj, model_id = _resolve_model(model_name, model, model_kwargs, trust_remote_code)
    model_obj.eval()

    input_device = torch.device(device) if device is not None else get_input_device(model_obj)
    if device is not None and not _has_device_map(model_obj):
        model_obj.to(input_device)

    blocks = get_transformer_blocks(model_obj)
    layer_ids = parse_layers(layers, len(blocks))
    store = ResidualStatsStore(sample_limit=sample_limit)
    handles = register_residual_input_hooks(blocks, layer_ids, store)

    router_stats = _make_router_stats(model_obj, len(blocks), output_router_logits)
    ask_router_logits = router_stats is not None and bool(output_router_logits)

    started = time.time()
    batches_seen = 0
    tokens_seen = 0

    try:
        with torch.no_grad():
            for batch in dataloader:
                if max_tokens is not None and tokens_seen >= max_tokens:
                    break
                batch_tokens = _count_tokens(batch)
                moved_batch = move_to_device(batch, input_device)
                outputs = _call_model(model_obj, moved_batch, output_router_logits=ask_router_logits)
                if router_stats is not None:
                    router_stats.update_from_outputs(outputs)
                batches_seen += 1
                tokens_seen += batch_tokens
    finally:
        for handle in handles:
            handle.remove()

    metrics_df, novelty_df, eigenvalues = compute_metrics_from_stats(
        store.stats,
        model_key=_safe_model_key(model_id),
        model_label=model_id,
        novelty_k=novelty_k,
        include_sample_metrics="sample" in metric_names or "default" in metric_names,
    )

    router_df = router_stats.to_frame() if router_stats is not None else pd.DataFrame()
    diagnostic_tables: dict[str, pd.DataFrame] = {}
    if "normalization_ablation" in diagnostic_names:
        diagnostic_tables["normalization_ablation"] = normalization_ablation_metrics(
            store.stats,
            model_key=_safe_model_key(model_id),
            model_label=model_id,
        )

    runtime_sec = time.time() - started
    metadata = {
        "model_id": model_id,
        "model_class": type(model_obj).__name__,
        "max_tokens": max_tokens,
        "tokens_observed": int(tokens_seen),
        "batches_observed": int(batches_seen),
        "num_blocks": len(blocks),
        "layers": layer_ids,
        "hook_point": hook_point,
        "sample_limit": sample_limit,
        "novelty_k": novelty_k,
        "metrics": sorted(metric_names),
        "diagnostics": sorted(diagnostic_names),
        "input_device": str(input_device),
        "runtime_sec": runtime_sec,
        "save_mode": save_mode,
        "run_name": run_name,
    }

    results = AnalysisResults(
        metrics=metrics_df,
        novelty=novelty_df,
        router=router_df,
        diagnostics=diagnostic_tables,
        eigenvalues=eigenvalues,
        metadata=metadata,
    )

    if save_mode is not None:
        results.save(save_dir=save_dir, save_mode=save_mode)

    return results


def _normalize_metrics(metrics: str | Sequence[str] | None) -> set[str]:
    if metrics is None or metrics == "default" or metrics == []:
        return {"default", "spectrum", "novelty", "sample"}
    if isinstance(metrics, str):
        return {metrics}
    metric_names = set(metrics)
    unknown = metric_names - {"default", "spectrum", "novelty", "sample", "router"}
    if unknown:
        raise ValueError(f"Unknown metrics: {sorted(unknown)}")
    return metric_names or {"default", "spectrum", "novelty", "sample"}


def _resolve_model(
    model_name: str | torch.nn.Module | None,
    model: torch.nn.Module | None,
    model_kwargs: Mapping[str, Any] | None,
    trust_remote_code: bool,
) -> tuple[torch.nn.Module, str]:
    if model is not None:
        return model, str(model_name or type(model).__name__)
    if isinstance(model_name, torch.nn.Module):
        return model_name, type(model_name).__name__
    if isinstance(model_name, str):
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise ImportError(
                "Install HuggingFace support with: python -m pip install -e '.[hf]'"
            ) from exc
        kwargs = {"trust_remote_code": trust_remote_code}
        kwargs.update(dict(model_kwargs or {}))
        loaded = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        return loaded, model_name
    raise ValueError("Pass either model_name=<hf id>, model_name=<model object>, or model=<model object>.")


def _has_device_map(model: torch.nn.Module) -> bool:
    return hasattr(model, "hf_device_map") and bool(getattr(model, "hf_device_map"))


def _make_router_stats(
    model: torch.nn.Module,
    num_layers: int,
    output_router_logits: bool | str,
) -> MoERouterStats | None:
    if output_router_logits is False:
        return None
    config = getattr(model, "config", None)
    if config is None:
        return None
    num_experts = getattr(config, "num_local_experts", getattr(config, "num_experts", None))
    if num_experts is None:
        return None
    top_k = int(getattr(config, "num_experts_per_tok", 2))
    return MoERouterStats(num_layers=num_layers, num_experts=int(num_experts), top_k=top_k)


def _call_model(model: torch.nn.Module, batch: Any, *, output_router_logits: bool) -> Any:
    extra = {"use_cache": False}
    if output_router_logits:
        extra["output_router_logits"] = True

    if isinstance(batch, Mapping):
        try:
            return model(**batch, **extra)
        except TypeError:
            try:
                return model(**batch, use_cache=False)
            except TypeError:
                return model(**batch)

    if isinstance(batch, tuple):
        try:
            return model(*batch, **extra)
        except TypeError:
            return model(*batch)

    if isinstance(batch, list):
        try:
            return model(*batch, **extra)
        except TypeError:
            return model(*batch)

    try:
        return model(batch, **extra)
    except TypeError:
        return model(batch)


def _count_tokens(batch: Any) -> int:
    if isinstance(batch, Mapping):
        input_ids = batch.get("input_ids")
        if isinstance(input_ids, torch.Tensor):
            return int(input_ids.numel())
        for value in batch.values():
            if isinstance(value, torch.Tensor):
                return int(value.shape[0])
        return 0
    if isinstance(batch, torch.Tensor):
        return int(batch.numel()) if batch.ndim <= 2 else int(batch.shape[0] * batch.shape[1])
    if isinstance(batch, (tuple, list)):
        for value in batch:
            if isinstance(value, torch.Tensor):
                return int(value.numel()) if value.ndim <= 2 else int(value.shape[0] * value.shape[1])
    return 0


def _safe_model_key(model_id: str) -> str:
    return (
        model_id.replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "_")
        .lower()
    )
