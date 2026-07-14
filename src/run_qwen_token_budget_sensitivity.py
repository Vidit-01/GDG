from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "sensitivity" / "qwen2_5_7b_token_budget"
FIG_DIR = OUT_DIR / "figures"
for directory in (OUT_DIR, FIG_DIR):
    directory.mkdir(parents=True, exist_ok=True)

DATASET_NAME = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-103-v1"
DATASET_SPLIT = "validation"


@dataclass(frozen=True)
class SensitivitySpec:
    model_key: str = "qwen2_5_7b"
    model_label: str = "Qwen2.5-7B base"
    hf_id: str = "Qwen/Qwen2.5-7B"
    seq_len: int = 512
    batch_size: int = 1
    sample_limit: int = 512
    cov_dtype: str = "torch.float32"


class RunningCovariance:
    def __init__(self, dim: int, dtype: torch.dtype = torch.float32, sample_limit: int = 512):
        self.dim = dim
        self.n = 0
        self.mean = torch.zeros(dim, dtype=dtype, device="cpu")
        self.m2 = torch.zeros((dim, dim), dtype=dtype, device="cpu")
        self.sample_limit = sample_limit
        self._sample_chunks: list[torch.Tensor] = []
        self._sample_n = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.detach().reshape(-1, self.dim).to(device="cpu", dtype=self.mean.dtype)
        if x.numel() == 0:
            return

        if self._sample_n < self.sample_limit:
            take = min(self.sample_limit - self._sample_n, x.shape[0])
            self._sample_chunks.append(x[:take].clone())
            self._sample_n += take

        batch_n = x.shape[0]
        batch_mean = x.mean(dim=0)
        xc = x - batch_mean
        batch_m2 = xc.T @ xc

        if self.n == 0:
            self.n = batch_n
            self.mean = batch_mean
            self.m2 = batch_m2
            return

        total_n = self.n + batch_n
        delta = batch_mean - self.mean
        self.m2 = self.m2 + batch_m2 + torch.outer(delta, delta) * (self.n * batch_n / total_n)
        self.mean = self.mean + delta * (batch_n / total_n)
        self.n = total_n

    def covariance(self) -> torch.Tensor:
        if self.n < 2:
            raise ValueError("Need at least two observations for covariance.")
        return self.m2 / (self.n - 1)


def metric_from_eigenvalues(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    values = np.maximum(values, 0.0)
    total = values.sum()
    d = len(values)
    if total <= 0:
        return {
            "d_pr": math.nan,
            "d_pr_norm": math.nan,
            "d_entropy": math.nan,
            "d_entropy_norm": math.nan,
            "top1_share": math.nan,
            "top10_share": math.nan,
            "top32_share": math.nan,
            "k90": -1,
            "k95": -1,
        }

    p = values / total
    csum = np.cumsum(p)
    d_pr = (total**2) / np.square(values).sum()
    nz = p[p > 0]
    d_entropy = float(np.exp(-(nz * np.log(nz)).sum()))
    return {
        "d_pr": float(d_pr),
        "d_pr_norm": float(d_pr / d),
        "d_entropy": d_entropy,
        "d_entropy_norm": float(d_entropy / d),
        "top1_share": float(p[:1].sum()),
        "top10_share": float(p[:10].sum()),
        "top32_share": float(p[:32].sum()),
        "k90": int(np.searchsorted(csum, 0.90) + 1),
        "k95": int(np.searchsorted(csum, 0.95) + 1),
    }


def build_token_batches(
    tokenizer: Any,
    texts: list[str],
    token_budget: int,
    seq_len: int,
    batch_size: int,
) -> list[dict[str, torch.Tensor]]:
    token_ids: list[int] = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        token_ids.extend(ids)
        if len(token_ids) >= token_budget + seq_len:
            break

    usable = min(len(token_ids), token_budget)
    usable = (usable // seq_len) * seq_len
    arr = torch.tensor(token_ids[:usable], dtype=torch.long).view(-1, seq_len)

    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, arr.shape[0], batch_size):
        input_ids = arr[start : start + batch_size]
        batches.append({"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)})
    return batches


def get_transformer_blocks(model: torch.nn.Module) -> list[torch.nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return list(model.gpt_neox.layers)
    raise ValueError(f"Could not find transformer blocks for {type(model)}.")


def get_hidden_size(model: torch.nn.Module) -> int:
    for attr in ("hidden_size", "n_embd", "d_model"):
        value = getattr(model.config, attr, None)
        if value is not None:
            return int(value)
    raise ValueError("Could not infer hidden size from model config.")


def get_input_device(model: torch.nn.Module) -> torch.device:
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def register_residual_input_hooks(
    blocks: list[torch.nn.Module],
    stats: list[RunningCovariance],
) -> list[torch.utils.hooks.RemovableHandle]:
    handles = []

    def make_hook(layer_idx: int):
        def hook(_module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
            if inputs:
                stats[layer_idx].update(inputs[0])

        return hook

    for layer_idx, block in enumerate(blocks):
        handles.append(block.register_forward_pre_hook(make_hook(layer_idx)))
    return handles


def load_texts() -> list[str]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Install dataset support first: pip install datasets") from exc

    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split=DATASET_SPLIT)
    return [row["text"].strip() for row in dataset if row.get("text") and row["text"].strip()]


def run_budget(
    spec: SensitivitySpec,
    token_budget: int,
    texts: list[str],
    dtype: torch.dtype,
) -> None:
    run_name = f"{spec.model_key}_{token_budget // 1000}k"
    metrics_path = OUT_DIR / f"{run_name}_metrics.csv"
    eigen_path = OUT_DIR / f"{run_name}_eigenvalues.npz"
    metadata_path = OUT_DIR / f"{run_name}_metadata.json"
    if metrics_path.exists() and eigen_path.exists() and metadata_path.exists():
        print(f"[skip] {run_name}: existing artifacts found")
        return

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Install model support first: "
            "pip install torch transformers accelerate safetensors"
        ) from exc

    print(f"\n=== {spec.model_label}: requested token budget {token_budget:,} ===")
    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    batches = build_token_batches(tokenizer, texts, token_budget, spec.seq_len, spec.batch_size)
    print(f"Built {len(batches):,} batches, observed tokens will be {len(batches) * spec.seq_len:,}")

    model_kwargs: dict[str, Any] = {
        "torch_dtype": dtype if torch.cuda.is_available() else torch.float32,
        "low_cpu_mem_usage": True,
    }
    if torch.cuda.is_available():
        model_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **model_kwargs)
    model.eval()

    blocks = get_transformer_blocks(model)
    hidden_size = get_hidden_size(model)
    input_device = get_input_device(model)
    stats = [RunningCovariance(hidden_size, sample_limit=spec.sample_limit) for _ in blocks]
    handles = register_residual_input_hooks(blocks, stats)

    try:
        with torch.no_grad():
            for batch_idx, batch in enumerate(batches):
                batch = {key: value.to(input_device) for key, value in batch.items()}
                model(**batch, use_cache=False)
                if (batch_idx + 1) % 25 == 0 or batch_idx == len(batches) - 1:
                    print(f"  batch {batch_idx + 1:04d}/{len(batches):04d}; tokens/layer={stats[0].n:,}")
    finally:
        for handle in handles:
            handle.remove()

    metric_rows = []
    eigenvalues: dict[str, np.ndarray] = {}
    for layer_idx, stat in enumerate(stats):
        print(f"  eigendecomposition layer {layer_idx:02d}/{len(stats) - 1:02d}")
        values, _vectors = torch.linalg.eigh(stat.covariance())
        values_np = torch.flip(values, dims=[0]).clamp_min(0).cpu().numpy().astype(np.float32)
        eigenvalues[f"layer_{layer_idx:02d}"] = values_np
        row: dict[str, Any] = {
            "run_name": run_name,
            "model_key": spec.model_key,
            "model_label": spec.model_label,
            "requested_token_budget": token_budget,
            "observed_tokens": int(stat.n),
            "seq_len": spec.seq_len,
            "batch_size": spec.batch_size,
            "layer": layer_idx,
            "num_layers": len(stats),
            "layer_norm_depth": layer_idx / max(len(stats) - 1, 1),
            "hidden_dim": hidden_size,
        }
        row.update(metric_from_eigenvalues(values_np))
        metric_rows.append(row)

    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
    np.savez_compressed(eigen_path, **eigenvalues)
    metadata = {
        **asdict(spec),
        "run_name": run_name,
        "requested_token_budget": token_budget,
        "observed_tokens_per_layer": int(stats[0].n),
        "num_layers": len(stats),
        "hidden_size": hidden_size,
        "dtype": str(dtype),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "runtime_sec": time.time() - started,
        "dataset_name": DATASET_NAME,
        "dataset_config": DATASET_CONFIG,
        "dataset_split": DATASET_SPLIT,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    del model, tokenizer, stats
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def normalized_spectrum(values: np.ndarray) -> np.ndarray:
    values = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    total = values.sum()
    if total <= 0:
        return np.zeros_like(values, dtype=np.float64)
    return values / total


def compare_to_reference(reference_budget: int) -> pd.DataFrame:
    metric_files = sorted(OUT_DIR.glob(f"{SensitivitySpec().model_key}_*k_metrics.csv"))
    metrics = pd.concat([pd.read_csv(path) for path in metric_files], ignore_index=True)
    metrics.to_csv(OUT_DIR / "all_budget_metrics.csv", index=False)

    rows = []
    ref_run_name = f"{SensitivitySpec().model_key}_{reference_budget // 1000}k"
    ref_eigen = np.load(OUT_DIR / f"{ref_run_name}_eigenvalues.npz")
    for run_name in sorted(metrics["run_name"].unique()):
        eigen = np.load(OUT_DIR / f"{run_name}_eigenvalues.npz")
        run_metrics = metrics[metrics["run_name"] == run_name]
        for _idx, row in run_metrics.iterrows():
            layer = int(row["layer"])
            key = f"layer_{layer:02d}"
            spectrum = normalized_spectrum(eigen[key])
            ref_spectrum = normalized_spectrum(ref_eigen[key])
            ref_row = metrics[(metrics["run_name"] == ref_run_name) & (metrics["layer"] == layer)].iloc[0]
            rows.append(
                {
                    "run_name": run_name,
                    "requested_token_budget": int(row["requested_token_budget"]),
                    "observed_tokens": int(row["observed_tokens"]),
                    "reference_run_name": ref_run_name,
                    "layer": layer,
                    "spectrum_l1_vs_reference": float(np.abs(spectrum - ref_spectrum).sum()),
                    "top1_share_delta_vs_reference": float(row["top1_share"] - ref_row["top1_share"]),
                    "d_pr_norm_delta_vs_reference": float(row["d_pr_norm"] - ref_row["d_pr_norm"]),
                    "k90_delta_vs_reference": int(row["k90"] - ref_row["k90"]),
                    "k95_delta_vs_reference": int(row["k95"] - ref_row["k95"]),
                }
            )
    stability = pd.DataFrame(rows)
    stability.to_csv(OUT_DIR / "budget_stability_vs_300k.csv", index=False)
    return metrics


def plot_metric_overlays(metrics: pd.DataFrame) -> None:
    for metric, ylabel, scale in (
        ("d_pr_norm", "D_PR / hidden dim", "log"),
        ("top1_share", "Top-1 variance share", "linear"),
        ("top32_share", "Top-32 variance share", "linear"),
        ("k90", "Components for 90% variance", "log"),
    ):
        fig, ax = plt.subplots(figsize=(9, 5))
        for budget, group in metrics.groupby("requested_token_budget"):
            group = group.sort_values("layer")
            ax.plot(group["layer"], group[metric], marker="o", ms=3, lw=1.8, label=f"{budget // 1000}k")
        ax.set_xlabel("Layer")
        ax.set_ylabel(ylabel)
        ax.set_yscale(scale)
        ax.set_title(f"Qwen2.5-7B token-budget sensitivity: {ylabel}")
        ax.grid(True, alpha=0.25)
        ax.legend(title="Requested tokens")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"{metric}_by_budget.png", dpi=240, bbox_inches="tight")
        plt.close(fig)


def plot_spectrum_overlays(layers: list[int]) -> None:
    eigen_files = sorted(OUT_DIR.glob(f"{SensitivitySpec().model_key}_*k_eigenvalues.npz"))
    for layer in layers:
        key = f"layer_{layer:02d}"
        fig, ax = plt.subplots(figsize=(9, 5))
        for path in eigen_files:
            budget_label = path.stem.replace(f"{SensitivitySpec().model_key}_", "").replace("_eigenvalues", "")
            values = normalized_spectrum(np.load(path)[key])
            ranks = np.arange(1, len(values) + 1)
            ax.plot(ranks[:200], values[:200], lw=1.8, label=budget_label)
        ax.set_xlabel("Eigenvalue rank")
        ax.set_ylabel("Variance share")
        ax.set_yscale("log")
        ax.set_title(f"Qwen2.5-7B covariance spectrum, layer {layer}")
        ax.grid(True, alpha=0.25)
        ax.legend(title="Requested tokens")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"spectrum_layer_{layer:02d}_by_budget.png", dpi=240, bbox_inches="tight")
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Qwen2.5-7B residual covariance token-budget sensitivity analysis."
    )
    parser.add_argument("--budgets", type=int, nargs="+", default=[75_000, 150_000, 300_000])
    parser.add_argument("--reference-budget", type=int, default=300_000)
    parser.add_argument("--spectrum-layers", type=int, nargs="+", default=[0, 4, 5, 10, 20, 27])
    parser.add_argument("--skip-runs", action="store_true", help="Only rebuild comparison CSVs and plots from saved runs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = SensitivitySpec()
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    texts = [] if args.skip_runs else load_texts()

    if not args.skip_runs:
        for budget in args.budgets:
            run_budget(spec, token_budget=budget, texts=texts, dtype=dtype)

    metrics = compare_to_reference(reference_budget=args.reference_budget)
    plot_metric_overlays(metrics)
    plot_spectrum_overlays(args.spectrum_layers)
    print(f"\nWrote sensitivity artifacts to: {OUT_DIR}")


if __name__ == "__main__":
    main()
