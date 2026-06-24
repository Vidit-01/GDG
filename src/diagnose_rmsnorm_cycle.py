from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from diagnose_rank1_collapse import (
    MODEL_SPECS,
    CaptureStore,
    ModelDiagSpec,
    build_batches,
    first_tensor,
    get_blocks,
    get_input_device,
    load_texts,
    natural_sort_key,
    parse_layers,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "data" / "diagnostics" / "rmsnorm_cycle"
STAGE_ORDER = ["input_local", "input_norm", "attn_out", "post_attn_norm", "mlp_out", "block_output"]


def register_cycle_hooks(blocks: List[torch.nn.Module], layers: Iterable[int], store: CaptureStore):
    handles = []
    layer_set = set(layers)

    def pre_hook(name: str):
        def hook(module, inputs):
            if inputs:
                store.add(name, inputs[0])

        return hook

    def out_hook(name: str):
        def hook(module, inputs, output):
            store.add(name, output)

        return hook

    for i, block in enumerate(blocks):
        if i not in layer_set:
            continue
        handles.append(block.register_forward_pre_hook(pre_hook(f"L{i:02d}_input_local")))
        handles.append(block.register_forward_hook(out_hook(f"L{i:02d}_block_output")))
        for attr, label in [
            ("input_layernorm", "input_norm"),
            ("self_attn", "attn_out"),
            ("post_attention_layernorm", "post_attn_norm"),
            ("mlp", "mlp_out"),
            ("ln_1", "input_norm"),
            ("attn", "attn_out"),
            ("ln_2", "post_attn_norm"),
        ]:
            if hasattr(block, attr):
                handles.append(getattr(block, attr).register_forward_hook(out_hook(f"L{i:02d}_{label}")))
    return handles


def centered_top_pc(x: torch.Tensor, metric_device: str) -> torch.Tensor:
    device = torch.device(metric_device if metric_device == "cuda" and torch.cuda.is_available() else "cpu")
    x = x.to(device=device, dtype=torch.float32)
    x = x - x.mean(dim=0, keepdim=True)
    if x.shape[0] >= x.shape[1]:
        _, _, vh = torch.linalg.svd(x, full_matrices=False)
        v = vh[0]
    else:
        cov = x.T @ x
        vals, vecs = torch.linalg.eigh(cov)
        v = vecs[:, -1]
    return torch.nn.functional.normalize(v.detach().cpu(), dim=0)


def variance_along(x: torch.Tensor, direction: torch.Tensor) -> float:
    x = x.float()
    direction = direction.to(dtype=torch.float32)
    centered = x - x.mean(dim=0, keepdim=True)
    proj = centered @ direction
    return float(proj.var(unbiased=False).item())


def total_variance(x: torch.Tensor) -> float:
    centered = x.float() - x.float().mean(dim=0, keepdim=True)
    return float(centered.pow(2).sum(dim=1).mean().item())


def stage_from_capture(name: str) -> str:
    m = re.match(r"L\d+_(.*)", name)
    return m.group(1) if m else name


def layer_from_capture(name: str) -> int:
    m = re.match(r"L(\d+)_", name)
    return int(m.group(1)) if m else -1


def random_direction_stats(
    x_raw: torch.Tensor,
    x_norm: torch.Tensor,
    dominant: torch.Tensor,
    num_random: int,
    seed: int,
) -> Dict[str, float]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    d = dominant.numel()
    raw_v = variance_along(x_raw, dominant)
    norm_v = variance_along(x_norm, dominant)
    v_ratio = norm_v / raw_v if raw_v > 0 else float("nan")

    ratios = []
    raw_vars = []
    norm_vars = []
    for _ in range(num_random):
        r = torch.randn(d, generator=gen)
        r = torch.nn.functional.normalize(r, dim=0)
        raw_r = variance_along(x_raw, r)
        norm_r = variance_along(x_norm, r)
        if raw_r > 0:
            ratios.append(norm_r / raw_r)
        raw_vars.append(raw_r)
        norm_vars.append(norm_r)

    ratios_arr = np.asarray(ratios, dtype=float)
    return {
        "raw_var_top_pc": raw_v,
        "norm_var_top_pc": norm_v,
        "compression_ratio_top_pc": v_ratio,
        "raw_var_random_mean": float(np.mean(raw_vars)),
        "norm_var_random_mean": float(np.mean(norm_vars)),
        "compression_ratio_random_mean": float(np.mean(ratios_arr)) if ratios else float("nan"),
        "compression_ratio_random_p05": float(np.quantile(ratios_arr, 0.05)) if ratios else float("nan"),
        "compression_ratio_random_p95": float(np.quantile(ratios_arr, 0.95)) if ratios else float("nan"),
        "specificity_vs_random": float(v_ratio / np.mean(ratios_arr)) if ratios and np.mean(ratios_arr) != 0 else float("nan"),
    }


def power_iteration_top_left_singular(
    weight: torch.Tensor,
    iterations: int,
    metric_device: str,
    seed: int,
) -> Dict[str, Any]:
    device = torch.device(metric_device if metric_device == "cuda" and torch.cuda.is_available() else "cpu")
    w = weight.detach().to(device=device, dtype=torch.float32)
    out_dim = w.shape[0]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    u = torch.randn(out_dim, device=device, generator=gen)
    u = torch.nn.functional.normalize(u, dim=0)
    for _ in range(iterations):
        v = torch.mv(w.T, u)
        v = torch.nn.functional.normalize(v, dim=0)
        u = torch.mv(w, v)
        u = torch.nn.functional.normalize(u, dim=0)
    wtv = torch.mv(w.T, u)
    sigma = float(torch.linalg.vector_norm(wtv).item())
    fro_sq = float(w.pow(2).sum().item())
    return {
        "top_output_direction": u.detach().cpu(),
        "top_singular_value": sigma,
        "frobenius_sq": fro_sq,
        "top1_weight_energy_share": (sigma**2 / fro_sq) if fro_sq > 0 else float("nan"),
        "stable_rank_lower_bound_from_top1": (fro_sq / sigma**2) if sigma > 0 else float("nan"),
    }


def get_down_proj(block: torch.nn.Module) -> Optional[torch.nn.Module]:
    mlp = getattr(block, "mlp", None)
    if mlp is None:
        return None
    for attr in ["down_proj", "dense_4h_to_h", "c_proj"]:
        if hasattr(mlp, attr):
            module = getattr(mlp, attr)
            if hasattr(module, "weight"):
                return module
    return None


def make_cycle_plots(out_dir: Path, stage_df: pd.DataFrame, compression_df: pd.DataFrame, w_df: pd.DataFrame) -> None:
    if not stage_df.empty:
        plot_df = stage_df.copy()
        plot_df["stage"] = pd.Categorical(plot_df["stage"], categories=STAGE_ORDER, ordered=True)
        for layer, group in plot_df.groupby("layer", observed=True):
            group = group.sort_values("stage")
            fig, ax = plt.subplots(figsize=(8, 4.8))
            ax.plot(group["stage"].astype(str), group["share_along_input_top_pc"], marker="o")
            ax.set_ylim(0, 1.02)
            ax.set_title(f"Layer {layer}: variance share along raw input top PC")
            ax.set_xlabel("Stage")
            ax.set_ylabel("Variance share")
            ax.grid(True, alpha=0.25)
            ax.tick_params(axis="x", rotation=30)
            fig.tight_layout()
            fig.savefig(out_dir / f"L{int(layer):02d}_cycle_variance_share.png", dpi=240, bbox_inches="tight")
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5.5))
        for stage, group in plot_df.groupby("stage", observed=True):
            ax.plot(group["layer"], group["share_along_input_top_pc"], marker="o", label=str(stage))
        ax.set_ylim(0, 1.02)
        ax.set_title("RMSNorm cycle: variance share along raw input top PC")
        ax.set_xlabel("Layer")
        ax.set_ylabel("Variance share")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, ncol=2)
        fig.tight_layout()
        fig.savefig(out_dir / "cycle_variance_share_by_layer.png", dpi=240, bbox_inches="tight")
        plt.close(fig)

    if not compression_df.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(compression_df["layer"], compression_df["compression_ratio_top_pc"], marker="o", label="raw top PC")
        ax.plot(compression_df["layer"], compression_df["compression_ratio_random_mean"], marker="o", label="random mean")
        ax.fill_between(
            compression_df["layer"],
            compression_df["compression_ratio_random_p05"],
            compression_df["compression_ratio_random_p95"],
            alpha=0.18,
            label="random p05-p95",
        )
        ax.set_yscale("log")
        ax.set_title("RMSNorm compression ratio: top PC vs random directions")
        ax.set_xlabel("Layer")
        ax.set_ylabel("Var(after norm) / Var(raw)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "rmsnorm_compression_ratio.png", dpi=240, bbox_inches="tight")
        plt.close(fig)

    if not w_df.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(w_df["layer"].astype(str), w_df["abs_cosine_wdown_top_output_vs_input_top_pc"])
        ax.set_ylim(0, 1.02)
        ax.set_title("W_down top output direction alignment")
        ax.set_xlabel("Layer")
        ax.set_ylabel("|cosine| with raw input top PC")
        ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "w_down_alignment.png", dpi=240, bbox_inches="tight")
        plt.close(fig)


def run(args: argparse.Namespace, spec: ModelDiagSpec) -> None:
    layers = parse_layers(args.layers, spec.localize_layers)
    out_dir = OUT_ROOT / spec.key
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, trust_remote_code=spec.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    texts = load_texts(args.max_docs)
    batches = build_batches(tokenizer, texts, args.tokens, args.seq_len, args.batch_size)

    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id,
        dtype=dtype if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
        trust_remote_code=spec.trust_remote_code,
    )
    model.eval()
    blocks = get_blocks(model)
    input_device = get_input_device(model)

    store = CaptureStore(args.sample_limit)
    handles = register_cycle_hooks(blocks, layers, store)
    start = time.time()
    try:
        with torch.no_grad():
            for i, batch in enumerate(batches):
                store.set_batch(batch["input_ids"])
                batch = {k: v.to(input_device) for k, v in batch.items()}
                model(**batch, use_cache=False)
                print(f"batch {i + 1}/{len(batches)}")
    finally:
        for h in handles:
            h.remove()

    stage_rows: List[Dict[str, Any]] = []
    compression_rows: List[Dict[str, Any]] = []
    w_rows: List[Dict[str, Any]] = []
    top_pcs: Dict[int, torch.Tensor] = {}

    for layer in layers:
        raw_name = f"L{layer:02d}_input_local"
        norm_name = f"L{layer:02d}_input_norm"
        raw = store.tensor(raw_name)
        norm = store.tensor(norm_name)
        if raw.numel() == 0:
            continue

        dominant = centered_top_pc(raw, args.metric_device)
        top_pcs[layer] = dominant

        for name in store.names():
            if layer_from_capture(name) != layer:
                continue
            x = store.tensor(name)
            if x.numel() == 0 or x.shape[1] != dominant.numel():
                continue
            stage = stage_from_capture(name)
            var_v = variance_along(x, dominant)
            var_total = total_variance(x)
            stage_rows.append(
                {
                    "layer": layer,
                    "capture": name,
                    "stage": stage,
                    "tokens": int(x.shape[0]),
                    "hidden_dim": int(x.shape[1]),
                    "variance_along_input_top_pc": var_v,
                    "total_variance": var_total,
                    "share_along_input_top_pc": var_v / var_total if var_total > 0 else float("nan"),
                }
            )

        if norm.numel() and norm.shape[1] == dominant.numel():
            row = random_direction_stats(raw, norm, dominant, args.random_directions, args.seed + layer)
            row.update({"layer": layer, "raw_capture": raw_name, "norm_capture": norm_name})
            compression_rows.append(row)

        if args.wdown and 0 <= layer < len(blocks):
            down_proj = get_down_proj(blocks[layer])
            if down_proj is not None:
                stats = power_iteration_top_left_singular(
                    down_proj.weight,
                    iterations=args.power_iterations,
                    metric_device=args.metric_device,
                    seed=args.seed + 10_000 + layer,
                )
                direction = stats.pop("top_output_direction")
                cosine = abs(float(torch.dot(direction.float(), dominant.float()).item()))
                stats.update(
                    {
                        "layer": layer,
                        "down_proj_shape": "x".join(str(x) for x in tuple(down_proj.weight.shape)),
                        "abs_cosine_wdown_top_output_vs_input_top_pc": cosine,
                    }
                )
                w_rows.append(stats)

    stage_df = pd.DataFrame(stage_rows)
    compression_df = pd.DataFrame(compression_rows)
    w_df = pd.DataFrame(w_rows)

    if not stage_df.empty:
        stage_df = stage_df.sort_values(["layer", "stage"], key=lambda col: col.map(lambda x: STAGE_ORDER.index(x) if x in STAGE_ORDER else 99) if col.name == "stage" else col)
    if not compression_df.empty:
        compression_df = compression_df.sort_values("layer")
    if not w_df.empty:
        w_df = w_df.sort_values("layer")

    stage_df.to_csv(out_dir / "rmsnorm_cycle_stage_variance.csv", index=False)
    compression_df.to_csv(out_dir / "rmsnorm_directional_compression.csv", index=False)
    w_df.to_csv(out_dir / "w_down_alignment.csv", index=False)

    metadata = {
        "spec": asdict(spec),
        "layers": layers,
        "tokens": args.tokens,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "sample_limit": args.sample_limit,
        "random_directions": args.random_directions,
        "wdown": args.wdown,
        "power_iterations": args.power_iterations,
        "runtime_sec": time.time() - start,
    }
    with open(out_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    make_cycle_plots(out_dir, stage_df, compression_df, w_df)
    print(f"Saved RMSNorm-cycle diagnostics to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", default="qwen2_5_14b_instruct", choices=sorted(MODEL_SPECS))
    parser.add_argument("--tokens", type=int, default=20_000)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sample-limit", type=int, default=4096)
    parser.add_argument("--layers", default=None, help="Comma-separated layers. Defaults to model localization layers.")
    parser.add_argument("--metric-device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--random-directions", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--wdown", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--power-iterations", type=int, default=20)
    args = parser.parse_args()

    run(args, MODEL_SPECS[args.model_key])


if __name__ == "__main__":
    main()
