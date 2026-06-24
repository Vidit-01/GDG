from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "data" / "results"
FIG_DIR = ROOT / "data" / "figures" / "all_model_analysis"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
    "gpt2_small",
    "gpt2_medium",
    "pythia_1_4b",
    "qwen2_5_7b",
    "qwen2_5_7b_instruct",
    "qwen2_5_14b",
    "qwen2_5_14b_instruct",
    "mixtral_8x7b",
]

MODEL_LABELS = {
    "gpt2_small": "GPT-2 small",
    "gpt2_medium": "GPT-2 medium",
    "pythia_1_4b": "Pythia-1.4B",
    "qwen2_5_7b": "Qwen2.5-7B",
    "qwen2_5_7b_instruct": "Qwen2.5-7B Inst",
    "qwen2_5_14b": "Qwen2.5-14B",
    "qwen2_5_14b_instruct": "Qwen2.5-14B Inst",
    "mixtral_8x7b": "Mixtral-8x7B",
}

COLORS = {
    "gpt2_small": "#4E79A7",
    "gpt2_medium": "#A0CBE8",
    "pythia_1_4b": "#59A14F",
    "qwen2_5_7b": "#F28E2B",
    "qwen2_5_7b_instruct": "#FFBE7D",
    "qwen2_5_14b": "#E15759",
    "qwen2_5_14b_instruct": "#FF9D9A",
    "mixtral_8x7b": "#B07AA1",
}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_files = sorted(RESULTS_DIR.glob("*_metrics.csv"))
    novelty_files = sorted(RESULTS_DIR.glob("*_novelty.csv"))
    router_files = sorted(RESULTS_DIR.glob("*_router.csv"))

    metrics = pd.concat([pd.read_csv(p) for p in metric_files], ignore_index=True)
    novelty = pd.concat([pd.read_csv(p) for p in novelty_files], ignore_index=True)
    routers = (
        pd.concat(
            [pd.read_csv(p).assign(model_key=p.name.replace("_router.csv", "")) for p in router_files],
            ignore_index=True,
        )
        if router_files
        else pd.DataFrame()
    )

    metadata_rows = []
    for p in sorted(RESULTS_DIR.glob("*_metadata.json")):
        with open(p, "r", encoding="utf-8") as f:
            metadata_rows.append(json.load(f))
    metadata = pd.DataFrame(metadata_rows)

    metrics["model_key"] = pd.Categorical(metrics["model_key"], categories=MODEL_ORDER, ordered=True)
    novelty["model_key"] = pd.Categorical(novelty["model_key"], categories=MODEL_ORDER, ordered=True)
    metrics["model_short"] = metrics["model_key"].astype(str).map(MODEL_LABELS)
    novelty["model_short"] = novelty["model_key"].astype(str).map(MODEL_LABELS)
    metrics["d_pr_raw"] = metrics["d_pr_norm"] * metrics["hidden_dim"]
    metrics["near_rank1"] = (metrics["top1_share"] >= 0.99) & (metrics["k90"] <= 1)
    return metrics.sort_values(["model_key", "layer"]), novelty.sort_values(["model_key", "layer"]), routers, metadata


def savefig(fig: plt.Figure, name: str) -> None:
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print(path)


def plot_metric_depth_grid(metrics: pd.DataFrame) -> None:
    panels = [
        ("d_pr_norm", "Participation-ratio effective dim / d", "log"),
        ("d_entropy_norm", "Entropy effective rank / d", "log"),
        ("top1_share", "Top-1 variance share", "linear"),
        ("top32_share", "Top-32 variance share", "linear"),
        ("k90", "Components for 90% variance", "log"),
        ("k95", "Components for 95% variance", "log"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharex=True)
    for ax, (col, title, scale) in zip(axes.ravel(), panels):
        for key in MODEL_ORDER:
            g = metrics[metrics["model_key"].astype(str) == key]
            if g.empty:
                continue
            ax.plot(
                g["layer_norm_depth"],
                g[col],
                marker="o",
                ms=3,
                lw=1.8,
                color=COLORS[key],
                label=MODEL_LABELS[key],
            )
        ax.set_title(title)
        ax.set_xlabel("Normalized depth")
        ax.set_yscale(scale)
        ax.grid(True, alpha=0.25)
    axes[0, 2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    savefig(fig, "all_models_metric_depth_grid.png")


def plot_single_metric(metrics: pd.DataFrame, col: str, title: str, ylabel: str, name: str, yscale: str = "linear") -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    for key in MODEL_ORDER:
        g = metrics[metrics["model_key"].astype(str) == key]
        if g.empty:
            continue
        ax.plot(g["layer_norm_depth"], g[col], marker="o", ms=4, lw=2, color=COLORS[key], label=MODEL_LABELS[key])
    ax.set_title(title)
    ax.set_xlabel("Normalized depth")
    ax.set_ylabel(ylabel)
    ax.set_yscale(yscale)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    savefig(fig, name)


def depth_heatmap(metrics: pd.DataFrame, col: str, title: str, name: str, transform=None, cmap: str = "viridis") -> None:
    df = metrics.copy()
    df["depth_bin"] = (df["layer_norm_depth"] * 40).round().astype(int)
    if transform is not None:
        df[col] = transform(df[col])
    pivot = df.pivot_table(index="model_short", columns="depth_bin", values=col, aggfunc="mean", observed=False)
    ordered_labels = [MODEL_LABELS[k] for k in MODEL_ORDER if MODEL_LABELS[k] in pivot.index]
    pivot = pivot.loc[ordered_labels]

    fig, ax = plt.subplots(figsize=(14, 5))
    im = ax.imshow(pivot.values, aspect="auto", cmap=cmap)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    xticks = np.linspace(0, len(pivot.columns) - 1, min(9, len(pivot.columns))).round().astype(int)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{pivot.columns[i] / 40:.2f}" for i in xticks])
    ax.set_xlabel("Normalized depth")
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label(col)
    savefig(fig, name)


def plot_near_rank1_map(metrics: pd.DataFrame) -> None:
    df = metrics.copy()
    df["depth_bin"] = (df["layer_norm_depth"] * 40).round().astype(int)
    pivot = df.pivot_table(index="model_short", columns="depth_bin", values="near_rank1", aggfunc="max", observed=False).fillna(False)
    ordered_labels = [MODEL_LABELS[k] for k in MODEL_ORDER if MODEL_LABELS[k] in pivot.index]
    pivot = pivot.loc[ordered_labels].astype(float)

    fig, ax = plt.subplots(figsize=(14, 4.5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="magma", vmin=0, vmax=1)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    xticks = np.linspace(0, len(pivot.columns) - 1, min(9, len(pivot.columns))).round().astype(int)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{pivot.columns[i] / 40:.2f}" for i in xticks])
    ax.set_xlabel("Normalized depth")
    ax.set_title("Near rank-1 layers: top1_share >= 0.99 and k90 <= 1")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["no", "yes"])
    savefig(fig, "near_rank1_layer_map.png")


def plot_summary_bars(metrics: pd.DataFrame, novelty: pd.DataFrame) -> None:
    summary = (
        metrics.groupby("model_key", observed=False)
        .agg(
            mean_d_pr_norm=("d_pr_norm", "mean"),
            min_d_pr_norm=("d_pr_norm", "min"),
            mean_top1_share=("top1_share", "mean"),
            near_rank1_layers=("near_rank1", "sum"),
        )
        .reset_index()
    )
    nov = novelty.groupby("model_key", observed=False).agg(mean_novelty=("feature_subspace_novelty", "mean")).reset_index()
    summary = summary.merge(nov, on="model_key", how="left")
    summary = summary[summary["model_key"].astype(str).isin(MODEL_ORDER)]
    summary["model_short"] = summary["model_key"].astype(str).map(MODEL_LABELS)
    summary = summary.set_index("model_key").loc[[k for k in MODEL_ORDER if k in set(summary["model_key"].astype(str))]].reset_index()

    panels = [
        ("mean_d_pr_norm", "Mean D_PR / d", "log"),
        ("min_d_pr_norm", "Min D_PR / d", "log"),
        ("mean_top1_share", "Mean top-1 share", "linear"),
        ("near_rank1_layers", "Near rank-1 layer count", "linear"),
        ("mean_novelty", "Mean feature-subspace novelty", "linear"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(22, 5))
    colors = [COLORS[str(k)] for k in summary["model_key"]]
    for ax, (col, title, scale) in zip(axes, panels):
        ax.bar(summary["model_short"], summary[col], color=colors)
        ax.set_title(title)
        ax.set_yscale(scale)
        ax.tick_params(axis="x", rotation=65)
        ax.grid(True, axis="y", alpha=0.25)
    savefig(fig, "model_summary_bars.png")


def plot_novelty_grid(novelty: pd.DataFrame) -> None:
    panels = [
        ("feature_subspace_novelty", "Feature-subspace novelty"),
        ("linear_cka", "Linear CKA"),
        ("layer_cosine_sim", "Layer cosine similarity"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True)
    for ax, (col, title) in zip(axes, panels):
        if col not in novelty:
            ax.set_visible(False)
            continue
        for key in MODEL_ORDER:
            g = novelty[novelty["model_key"].astype(str) == key]
            if g.empty:
                continue
            denom = max(float(g["layer"].max()), 1.0)
            ax.plot(g["layer"] / denom, g[col], marker="o", ms=3, lw=1.8, color=COLORS[key], label=MODEL_LABELS[key])
        ax.set_title(title)
        ax.set_xlabel("Normalized transition depth")
        ax.grid(True, alpha=0.25)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    savefig(fig, "all_models_novelty_similarity_grid.png")


def plot_sample_metric_grid(metrics: pd.DataFrame) -> None:
    panels = [
        ("sv_effective_rank", "Sample SVD effective rank", "linear"),
        ("sv_stable_rank", "Sample SVD stable rank", "linear"),
        ("sv_participation_ratio", "Sample SVD participation ratio", "linear"),
        ("cos_sim_mean", "Token cosine mean", "linear"),
        ("twonn_id", "TWO-NN intrinsic dim", "linear"),
        ("ve_16", "Sample top-16 variance explained", "linear"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharex=True)
    for ax, (col, title, scale) in zip(axes.ravel(), panels):
        if col not in metrics:
            ax.set_visible(False)
            continue
        for key in MODEL_ORDER:
            g = metrics[metrics["model_key"].astype(str) == key]
            if g.empty:
                continue
            ax.plot(g["layer_norm_depth"], g[col], marker="o", ms=3, lw=1.7, color=COLORS[key], label=MODEL_LABELS[key])
        ax.set_title(title)
        ax.set_xlabel("Normalized depth")
        ax.set_yscale(scale)
        ax.grid(True, alpha=0.25)
    axes[0, 2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    savefig(fig, "all_models_sample_svd_diagnostics.png")


def plot_qwen_base_instruct(metrics: pd.DataFrame) -> None:
    pairs = [
        ("qwen2_5_7b", "qwen2_5_7b_instruct", "Qwen2.5-7B"),
        ("qwen2_5_14b", "qwen2_5_14b_instruct", "Qwen2.5-14B"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=False)
    for row, (base_key, inst_key, title) in enumerate(pairs):
        base = metrics[metrics["model_key"].astype(str) == base_key].set_index("layer")
        inst = metrics[metrics["model_key"].astype(str) == inst_key].set_index("layer")
        common = base.index.intersection(inst.index)
        if len(common) == 0:
            continue
        ax = axes[row, 0]
        ax.plot(base.loc[common, "layer_norm_depth"], base.loc[common, "d_pr_norm"], marker="o", label="base", color=COLORS[base_key])
        ax.plot(inst.loc[common, "layer_norm_depth"], inst.loc[common, "d_pr_norm"], marker="o", label="instruct", color=COLORS[inst_key])
        ax.set_yscale("log")
        ax.set_title(f"{title}: D_PR / d")
        ax.set_xlabel("Normalized depth")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)

        delta = inst.loc[common, "d_pr_norm"].values - base.loc[common, "d_pr_norm"].values
        ax = axes[row, 1]
        ax.axhline(0, color="black", lw=1)
        ax.plot(base.loc[common, "layer_norm_depth"], delta, marker="o", color="#555555")
        ax.set_title(f"{title}: instruct - base")
        ax.set_xlabel("Normalized depth")
        ax.set_ylabel("Delta D_PR / d")
        ax.grid(True, alpha=0.25)
    savefig(fig, "qwen_base_instruct_effective_dimension_delta.png")


def plot_mixtral_router(metrics: pd.DataFrame, routers: pd.DataFrame) -> None:
    if routers.empty:
        return
    router = routers[routers["model_key"] == "mixtral_8x7b"].copy()
    mix = metrics[metrics["model_key"].astype(str) == "mixtral_8x7b"].copy()
    if router.empty or mix.empty:
        return
    merged = mix.merge(router, on="layer", how="inner")

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(merged["layer"], merged["d_pr_norm"], marker="o", color=COLORS["mixtral_8x7b"], label="D_PR / d")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("D_PR / d")
    axes[0].legend(frameon=False)
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(merged["layer"], merged["top1_share"], marker="o", color="#E15759", label="top1 share")
    axes[1].plot(merged["layer"], merged["top32_share"], marker="s", color="#F28E2B", label="top32 share")
    axes[1].set_ylabel("Variance share")
    axes[1].legend(frameon=False)
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(merged["layer"], merged["router_entropy_norm"], marker="o", color="#59A14F", label="router entropy norm")
    axes[2].plot(merged["layer"], merged["load_imbalance"], marker="s", color="#4E79A7", label="load imbalance")
    axes[2].set_xlabel("Layer")
    axes[2].set_ylabel("Router metric")
    axes[2].legend(frameon=False)
    axes[2].grid(True, alpha=0.25)
    fig.suptitle("Mixtral geometry and router behavior", y=1.02)
    savefig(fig, "mixtral_router_geometry_overlay.png")

    corr_cols = ["d_pr_norm", "top1_share", "top32_share", "k90", "router_entropy_norm", "load_imbalance", "top_expert_load"]
    corr = merged[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.index)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Mixtral router/geometry correlations")
    savefig(fig, "mixtral_router_geometry_correlation.png")


def plot_selected_spectra(metrics: pd.DataFrame) -> None:
    present_keys = [k for k in MODEL_ORDER if (RESULTS_DIR / f"{k}_eigenvalues.npz").exists()]
    n = len(present_keys)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4), squeeze=False)
    for ax, key in zip(axes.ravel(), present_keys):
        eig = np.load(RESULTS_DIR / f"{key}_eigenvalues.npz")
        g = metrics[metrics["model_key"].astype(str) == key]
        if g.empty:
            continue
        hotspot = int(g.loc[g["d_pr_norm"].idxmin(), "layer"])
        layer_ids = sorted(set([0, hotspot, int(g["layer"].median()), int(g["layer"].max())]))
        for layer in layer_ids:
            arr = eig[f"layer_{layer:02d}"].astype(float)
            p = np.maximum(arr, 0)
            p = p / p.sum() if p.sum() > 0 else p
            csum = np.cumsum(p)
            ax.plot(np.arange(1, len(csum) + 1), csum, lw=1.8, label=f"L{layer}")
        ax.axhline(0.9, color="black", lw=0.8, alpha=0.35)
        ax.axhline(0.95, color="black", lw=0.8, alpha=0.35)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.01)
        ax.set_title(MODEL_LABELS[key])
        ax.set_xlabel("Principal component rank")
        ax.set_ylabel("Cumulative variance")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    for ax in axes.ravel()[len(present_keys) :]:
        ax.set_visible(False)
    savefig(fig, "selected_layer_cumulative_spectra_all_models.png")


def write_plot_index() -> None:
    rows = []
    for path in sorted(FIG_DIR.glob("*.png")):
        rows.append({"file": path.name, "path": str(path.relative_to(ROOT))})
    pd.DataFrame(rows).to_csv(FIG_DIR / "plot_index.csv", index=False)


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 120,
            "savefig.dpi": 260,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    metrics, novelty, routers, metadata = load_data()
    plot_metric_depth_grid(metrics)
    plot_single_metric(metrics, "d_pr_norm", "All models: normalized effective dimension", "D_PR / d", "all_models_d_pr_norm_log_depth.png", "log")
    plot_single_metric(metrics, "top1_share", "All models: first principal component variance share", "Top-1 variance share", "all_models_top1_share_depth.png")
    plot_single_metric(metrics, "k90", "All models: components needed for 90% variance", "k90", "all_models_k90_log_depth.png", "log")
    depth_heatmap(metrics, "d_pr_norm", "log10(D_PR / d) heatmap", "heatmap_log10_d_pr_norm.png", transform=lambda s: np.log10(s.clip(lower=1e-12)), cmap="viridis")
    depth_heatmap(metrics, "top1_share", "Top-1 variance share heatmap", "heatmap_top1_share.png", cmap="magma")
    depth_heatmap(metrics, "top32_share", "Top-32 variance share heatmap", "heatmap_top32_share.png", cmap="magma")
    plot_near_rank1_map(metrics)
    plot_summary_bars(metrics, novelty)
    plot_novelty_grid(novelty)
    plot_sample_metric_grid(metrics)
    plot_qwen_base_instruct(metrics)
    plot_mixtral_router(metrics, routers)
    plot_selected_spectra(metrics)
    write_plot_index()


if __name__ == "__main__":
    main()
