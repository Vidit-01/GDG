from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "data" / "results"
RANK1_DIR = ROOT / "data" / "diagnostics" / "rank1_cause"
RMSNORM_DIR = ROOT / "data" / "diagnostics" / "rmsnorm_cycle"
OUT_DIR = ROOT / "data" / "diagnostics" / "mechanism_consistency"

NEAR_RANK_TOP1 = 0.99
NEAR_RANK_K90 = 1
ALIGNMENT_MIN = 0.99
NORM_TOP1_MAX = 0.20
RMSNORM_SUPPRESSION_MAX = 1e-3
RMSNORM_SPECIFICITY_MAX = 1e-3
CYCLE_RAW_MIN = 0.95
CYCLE_NORM_MAX = 1e-2
CYCLE_ATTN_MAX = 0.20
CYCLE_BLOCK_MIN = 0.90
LOCAL_HIGH_TOP1 = 0.99
LOCAL_LOW_TOP1 = 0.20


@dataclass
class Check:
    model_key: str
    claim: str
    status: str
    evidence: str


def layer_from_capture(name: str) -> int | None:
    match = re.search(r"L(\d+)_", str(name))
    return int(match.group(1)) if match else None


def compact_ranges(values: Iterable[int]) -> str:
    vals = sorted(set(int(v) for v in values))
    if not vals:
        return "none"
    ranges: list[str] = []
    start = prev = vals[0]
    for value in vals[1:]:
        if value == prev + 1:
            prev = value
            continue
        ranges.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = value
    ranges.append(str(start) if start == prev else f"{start}-{prev}")
    return ", ".join(ranges)


def status(ok: bool, available: bool = True) -> str:
    if not available:
        return "not_available"
    return "consistent" if ok else "check_failed"


def fmt_float(value: float | int | None, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}g}"


def load_all_layer_metrics() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for path in sorted(RESULTS_DIR.glob("*_metrics.csv")):
        key = path.name.removesuffix("_metrics.csv")
        out[key] = pd.read_csv(path)
    return out


def near_rank_layers(metrics: pd.DataFrame) -> set[int]:
    near = metrics[(metrics["top1_share"] >= NEAR_RANK_TOP1) & (metrics["k90"] <= NEAR_RANK_K90)]
    return set(int(x) for x in near["layer"])


def check_top_pc_alignment(model_key: str, plateau: set[int]) -> Check:
    path = RANK1_DIR / model_key / "top_pc_alignment.csv"
    if not path.exists() or path.stat().st_size <= 1:
        return Check(model_key, "sampled top-PC alignment", "not_available", "no top_pc_alignment.csv")

    df = pd.read_csv(path)
    if df.empty:
        return Check(model_key, "sampled top-PC alignment", "not_available", "empty top_pc_alignment.csv")

    df["layer_a"] = df["capture_a"].map(layer_from_capture)
    df["layer_b"] = df["capture_b"].map(layer_from_capture)
    pairs = df[
        (df["layer_a"].isin(plateau))
        & (df["layer_b"].isin(plateau))
        & (df["layer_a"] != df["layer_b"])
    ]
    if pairs.empty:
        return Check(
            model_key,
            "sampled top-PC alignment",
            "not_applicable",
            f"no sampled cross-layer pairs inside plateau {compact_ranges(plateau)}",
        )

    min_cos = pairs["abs_top_pc_cosine"].min()
    mean_cos = pairs["abs_top_pc_cosine"].mean()
    ok = bool(min_cos >= ALIGNMENT_MIN)
    evidence = (
        f"{len(pairs)} plateau pairs; min cosine={fmt_float(min_cos, 6)}, "
        f"mean cosine={fmt_float(mean_cos, 6)}"
    )
    return Check(model_key, "sampled top-PC alignment", status(ok), evidence)


def check_normalization_ablation(model_key: str, plateau: set[int]) -> Check:
    path = RANK1_DIR / model_key / "diagnostic_metrics.csv"
    if not path.exists() or path.stat().st_size <= 1:
        return Check(model_key, "sampled token-normalization ablation", "not_available", "no diagnostic_metrics.csv")

    df = pd.read_csv(path)
    inputs = df[df["capture"].str.endswith("_input", na=False)].copy()
    inputs = inputs[inputs["layer"].isin(plateau)]
    if inputs.empty:
        return Check(
            model_key,
            "sampled token-normalization ablation",
            "not_applicable",
            f"no sampled input layers inside plateau {compact_ranges(plateau)}",
        )

    pivot = inputs.pivot_table(index="layer", columns="variant", values="top1_share", aggfunc="first")
    needed = [col for col in ["raw", "token_l2", "token_rms"] if col in pivot.columns]
    if len(needed) < 3:
        return Check(model_key, "sampled token-normalization ablation", "not_available", "missing raw/token_l2/token_rms")

    raw_min = pivot["raw"].min()
    norm_max = pivot[["token_l2", "token_rms"]].max(axis=1).max()
    ok = bool(raw_min >= NEAR_RANK_TOP1 and norm_max <= NORM_TOP1_MAX)
    evidence = (
        f"plateau sampled layers={compact_ranges(pivot.index)}; "
        f"min raw top1={fmt_float(raw_min, 5)}, max token-normalized top1={fmt_float(norm_max, 5)}"
    )
    return Check(model_key, "sampled token-normalization ablation", status(ok), evidence)


def check_rmsnorm_compression(model_key: str, plateau: set[int]) -> Check:
    path = RMSNORM_DIR / model_key / "rmsnorm_directional_compression.csv"
    if not path.exists() or path.stat().st_size <= 1:
        return Check(model_key, "sampled RMSNorm directional compression", "not_available", "no compression CSV")

    df = pd.read_csv(path)
    inside = df[df["layer"].isin(plateau)].copy()
    if inside.empty:
        return Check(
            model_key,
            "sampled RMSNorm directional compression",
            "not_applicable",
            f"no sampled RMSNorm layers inside plateau {compact_ranges(plateau)}",
        )

    max_top = inside["compression_ratio_top_pc"].max()
    max_spec = inside["specificity_vs_random"].max()
    all_below_random = (inside["compression_ratio_top_pc"] < inside["compression_ratio_random_mean"]).all()
    ok = bool(max_top <= RMSNORM_SUPPRESSION_MAX and max_spec <= RMSNORM_SPECIFICITY_MAX and all_below_random)
    evidence = (
        f"plateau sampled layers={compact_ranges(inside['layer'])}; "
        f"max top-PC compression={fmt_float(max_top, 6)}, "
        f"max specificity={fmt_float(max_spec, 6)}, below random mean={all_below_random}"
    )
    return Check(model_key, "sampled RMSNorm directional compression", status(ok), evidence)


def check_rmsnorm_cycle(model_key: str, plateau: set[int]) -> Check:
    path = RMSNORM_DIR / model_key / "rmsnorm_cycle_stage_variance.csv"
    if not path.exists() or path.stat().st_size <= 1:
        return Check(model_key, "sampled RMSNorm cycle", "not_available", "no stage-variance CSV")

    df = pd.read_csv(path)
    inside = df[df["layer"].isin(plateau)].copy()
    if inside.empty:
        return Check(
            model_key,
            "sampled RMSNorm cycle",
            "not_applicable",
            f"no sampled RMSNorm-cycle layers inside plateau {compact_ranges(plateau)}",
        )

    pivot = inside.pivot_table(index="layer", columns="stage", values="share_along_input_top_pc", aggfunc="first")
    needed = ["input_local", "input_norm", "attn_out", "block_output"]
    missing = [col for col in needed if col not in pivot.columns]
    if missing:
        return Check(model_key, "sampled RMSNorm cycle", "not_available", f"missing stages: {', '.join(missing)}")

    raw_min = pivot["input_local"].min()
    norm_max = pivot["input_norm"].max()
    attn_max = pivot["attn_out"].max()
    block_min = pivot["block_output"].min()
    mlp_high_layers: list[int] = []
    if "mlp_out" in pivot.columns:
        mlp_high_layers = [int(layer) for layer, value in pivot["mlp_out"].items() if value >= 0.50]

    ok = bool(
        raw_min >= CYCLE_RAW_MIN
        and norm_max <= CYCLE_NORM_MAX
        and attn_max <= CYCLE_ATTN_MAX
        and block_min >= CYCLE_BLOCK_MIN
    )
    evidence = (
        f"plateau sampled layers={compact_ranges(pivot.index)}; "
        f"min raw share={fmt_float(raw_min, 5)}, max norm share={fmt_float(norm_max, 5)}, "
        f"max attn share={fmt_float(attn_max, 5)}, min block share={fmt_float(block_min, 5)}, "
        f"MLP>=0.5 layers={compact_ranges(mlp_high_layers)}"
    )
    return Check(model_key, "sampled RMSNorm cycle", status(ok), evidence)


def check_block_localization(model_key: str, plateau: set[int]) -> Check:
    path = RANK1_DIR / model_key / "diagnostic_metrics.csv"
    if not path.exists() or path.stat().st_size <= 1:
        return Check(model_key, "sampled block-localization onset", "not_available", "no diagnostic_metrics.csv")

    df = pd.read_csv(path)
    raw = df[df["variant"] == "raw"].copy()
    local = raw[~raw["capture"].str.endswith("_input", na=False)].copy()
    if local.empty:
        return Check(model_key, "sampled block-localization onset", "not_available", "no localized block captures")

    pivot = local.pivot_table(index="layer", columns="capture", values="top1_share", aggfunc="first")
    rows = []
    for layer in sorted(set(local["layer"])):
        layer_rows = local[local["layer"] == layer]
        values = {capture.split(f"L{int(layer):02d}_", 1)[-1]: top1 for capture, top1 in zip(layer_rows["capture"], layer_rows["top1_share"])}
        next_is_plateau = (int(layer) + 1) in plateau
        block_high = values.get("block_output", 0) >= LOCAL_HIGH_TOP1
        mlp_high = values.get("mlp_out", 0) >= LOCAL_HIGH_TOP1
        if not (next_is_plateau or block_high or mlp_high):
            continue
        attn_low = values.get("attn_out", 1) <= LOCAL_LOW_TOP1
        norm_low = values.get("input_norm", 1) <= LOCAL_LOW_TOP1
        rows.append(
            {
                "layer": int(layer),
                "attn_low": attn_low,
                "norm_low": norm_low,
                "mlp_high": mlp_high,
                "block_high": block_high,
                "next_is_plateau": next_is_plateau,
                "attn": values.get("attn_out"),
                "norm": values.get("input_norm"),
                "mlp": values.get("mlp_out"),
                "block": values.get("block_output"),
            }
        )

    if not rows:
        return Check(
            model_key,
            "sampled block-localization onset",
            "not_applicable",
            f"no localized onset candidates for plateau {compact_ranges(plateau)}",
        )

    onset = pd.DataFrame(rows)
    ok_rows = onset[onset["attn_low"] & onset["norm_low"] & onset["block_high"]]
    ok = not ok_rows.empty
    evidence = (
        f"candidate layers={compact_ranges(onset['layer'])}; "
        f"passing layers={compact_ranges(ok_rows['layer'])}; "
        f"MLP-high layers={compact_ranges(onset[onset['mlp_high']]['layer'])}"
    )
    return Check(model_key, "sampled block-localization onset", status(ok), evidence)


def check_wdown_pattern(model_key: str, plateau: set[int]) -> Check:
    path = RMSNORM_DIR / model_key / "w_down_alignment.csv"
    if not path.exists() or path.stat().st_size <= 1:
        return Check(model_key, "sampled W_down alignment", "not_available", "no usable W_down alignment CSV")

    df = pd.read_csv(path)
    if df.empty or "abs_cosine_wdown_top_output_vs_input_top_pc" not in df.columns:
        return Check(model_key, "sampled W_down alignment", "not_available", "empty or malformed W_down alignment CSV")

    col = "abs_cosine_wdown_top_output_vs_input_top_pc"
    inside = df[df["layer"].isin(plateau)]
    if inside.empty:
        evidence = (
            f"no W_down rows inside plateau {compact_ranges(plateau)}; "
            f"all sampled min={fmt_float(df[col].min(), 4)}, max={fmt_float(df[col].max(), 4)}"
        )
        return Check(model_key, "sampled W_down alignment", "not_applicable", evidence)

    evidence = (
        f"plateau sampled layers={compact_ranges(inside['layer'])}; "
        f"min cosine={fmt_float(inside[col].min(), 4)}, max cosine={fmt_float(inside[col].max(), 4)}; "
        f"all sampled layers={compact_ranges(df['layer'])}"
    )
    return Check(model_key, "sampled W_down alignment", "descriptive_mixed", evidence)


def run_checks() -> tuple[pd.DataFrame, str]:
    metrics_by_model = load_all_layer_metrics()
    checks: list[Check] = []

    for model_key, metrics in sorted(metrics_by_model.items()):
        plateau = near_rank_layers(metrics)
        if not plateau:
            continue
        checks.extend(
            [
                check_top_pc_alignment(model_key, plateau),
                check_normalization_ablation(model_key, plateau),
                check_rmsnorm_compression(model_key, plateau),
                check_rmsnorm_cycle(model_key, plateau),
                check_block_localization(model_key, plateau),
                check_wdown_pattern(model_key, plateau),
            ]
        )

    # Add contrast checks for non-plateau models with sampled diagnostics.
    for model_key in ["pythia_1_4b"]:
        if model_key in metrics_by_model:
            plateau = near_rank_layers(metrics_by_model[model_key])
            checks.extend(
                [
                    check_rmsnorm_cycle(model_key, plateau),
                    check_wdown_pattern(model_key, plateau),
                ]
            )

    df = pd.DataFrame([check.__dict__ for check in checks])

    consistent = df[df["status"] == "consistent"]
    failures = df[df["status"] == "check_failed"]
    unavailable = df[df["status"].isin(["not_available", "not_applicable"])]
    mixed = df[df["status"] == "descriptive_mixed"]

    lines = [
        "# Mechanism Consistency Check",
        "",
        "This report is generated from existing CSV artifacts. It checks sampled mechanism diagnostics against the all-layer near-rank-1 plateaus.",
        "",
        "## Overall Judgment",
        "",
    ]

    if failures.empty:
        lines.append("The sampled mechanism diagnostics are consistent with the paper's mechanism story where the relevant data exist.")
    else:
        lines.append("Some sampled mechanism diagnostics failed the encoded consistency checks; inspect the rows below before strengthening the paper claim.")

    lines.extend(
        [
            "",
            "Important boundary: this is not an all-layer mechanism proof. The RMSNorm-cycle, block-localization, normalization-ablation, top-PC-alignment, and W_down diagnostics are sampled-layer diagnostics in the current artifacts.",
            "",
            f"- Consistent checks: {len(consistent)}",
            f"- Mixed/descriptive checks: {len(mixed)}",
            f"- Not available or not applicable checks: {len(unavailable)}",
            f"- Failed checks: {len(failures)}",
            "",
            "## Detailed Checks",
            "",
        ]
    )

    for _, row in df.iterrows():
        lines.append(f"- **{row['model_key']} / {row['claim']}**: `{row['status']}`. {row['evidence']}")

    return df, "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Check whether sampled mechanism diagnostics are consistent with all-layer residual-spectrum results.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    df, report = run_checks()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "mechanism_consistency_checks.csv", index=False)
    (args.out_dir / "mechanism_consistency_report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {args.out_dir / 'mechanism_consistency_checks.csv'}")
    print(f"Wrote {args.out_dir / 'mechanism_consistency_report.md'}")


if __name__ == "__main__":
    main()
