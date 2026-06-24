from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RMSNORM_DIR = ROOT / "data" / "diagnostics" / "rmsnorm_cycle"
OUT_DIR = ROOT / "data" / "diagnostics" / "section_4_5"

# These are the rows shown in Section 4.5 / Table "rmsnorm_cycle".
SECTION_4_5_ROWS = {
    "qwen2_5_14b": [5, 10],
    "qwen2_5_7b": [4, 10],
    "mixtral_8x7b": [2, 10],
}

# Tolerances encode the prose claim in Section 4.5:
# raw input high, RMSNorm input low, attention does not restore the spike,
# and block output restores the raw dominant direction.
RAW_HIGH_MIN = 0.95
RMSNORM_LOW_MAX = 1e-3
ATTN_LOW_MAX = 0.20
BLOCK_HIGH_MIN = 0.95


def load_cycle(model_key: str) -> pd.DataFrame:
    path = RMSNORM_DIR / model_key / "rmsnorm_cycle_stage_variance.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    return df.pivot_table(
        index="layer",
        columns="stage",
        values="share_along_input_top_pc",
        aggfunc="first",
    ).reset_index()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_key, layers in SECTION_4_5_ROWS.items():
        pivot = load_cycle(model_key)
        for layer in layers:
            match = pivot[pivot["layer"] == layer]
            if match.empty:
                rows.append(
                    {
                        "model_key": model_key,
                        "layer": layer,
                        "status": "missing",
                        "raw_input": None,
                        "rmsnorm_input": None,
                        "attention_output": None,
                        "mlp_output": None,
                        "block_output": None,
                    }
                )
                continue

            row = match.iloc[0]
            raw = row.get("input_local")
            norm = row.get("input_norm")
            attn = row.get("attn_out")
            mlp = row.get("mlp_out")
            block = row.get("block_output")

            raw_ok = raw >= RAW_HIGH_MIN
            norm_ok = norm <= RMSNORM_LOW_MAX
            attn_ok = attn <= ATTN_LOW_MAX
            block_ok = block >= BLOCK_HIGH_MIN

            rows.append(
                {
                    "model_key": model_key,
                    "layer": layer,
                    "raw_input": raw,
                    "rmsnorm_input": norm,
                    "attention_output": attn,
                    "mlp_output": mlp,
                    "block_output": block,
                    "raw_high": raw_ok,
                    "rmsnorm_suppresses": norm_ok,
                    "attention_not_restoring": attn_ok,
                    "block_restores": block_ok,
                    "mlp_high_0_5": mlp >= 0.5,
                    "status": "consistent" if (raw_ok and norm_ok and attn_ok and block_ok) else "inconsistent",
                }
            )

    result = pd.DataFrame(rows)
    result.to_csv(OUT_DIR / "section_4_5_rmsnorm_cycle_check.csv", index=False)

    consistent = int((result["status"] == "consistent").sum())
    total = len(result)
    failed = result[result["status"] != "consistent"]

    lines = [
        "# Section 4.5 RMSNorm-Cycle Consistency Check",
        "",
        "This checks only the rows used in Section 4.5 / Table `rmsnorm_cycle`.",
        "",
        "Encoded claim:",
        "",
        "- Raw input share along the raw-input top PC is high.",
        "- RMSNorm input share along the same direction is near zero.",
        "- Attention output does not reintroduce the dominant spike.",
        "- Block output restores high share along the same direction.",
        "- MLP output is recorded but not required to be high for every row.",
        "",
        f"Consistent rows: {consistent}/{total}",
        "",
    ]

    if failed.empty:
        lines.append("Verdict: Section 4.5 is consistent with the current selected-layer RMSNorm-cycle data.")
    else:
        lines.append("Verdict: at least one Section 4.5 row failed the encoded checks.")
        lines.append("")
        for _, row in failed.iterrows():
            lines.append(f"- {row['model_key']} layer {int(row['layer'])}: {row['status']}")

    lines.extend(["", "## Row-Level Results", ""])
    for _, row in result.iterrows():
        lines.append(
            "- "
            f"{row['model_key']} L{int(row['layer'])}: "
            f"raw={row['raw_input']:.6g}, "
            f"RMSNorm={row['rmsnorm_input']:.6g}, "
            f"attention={row['attention_output']:.6g}, "
            f"MLP={row['mlp_output']:.6g}, "
            f"block={row['block_output']:.6g}, "
            f"status={row['status']}"
        )

    lines.extend(
        [
            "",
            "## Nuance",
            "",
            "The MLP output is not high in every selected layer. It is high for the Qwen onset examples, but later plateau layers and Mixtral rows are restored mainly by the final block output. Therefore the strongest supported wording is that the block output restores the raw dominant direction, while MLP output can restore it in some onset cases.",
            "",
        ]
    )

    report = "\n".join(lines)
    (OUT_DIR / "section_4_5_rmsnorm_cycle_check.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {OUT_DIR / 'section_4_5_rmsnorm_cycle_check.csv'}")
    print(f"Wrote {OUT_DIR / 'section_4_5_rmsnorm_cycle_check.md'}")


if __name__ == "__main__":
    main()
