# Appendix Audit: Every-Layer Evidence

## Verdict

Adding an appendix is a good idea, but only as a compact validation appendix. It would make the paper better if it shows that the main raw residual-spectrum claims hold across every measured layer and that the selected diagnostic layers are representative rather than cherry-picked.

It would make the paper worse if we add a large every-layer dump or imply that the RMSNorm-cycle, block-localization, normalization-ablation, and top-PC-alignment diagnostics have already been run for every layer. The current artifacts do not support that stronger statement. Those diagnostics are still sampled-layer diagnostics unless rerun with full layer lists.

Recommended decision: add a concise appendix that reports all-layer raw residual checks and explicitly marks the mechanism diagnostics as sampled but consistent. Do not add a full every-layer RMSNorm-cycle appendix until those diagnostics are actually rerun for all layers.

## What Was Verified

The audit uses the existing result artifacts in:

- `data/results/*_metrics.csv`
- `data/results/mixtral_8x7b_router.csv`
- `data/diagnostics/rank1_cause/*/*.csv`
- `data/diagnostics/rmsnorm_cycle/*/*.csv`

The all-layer residual-spectrum claims can be checked from `data/results/*_metrics.csv`, because those files contain one row per measured model layer.

The current diagnostic folders are not all-layer. They contain selected input layers, selected block-localization layers, and selected RMSNorm-cycle layers. They are useful for consistency checks, but they should not be described as exhaustive.

## All-Layer Raw Residual Spectrum Check

Criterion for a near-rank-1 raw residual layer:

`top1_share >= 0.99` and `k90 <= 1`.

| Model | Layers measured | Near-rank-1 layers | Count | Minimum layer | Minimum `D_PR / d` | Final/min ratio |
|---|---:|---|---:|---:|---:|---:|
| GPT-2 medium | 24 | none | 0 | 4 | 0.00149284 | 15.60 |
| GPT-2 small | 12 | none | 0 | 3 | 0.00172087 | 2.98 |
| Mixtral-8x7B | 32 | 2-10 | 9 | 2 | 0.000244293 | 37.12 |
| Pythia-1.4B | 24 | none | 0 | 5 | 0.000893612 | 9.91 |
| Qwen2.5-14B Instruct | 48 | 5-25 | 21 | 5 | 0.000195942 | 37.78 |
| Qwen2.5-14B base | 48 | 5-25 | 21 | 5 | 0.000195941 | 44.75 |
| Qwen2.5-7B Instruct | 28 | 4-18 | 15 | 5 | 0.000280289 | 11.24 |
| Qwen2.5-7B base | 28 | 4-17 | 14 | 5 | 0.000280453 | 17.63 |

Consistency judgment: consistent. The all-layer raw residual metrics support the paper's depth-localized collapse, sustained Qwen/Mixtral near-rank-1 plateau, and late partial recovery claims.

## Metric Agreement Check

Across all model layers, `D_PR / d` agrees directionally with the other spectral summaries:

| Comparison | Correlation with `D_PR / d` |
|---|---:|
| Entropy effective rank, normalized | 0.966567 |
| Top-1 variance share | -0.745265 |
| Top-32 variance share | -0.763869 |

Consistency judgment: consistent. The paper should phrase the first correlation as normalized entropy effective rank, because the raw unnormalized entropy-rank correlation is lower.

## Qwen Base/Instruct Check

| Pair | Mean absolute `D_PR / d` difference | Mean relative difference | Maximum absolute difference | Max-difference layer |
|---|---:|---:|---:|---:|
| Qwen2.5-7B base vs instruct | 0.0000992 | -1.62% | 0.001793 | 27 |
| Qwen2.5-14B base vs instruct | 0.0000465 | -0.80% | 0.001367 | 47 |

Consistency judgment: consistent. The all-layer results support the claim that instruction tuning does not substantially change this geometry under the measured protocol.

## Mixtral Router Check

| Router statistic | Mean | Minimum | Maximum | Correlation with `D_PR / d` | Correlation with top-32 share |
|---|---:|---:|---:|---:|---:|
| Normalized router entropy | 0.995258 | 0.975184 | 0.999235 | -0.261073 | -0.036687 |
| Load imbalance | 1.191080 | 1.074112 | 1.418076 | 0.580486 | -0.324850 |

Consistency judgment: consistent with the current paper. Router entropy remains high, and the available correlations do not explain the near-rank-1 residual geometry as simple expert-load collapse.

## Sampled Mechanism Diagnostic Coverage

The following diagnostics are not every-layer diagnostics in the current artifacts. They are still useful because the sampled layers line up with the all-layer raw residual plateaus.

| Model | RMSNorm-cycle layers measured | Collapsed-cycle layers among measured layers | Notes |
|---|---|---|---|
| Mixtral-8x7B | 1, 2, 5, 10 | 2, 5, 10 | Consistent with near-rank-1 plateau 2-10. Layer 1 is pre-plateau and is not expected to behave like the collapsed layers. |
| Pythia-1.4B | 3, 4, 5, 10 | none | Consistent with Pythia not having a sustained near-rank-1 plateau. |
| Qwen2.5-14B base | 4, 5, 10, 20 | 5, 10, 20 | Consistent with plateau 5-25. Layer 4 is pre-onset. |
| Qwen2.5-14B Instruct | 4, 5, 10, 20 | 5, 10, 20 | Consistent with plateau 5-25. Layer 4 is pre-onset. |
| Qwen2.5-7B base | 3, 4, 5, 10, 20 | 4, 5, 10 | Consistent with plateau 4-17. Layer 3 is pre-onset and layer 20 is post-plateau. |
| Qwen2.5-7B Instruct | 3, 4, 5, 10, 20 | 4, 5, 10 | Consistent with plateau 4-18. Layer 3 is pre-onset and layer 20 is post-plateau. |

Consistency judgment: consistent but not exhaustive. The sampled RMSNorm-cycle results do not contradict the all-layer raw-spectrum story. However, they should remain described as sampled mechanism diagnostics unless the scripts are rerun over every block.

## Current Diagnostic Gaps

These claims are still based on selected layers in the current artifacts:

- Cross-layer top-PC alignment heatmaps in `data/diagnostics/rank1_cause/*/top_pc_alignment.csv`
- Normalization ablations in `data/diagnostics/rank1_cause/*/diagnostic_metrics.csv`
- Block-localization measurements in `data/diagnostics/rank1_cause/*/diagnostic_metrics.csv`
- RMSNorm directional compression in `data/diagnostics/rmsnorm_cycle/*/rmsnorm_directional_compression.csv`
- RMSNorm stage-cycle variance in `data/diagnostics/rmsnorm_cycle/*/rmsnorm_cycle_stage_variance.csv`
- W_down alignment in `data/diagnostics/rmsnorm_cycle/*/w_down_alignment.csv`

The Mixtral W_down CSV is empty in the current artifacts, so no Mixtral W_down appendix claim should be added.

## Paper Decision

Adding an appendix would make the paper better if it is framed as an all-layer validation of the residual-spectrum claims plus a coverage audit of the mechanism diagnostics.

Suggested appendix framing:

> Appendix A reports an all-layer audit of the raw residual-spectrum metrics used in the main text. The near-rank-1 intervals, hotspot layers, final/minimum recovery ratios, Qwen base/instruct comparisons, and Mixtral router statistics are consistent with the main claims. Mechanism diagnostics such as RMSNorm-cycle measurements, normalization ablations, block localization, and top-PC alignment are reported as sampled-layer diagnostics; they are not claimed to be exhaustive.

Do not add a table that lists every numeric metric for every model layer inside the paper unless required by a reviewer. A compact summary table plus pointers to the CSV artifacts is cleaner and stronger.

## Bottom Line

Good idea: yes, as a compact appendix.

Bad idea: yes, if it becomes a huge raw table dump or if it overstates sampled mechanism diagnostics as all-layer evidence.

Overall decision: adding a careful appendix would improve the paper; adding an overbroad every-layer mechanism appendix without rerunning diagnostics would weaken it.
