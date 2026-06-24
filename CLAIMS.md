# Results

We measure residual-stream geometry across eight pretrained language models: GPT-2 small, GPT-2 medium, Pythia-1.4B, Qwen2.5-7B base/instruct, Qwen2.5-14B base/instruct, and Mixtral-8x7B. The Phase 1 sweep uses Wikitext-103 validation text, fixed token budgets, block-input residual activations, centered covariance spectra, participation-ratio effective dimension, entropy effective rank, top-k variance concentration, feature-subspace novelty, and Mixtral router statistics. Follow-up diagnostics then inspect the suspected near rank-1 regime with rank-cause probes and RMSNorm-cycle probes: top-PC stability, normalization ablations, block localization, directional compression by RMSNorm, stage-wise variance through the block, and W_down alignment where available.

The main result is that Qwen2.5 and Mixtral develop a stable dominant direction in the raw pre-normalization residual stream. This direction can make raw covariance look nearly rank-1 across substantial depth ranges, but RMSNorm and token-wise normalization sharply suppress it before sublayer computation. The safe interpretation is therefore not that these models compute in a rank-1 space, but that their raw residual stream carries a large common-mode direction that normalization repeatedly removes from the computational view.

## Experimental Design Summary

The main Phase 1 results are stored in `data/results/`. Per-model metrics are in `*_metrics.csv`, transition novelty is in `*_novelty.csv`, model/run metadata is in `*_metadata.json`, and the summary tables are in `phase1_redundancy_summary.csv`, `table1_model_metadata.csv`, and `table2_compute_budget.csv`. Mixtral router statistics are stored in `mixtral_8x7b_router.csv`.

The rank-cause diagnostics are stored in `data/diagnostics/rank1_cause/`. They use `tokens=20000`, `seq_len=512`, and `sample_limit=4096`, and they measure normalization ablations, top-PC stability, top-PC projection correlations, and block-localization behavior at selected layers.

The RMSNorm-cycle diagnostics are stored in `data/diagnostics/rmsnorm_cycle/`. They use selected layers, `seq_len=1024`, `sample_limit=4096`, and 64 random directions for the directional-compression comparison. The Qwen and Pythia RMSNorm logs finish cleanly. Mixtral has usable RMSNorm-cycle compression and stage-variance CSVs, but `logs/rmsnorm_mixtral.log` contains a later CUDA OOM/conversion trace after a successful save, and `data/diagnostics/rmsnorm_cycle/mixtral_8x7b/w_down_alignment.csv` is empty. Mixtral W_down claims should therefore not be made from the current artifacts.

| Model | Tokens Observed Per Layer | Layers | Hidden Dim | Role |
|---|---:|---:|---:|---|
| GPT-2 small | 242,176 | 12 | 768 | small dense baseline |
| GPT-2 medium | 242,176 | 24 | 1024 | same-family scale |
| Pythia-1.4B | 247,296 | 24 | 2048 | intermediate dense bridge |
| Qwen2.5-7B base | 199,680 | 28 | 3584 | modern dense base |
| Qwen2.5-7B Instruct | 199,680 | 28 | 3584 | matched instruction-tuned 7B |
| Qwen2.5-14B base | 149,504 | 48 | 5120 | larger dense base |
| Qwen2.5-14B Instruct | 149,504 | 48 | 5120 | matched instruction-tuned 14B |
| Mixtral-8x7B | 74,752 | 32 | 4096 | MoE architecture contrast |

All results are single-run, fixed-sample measurements. There are no model seed sweeps, dataset robustness sweeps, or causal interventions yet. The right language is "we observe under this protocol," not "we prove."

## Claim 1: Residual-Stream Redundancy Is Strongly Non-Uniform Across Depth

Every model has a pronounced depth-local redundancy hotspot. The minimum normalized participation-ratio effective dimension, `D_PR / d`, appears early rather than at the final layer. This rejects a simple monotonic "deeper means more collapsed" story.

| Model | Minimum Layer | Normalized Depth | Minimum `D_PR / d` | `k90` at Hotspot | Top-32 Share at Hotspot |
|---|---:|---:|---:|---:|---:|
| Mixtral-8x7B | 2 | 0.065 | 0.000244 | 1 | 0.999916 |
| Qwen2.5-14B base | 5 | 0.106 | 0.000196 | 1 | 0.998848 |
| Qwen2.5-14B Instruct | 5 | 0.106 | 0.000196 | 1 | 0.998846 |
| Qwen2.5-7B base | 5 | 0.185 | 0.000280 | 1 | 0.998037 |
| Qwen2.5-7B Instruct | 5 | 0.185 | 0.000280 | 1 | 0.998267 |
| GPT-2 small | 3 | 0.273 | 0.001721 | 4 | 0.936675 |
| GPT-2 medium | 4 | 0.174 | 0.001493 | 5 | 0.927342 |
| Pythia-1.4B | 5 | 0.217 | 0.000894 | 353 | 0.805600 |

The recovery after the hotspot is also large. Qwen2.5-14B base rises by `44.75x` from minimum to final-layer `D_PR / d`; Qwen2.5-14B Instruct rises by `37.78x`; Mixtral rises by `37.12x`; Qwen2.5-7B base rises by `17.63x`. The residual stream therefore follows an early collapse, long plateau, and late partial recovery pattern.

Figure evidence:

![Qwen2.5-14B raw and normalized effective dimension ablation](data/diagnostics/rank1_cause/qwen2_5_14b/normalization_ablation_d_pr_norm.png)

![Mixtral raw and normalized effective dimension ablation](data/diagnostics/rank1_cause/mixtral_8x7b/normalization_ablation_d_pr_norm.png)

## Claim 2: Qwen2.5 And Mixtral Enter A Sustained Near Rank-1 Raw Residual Regime

The strongest raw-residual pattern is not merely low effective dimension. For Qwen2.5 and Mixtral, many layers are dominated by a single principal component under the criterion `top1_share >= 0.99` and `k90 <= 1`. GPT-2 and Pythia do not show the same sustained regime.

| Model | Extreme Layers | Count |
|---|---|---:|
| Qwen2.5-14B base | 5-25 | 21 |
| Qwen2.5-14B Instruct | 5-25 | 21 |
| Qwen2.5-7B Instruct | 4-18 | 15 |
| Qwen2.5-7B base | 4-17 | 14 |
| Mixtral-8x7B | 2-10 | 9 |
| GPT-2 small | none | 0 |
| GPT-2 medium | none | 0 |
| Pythia-1.4B | none | 0 |

The contrast matters. Pythia has a hotspot and some raw anisotropy, but its hotspot has `k90 = 353`, not `k90 = 1`. GPT-2 small and medium have low-dimensional layers, but not a long Qwen/Mixtral-style near rank-1 plateau.

Figure evidence:

![Qwen2.5-14B top-1 variance concentration under normalization ablations](data/diagnostics/rank1_cause/qwen2_5_14b/normalization_ablation_top1_share.png)

![Pythia-1.4B top-1 variance concentration under normalization ablations](data/diagnostics/rank1_cause/pythia_1_4b/normalization_ablation_top1_share.png)

## Claim 3: The Near Rank-1 Direction Is Stable Across The Collapsed Middle Layers

The collapsed plateau is not a sequence of unrelated one-dimensional directions. In Qwen2.5 and Mixtral, the top principal component is highly aligned across sampled middle and later layers.

For Qwen2.5-14B base, top-PC cosine similarities among collapsed and post-collapsed sampled inputs are approximately `0.999+` for pairs such as `L05_input` vs `L10_input`, `L10_input` vs `L20_input`, `L20_input` vs `L30_input`, and `L30_input` vs `L40_input`. Qwen2.5-14B Instruct shows the same pattern. Qwen2.5-7B also shows strong alignment from layers 4, 5, 10, 16, and 20. Mixtral shows near-perfect alignment from layers 2 through 20 in the sampled diagnostic.

Representative high-alignment pairs:

| Model | Representative Pairs | Top-PC Cosine Pattern |
|---|---|---|
| Qwen2.5-14B base | L05-L10, L10-L20, L20-L30, L30-L40 | `0.999+` |
| Qwen2.5-14B Instruct | L05-L10, L10-L20, L20-L30, L30-L40 | `0.999+` |
| Qwen2.5-7B base | L04-L05, L05-L10, L10-L16, L16-L20 | mostly `0.997+` to `0.999+` |
| Mixtral-8x7B | L02-L03, L03-L04, L04-L05, L05-L10, L10-L20 | `0.999+` |

This supports a persistent raw residual common direction. It is not evidence that all token representations become semantically identical.

Figure evidence:

![Qwen2.5-14B top-PC alignment heatmap](data/diagnostics/rank1_cause/qwen2_5_14b/top_pc_alignment_heatmap.png)

![Mixtral top-PC alignment heatmap](data/diagnostics/rank1_cause/mixtral_8x7b/top_pc_alignment_heatmap.png)

## Claim 4: The Apparent Collapse Is Removed By Normalization, So It Is Not A Rank-1 Computational Space

Token-wise L2/RMS normalization and RMSNorm views sharply reduce the raw top-PC concentration. This changes the interpretation. The raw residual stream can look near rank-1, but the normalized inputs used by sublayers remain much higher-dimensional.

The rank-cause diagnostics show that raw collapsed inputs become much less concentrated under token normalization. The RMSNorm-cycle diagnostics sharpen this further: in collapsed Qwen/Mixtral layers, RMSNorm compresses the raw top-PC direction much more strongly than random directions.

| Model | Layer | Top-PC Compression After RMSNorm | Random-Direction Mean Compression | Specificity vs Random |
|---|---:|---:|---:|---:|
| Qwen2.5-14B base | 5 | `1.77e-07` | `3.18e-02` | `5.55e-06` |
| Qwen2.5-14B Instruct | 5 | `1.76e-07` | `3.17e-02` | `5.54e-06` |
| Qwen2.5-7B base | 4 | `5.00e-07` | `2.71e-01` | `1.85e-06` |
| Qwen2.5-7B Instruct | 4 | `4.66e-07` | `2.94e-01` | `1.58e-06` |
| Mixtral-8x7B | 2 | `6.82e-06` | `4.78` | `1.43e-06` |

This is the core mechanism evidence. RMSNorm is not merely reducing all directions uniformly. In the collapsed layers, it specifically suppresses the raw dominant direction relative to random directions.

Figure evidence:

![Qwen2.5-14B RMSNorm directional compression](data/diagnostics/rmsnorm_cycle/qwen2_5_14b/rmsnorm_compression_ratio.png)

![Qwen2.5-7B RMSNorm directional compression](data/diagnostics/rmsnorm_cycle/qwen2_5_7b/rmsnorm_compression_ratio.png)

![Mixtral RMSNorm directional compression](data/diagnostics/rmsnorm_cycle/mixtral_8x7b/rmsnorm_compression_ratio.png)

## Claim 5: RMSNorm Creates A Repeated Corrective Cycle

The strongest paper-level frame is a cycle:

1. the raw residual stream becomes dominated by a stable direction,
2. RMSNorm suppresses that direction before sublayer computation,
3. attention outputs are not the primary source of the raw spike,
4. MLP/block outputs restore the raw residual dominance,
5. the next layer begins from another raw-dominant residual input.

The cycle-stage variance files measure the share of variance along the input top-PC direction at each stage. In collapsed layers, the raw input and block output often have near-total share along the top-PC direction, while RMSNorm input share falls near zero.

| Model | Layer | Raw Input Share | RMSNorm Input Share | Attention Output Share | MLP Output Share | Block Output Share |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-14B base | 5 | 0.9967 | 0.000114 | 0.001614 | 0.8083 | 0.9960 |
| Qwen2.5-14B base | 10 | 0.9917 | 0.000147 | 0.007436 | 0.0187 | 0.9897 |
| Qwen2.5-7B base | 4 | 0.9947 | 0.000052 | 0.02004 | 0.8987 | 0.9923 |
| Qwen2.5-7B base | 10 | 0.9884 | 0.000167 | 0.04322 | 0.0393 | 0.9876 |
| Mixtral-8x7B | 2 | 0.9997 | 0.000076 | 0.1440 | 0.0632 | 0.9993 |
| Mixtral-8x7B | 10 | 0.9813 | 0.000438 | 0.0684 | 0.0975 | 0.9755 |

The MLP association is strongest at onset layers. Later in the plateau, block outputs can restore the raw dominant direction even when the MLP output share along that exact top-PC direction is modest. The correct current phrase is therefore "MLP/block-associated" rather than "MLP weights alone cause the direction."

Figure evidence:

![Qwen2.5-14B layer 5 RMSNorm cycle variance share](data/diagnostics/rmsnorm_cycle/qwen2_5_14b/L05_cycle_variance_share.png)

![Qwen2.5-7B layer 4 RMSNorm cycle variance share](data/diagnostics/rmsnorm_cycle/qwen2_5_7b/L04_cycle_variance_share.png)

![Mixtral layer 2 RMSNorm cycle variance share](data/diagnostics/rmsnorm_cycle/mixtral_8x7b/L02_cycle_variance_share.png)

## Claim 6: Collapse Onset Is Associated With MLP/Block Outputs, Not Attention Outputs Or Normalized Inputs

Block-localization diagnostics support the onset story. Around the first collapsed layer, attention outputs and normalized inputs remain much higher-dimensional, while MLP outputs and block outputs can become near rank-1.

For Qwen2.5-14B base:

| Layer/Capture | `D_PR / d` | Top-1 Share | `k90` |
|---|---:|---:|---:|
| L04 attention output | 0.02554 | 0.0434 | 499 |
| L04 input norm | 0.01511 | 0.0604 | 412 |
| L04 MLP output | 0.000195 | 0.9997 | 1 |
| L04 block output | 0.000196 | 0.9983 | 1 |
| L05 input | 0.000196 | 0.9983 | 1 |

For Qwen2.5-7B base:

| Layer/Capture | `D_PR / d` | Top-1 Share | `k90` |
|---|---:|---:|---:|
| L03 attention output | 0.03806 | 0.0386 | 439 |
| L03 input norm | 0.02811 | 0.0533 | 426 |
| L03 MLP output | 0.000280 | 0.9991 | 1 |
| L03 block output | 0.000281 | 0.9971 | 1 |
| L04 input | 0.000281 | 0.9971 | 1 |

This localizes the onset to block/MLP outputs in Qwen. It does not prove the underlying cause is only W_down or only the residual connection.

Figure evidence:

![Qwen2.5-14B block-localization top-1 share](data/diagnostics/rank1_cause/qwen2_5_14b/block_localization_top1_share.png)

![Qwen2.5-7B block-localization top-1 share](data/diagnostics/rank1_cause/qwen2_5_7b/block_localization_top1_share.png)

## Claim 7: W_down Alignment Is Suggestive But Not A Complete Cause

The W_down diagnostics test whether the top output singular direction of the MLP down-projection aligns with the raw residual top PC. The result is mixed.

| Model | Layer Pattern | Interpretation |
|---|---|---|
| Qwen2.5-7B base/instruct | alignment is high after onset, around `0.70` to `0.82` from layers 4, 5, 10, and 20 | W_down may help sustain or shape the direction |
| Qwen2.5-14B base/instruct | alignment is weak at onset, around `0.08` to `0.19` at layers 4 and 5, then moderate later, around `0.59` to `0.65` | W_down alone does not explain onset |
| Pythia-1.4B | alignment is high, around `0.65` to `0.88`, without a Qwen-style sustained near rank-1 plateau | alignment is not sufficient for the phenomenon |
| Mixtral-8x7B | current W_down CSV is empty | no current W_down claim |

This means the MLP/block-output association is real, but the weight-space mechanism is not settled. A cleaner statement is that MLP/block outputs are associated with onset and restoration of the raw dominant direction. A stronger W_down causal claim is not supported.

Figure evidence:

![Qwen2.5-7B W_down alignment](data/diagnostics/rmsnorm_cycle/qwen2_5_7b/w_down_alignment.png)

![Qwen2.5-14B W_down alignment](data/diagnostics/rmsnorm_cycle/qwen2_5_14b/w_down_alignment.png)

![Pythia W_down alignment](data/diagnostics/rmsnorm_cycle/pythia_1_4b/w_down_alignment.png)

## Claim 8: Instruction Tuning Does Not Substantially Change The Geometry In Qwen2.5

The original hypothesis that instruction tuning would strongly alter residual geometry is not supported by the Qwen2.5 base/instruct comparisons. The base and instruct models have nearly identical hotspot locations, normalized effective dimensions, top-PC stability, normalization behavior, and RMSNorm-cycle behavior.

| Pair | Mean Absolute `D_PR / d` Difference | Mean Relative Difference | Maximum Absolute Difference | Shared Hotspot |
|---|---:|---:|---:|---|
| Qwen2.5-7B base vs instruct | `9.92e-05` | `-1.62%` | `0.00179` at final layer | layer 5 |
| Qwen2.5-14B base vs instruct | `4.65e-05` | `-0.80%` | `0.00137` at final layer | layer 5 |

The better paper claim is that this geometry is largely preserved through instruction tuning, at least for Qwen2.5 under this dataset and measurement protocol.

Figure evidence:

![Qwen2.5-14B Instruct top-PC alignment heatmap](data/diagnostics/rank1_cause/qwen2_5_14b_instruct/top_pc_alignment_heatmap.png)

![Qwen2.5-14B Instruct RMSNorm directional compression](data/diagnostics/rmsnorm_cycle/qwen2_5_14b_instruct/rmsnorm_compression_ratio.png)

## Claim 9: Mixtral Collapse Is Not Explained By Simple Router Imbalance

Mixtral is architecturally different and has the lowest mean normalized effective dimension in the Phase 1 summary, but its residual collapse is not explained by aggregate router collapse. Router entropy is near maximal and expert load is fairly balanced.

| Statistic | Value |
|---|---:|
| Mixtral mean `D_PR / d` | 0.001847 |
| Mixtral minimum `D_PR / d` | 0.000244 |
| Mixtral hotspot layer | 2 |
| Mixtral extreme near rank-1 layers | 2-10 |
| Mean normalized router entropy | 0.995 |
| Minimum normalized router entropy | 0.975 |
| Mean load imbalance | 1.191 |
| Maximum load imbalance | 1.418 |

Within Mixtral, router correlations do not give a simple explanation:

| Pair | Correlation |
|---|---:|
| `D_PR / d` vs router entropy norm | -0.261 |
| `D_PR / d` vs load imbalance | 0.580 |
| top-32 variance share vs load imbalance | -0.325 |
| top-32 variance share vs router entropy norm | -0.037 |

The router is near-max entropy across layers while the raw residual stream still becomes nearly rank-1 in layers 2-10. Token-level routing structure, expert identity persistence, or expert-output geometry may still matter, but simple aggregate router imbalance is not the explanation.

Figure evidence:

![Mixtral RMSNorm-cycle variance share by layer](data/diagnostics/rmsnorm_cycle/mixtral_8x7b/cycle_variance_share_by_layer.png)

![Mixtral block-localization top-1 share](data/diagnostics/rank1_cause/mixtral_8x7b/block_localization_top1_share.png)

## Claim 10: Pythia And GPT-2 Are Essential Contrast Models

Pythia and GPT-2 show that the Qwen/Mixtral pattern is not universal across the measured transformer families. Pythia has the highest mean normalized effective dimension and highest mean feature-subspace novelty. GPT-2 has early low-dimensional hotspots but no sustained near rank-1 plateau.

| Model | Mean `D_PR / d` | Mean Feature-Subspace Novelty | Near Rank-1 Plateau? |
|---|---:|---:|---|
| Pythia-1.4B | 0.012551 | 0.409332 | no |
| GPT-2 medium | 0.007067 | 0.247226 | no |
| Qwen2.5-7B base | 0.005694 | 0.362506 | yes |
| GPT-2 small | 0.005506 | 0.334623 | no |
| Qwen2.5-14B base | 0.002826 | 0.283365 | yes |
| Mixtral-8x7B | 0.001847 | 0.304971 | yes |

This is important for the paper narrative. The phenomenon is not "all transformers collapse this way." It is architecture- and family-dependent under the current protocol.

Figure evidence:

![Pythia block-localization top-1 share](data/diagnostics/rank1_cause/pythia_1_4b/block_localization_top1_share.png)

![Pythia RMSNorm-cycle variance share by layer](data/diagnostics/rmsnorm_cycle/pythia_1_4b/cycle_variance_share_by_layer.png)

## Claim 11: Metric Agreement Is Strong For The Raw-Residual Observation

The main raw-residual redundancy story is not an artifact of one metric. Effective dimension, entropy effective rank, and spectral concentration agree directionally across layers and models.

| Metric Pair | Correlation |
|---|---:|
| `D_PR / d` vs entropy effective rank norm | 0.967 |
| `D_PR / d` vs top-1 variance share | -0.745 |
| `D_PR / d` vs top-32 variance share | -0.764 |
| entropy effective rank norm vs top-32 variance share | -0.858 |
| top-1 variance share vs top-32 variance share | 0.988 |

Feature-subspace novelty does not rank models exactly like effective dimension, and that is useful rather than contradictory. It measures how much the dominant subspace changes across layers, not just how many directions are active within one layer.

## Claims Not Supported By The Current Evidence

The following statements should not be made as paper claims:

- The model computes in a rank-1 space.
- The rank collapse is semantic collapse.
- The dominant direction is functionally irrelevant.
- RMSNorm is functionally necessary.
- Removing RMSNorm would break the model.
- W_down alone causes the dominant direction.
- Instruction tuning causes the Qwen middle-layer geometry.
- MoE routing imbalance explains Mixtral collapse.
- MoE necessarily increases representation diversity.
- Larger models always have higher effective dimension.
- These patterns are robust across datasets, checkpoints, sequence lengths, and seeds.

## Conclusion And Summary

The results support a sharper paper narrative than a broad atlas of representational redundancy. Under this protocol, Qwen2.5 and Mixtral exhibit a stable dominant direction in the raw pre-normalization residual stream. This direction produces near rank-1 raw covariance across many middle layers, but normalization sharply suppresses it before sublayer computation. The phenomenon is preserved across Qwen base/instruct pairs, appears in Mixtral despite balanced router usage, and is not present in the same sustained form in GPT-2 or Pythia.

The most defensible central claim is:

> Qwen2.5 and Mixtral develop a stable common-mode direction in the raw pre-normalization residual stream. RMSNorm suppresses this direction before sublayer computation, so the apparent raw rank collapse is not collapse of normalized computational geometry.

The key remaining missing experiment is causal. A top-PC ablation with loss or logit-KL, compared against random-direction ablations, is needed to determine whether the dominant raw direction is useful signal, inert bookkeeping, or harmful anisotropy.

## Table Of Claims

| Claim | Status | Primary Evidence | Important Boundary |
|---|---|---|---|
| Residual-stream redundancy is non-uniform across depth | Strongly supported | `phase1_redundancy_summary.csv`, per-model metrics | Block-input residual protocol, not final post-block-only geometry |
| Qwen2.5 and Mixtral enter sustained near rank-1 raw residual regimes | Strongly supported | `top1_share >= 0.99`, `k90 <= 1`, extreme layer counts | Raw residual covariance only |
| The top direction is stable across collapsed layers | Strongly supported | `top_pc_alignment.csv`, alignment heatmaps | Stability is geometric, not semantic identity |
| Normalization removes the apparent collapse | Strongly supported | normalization ablations, RMSNorm-cycle compression | Does not prove functional necessity |
| RMSNorm acts as a direction-specific geometric suppressor | Strongly supported as geometry | top-PC compression vs random-direction compression | Not yet a causal intervention |
| MLP/block outputs are associated with onset/restoration | Supported | block-localization diagnostics and cycle-stage variance | W_down alone is not established as cause |
| Instruction tuning preserves Qwen geometry | Supported | base/instruct metric differences and shared hotspots | Only Qwen2.5 pairs under this protocol |
| Mixtral collapse is not simple router imbalance | Supported for aggregate routing | router entropy, load imbalance, weak correlations | Token-level routing may still matter |
| Pythia and GPT-2 are contrast models | Supported | no sustained near rank-1 plateau, higher Pythia novelty | Not a universal transformer claim |
| Metric agreement is broad | Supported | cross-metric correlations | Novelty measures a different object |
| Dominant direction is functionally irrelevant | Not established | needs top-PC ablation | Do not claim yet |
| Sequence length and dataset robustness | Not established | mixed seq_len diagnostics, single corpus | Needs direct matched checks |

## Recommended Next Analyses

1. Run a causal top-PC ablation with loss/logit-KL at Qwen collapsed layers and random-direction controls.
2. Check whether the near rank-1 direction aligns with token position, frequency, norm, BOS/EOS, punctuation, or corpus artifacts.
3. Repeat only the most surprising Qwen/Mixtral layers on a tiny second corpus as a sanity check.
4. Rerun Mixtral W_down alignment cleanly; the current Mixtral W_down output is empty.
5. For Mixtral, compute geometry separately by routed expert or expert-output group.
6. Add final post-block residual state measurements to see whether late recovery continues after the final block.
