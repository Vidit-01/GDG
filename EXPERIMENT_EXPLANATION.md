# Residual Geometry Experiment Explanation

This document explains what we did, how we did it, what we found, and what the findings mean. It is written for team members who have not followed every intermediate run but need to understand the experiment well enough to discuss, critique, extend, or help write the paper.

The short version is this:

> We measured residual-stream geometry in several pretrained language models. Qwen2.5 and Mixtral develop a stable dominant direction in the raw pre-normalization residual stream, sometimes making the raw covariance look almost rank-1 across many middle layers. But RMSNorm sharply suppresses this direction before sublayer computation, so the apparent raw rank collapse is not the same thing as collapse of the model's normalized computational representation.

The strongest current paper claim is not "transformers compute in rank 1." That claim is wrong. The stronger and safer claim is that some modern RMSNorm-based models carry a large, stable common-mode direction in the raw residual stream, and RMSNorm repeatedly removes or suppresses that direction before computation.

## 1. Why We Ran This Experiment

The original broad question was about representational redundancy:

> Do pretrained transformers use their residual-stream dimensions uniformly, or do some layers become highly redundant or low-dimensional?

The more specific questions became:

1. Does residual-stream effective dimension vary across depth?
2. Are there architecture-specific redundancy profiles?
3. Do base and instruction-tuned models differ geometrically?
4. Does a MoE model such as Mixtral look more diverse or less redundant?
5. If a near rank-1 regime appears, is it a true collapse of the representation or only a raw pre-normalization artifact?
6. If normalization removes the collapse, does RMSNorm behave like a geometric corrective?

The surprising discovery is that the most interesting story is not generic redundancy. It is a difference between raw residual geometry and normalized computational geometry.

## 2. One-Paragraph Experiment Design

We ran frozen pretrained causal language models on Wikitext-103 validation text. For each model, we captured residual-stream activations entering transformer blocks, treated tokens as samples, computed centered covariance spectra per layer, and summarized the spectra using effective dimension, entropy effective rank, top-k variance share, and related metrics. We then ran targeted diagnostics on the suspected near rank-1 layers: normalization ablations, top-PC alignment across layers, block-localization captures, RMSNorm directional compression tests, stage-wise variance through the block, Mixtral router statistics, and W_down alignment where available.

The authoritative records are:

- `data/results/` for the Phase 1 model sweep.
- `data/diagnostics/rank1_cause/` for normalization, top-PC, projection, and block-localization diagnostics.
- `data/diagnostics/rmsnorm_cycle/` for RMSNorm-cycle diagnostics.
- `logs/` for diagnostic run logs and caveats.

`CLAIMS.md` contains the paper-style results summary. This file is the longer explanation of what each part means.

## 3. Model Suite And Data Protocol

The actual analyzed model set is recorded in `data/results/table2_compute_budget.csv`.

| Model | Hugging Face ID | Role | Tokens Observed Per Layer | Layers | Hidden Size | Seq Len | Batch Size |
|---|---|---|---:|---:|---:|---:|---:|
| GPT-2 small | `openai-community/gpt2` | small dense baseline | 242,176 | 12 | 768 | 512 | 8 |
| GPT-2 medium | `openai-community/gpt2-medium` | same-family scale | 242,176 | 24 | 1024 | 512 | 4 |
| Pythia-1.4B | `EleutherAI/pythia-1.4b` | intermediate dense bridge | 247,296 | 24 | 2048 | 512 | 2 |
| Qwen2.5-7B base | `Qwen/Qwen2.5-7B` | modern dense base | 199,680 | 28 | 3584 | 512 | 1 |
| Qwen2.5-7B Instruct | `Qwen/Qwen2.5-7B-Instruct` | matched instruction-tuned 7B | 199,680 | 28 | 3584 | 512 | 1 |
| Qwen2.5-14B base | `Qwen/Qwen2.5-14B` | larger dense base | 149,504 | 48 | 5120 | 512 | 1 |
| Qwen2.5-14B Instruct | `Qwen/Qwen2.5-14B-Instruct` | matched instruction-tuned 14B | 149,504 | 48 | 5120 | 512 | 1 |
| Mixtral-8x7B | `mistralai/Mixtral-8x7B-v0.1` | MoE architecture contrast | 74,752 | 32 | 4096 | 512 | 1 |

All Phase 1 runs used:

- dataset: `Salesforce/wikitext`
- config: `wikitext-103-v1`
- split: `validation`
- activation dtype: `torch.bfloat16`
- covariance dtype: `torch.float32`
- device: CUDA

Important limitation: this is a fixed-sample, single-run study. We do not yet have model seed sweeps, dataset sweeps, sequence-length robustness sweeps, or causal interventions.

## 4. What We Captured

### 4.1 Phase 1 Residual Inputs

The Phase 1 sweep captures the residual stream entering each transformer block. In code terms, this is done with forward pre-hooks on transformer blocks.

For each layer, each token activation is treated as one sample:

```text
X_layer shape = [number_of_tokens, hidden_dimension]
```

The analysis centers the token cloud:

```text
X_centered = X_layer - mean(X_layer over tokens)
```

Then it computes the covariance spectrum:

```text
C = X_centered^T X_centered / (n - 1)
```

The eigenvalues of this covariance matrix tell us how variance is distributed across directions.

### 4.2 Rank-Cause Diagnostics

The rank-cause diagnostics capture additional views at selected layers:

- block input: `Lxx_input`
- local block input: `Lxx_input_local`
- normalized input: `Lxx_input_norm`
- attention output: `Lxx_attn_out`
- post-attention normalized view: `Lxx_post_attn_norm`
- MLP output: `Lxx_mlp_out`
- block output: `Lxx_block_output`

These diagnostics also compute spectra for several activation variants:

| Variant | Meaning |
|---|---|
| `raw` | original captured activation |
| `token_l2` | each token vector divided by its L2 norm |
| `token_rms` | each token vector divided by its RMS norm |
| `feature_standardized` | each feature centered and standardized across tokens |
| `remove_top1` | centered activation after removing top principal component |
| `remove_top5` | centered activation after removing top five principal components |

The point of these variants is to distinguish true low-dimensional token geometry from a large radial/common direction in the raw residual stream.

### 4.3 RMSNorm-Cycle Diagnostics

The RMSNorm-cycle diagnostics capture the same layer at multiple stages:

```text
input_local -> input_norm -> attn_out -> post_attn_norm -> mlp_out -> block_output
```

For each selected layer, the diagnostic:

1. computes the top principal component of the raw input,
2. measures variance along that direction before RMSNorm,
3. measures variance along the same direction after RMSNorm,
4. compares the compression ratio against random directions,
5. tracks how much each block stage expresses the raw input top-PC direction,
6. optionally estimates W_down top output direction alignment.

This is the diagnostic that turned the paper from a descriptive redundancy study into a sharper RMSNorm/common-mode geometry story.

## 5. Metrics Explained In Plain English

### 5.1 Participation-Ratio Effective Dimension

Let the covariance eigenvalues be:

```text
lambda_1, lambda_2, ..., lambda_d
```

The participation-ratio effective dimension is:

```text
D_PR = (sum_i lambda_i)^2 / sum_i lambda_i^2
```

Intuition:

- If variance is evenly spread across many dimensions, `D_PR` is large.
- If almost all variance lies in one direction, `D_PR` approaches 1.

We usually report normalized effective dimension:

```text
D_PR / d
```

where `d` is hidden dimension.

### 5.2 Entropy Effective Rank

Normalize eigenvalues into variance shares:

```text
p_i = lambda_i / sum_j lambda_j
```

Then compute:

```text
D_entropy = exp(-sum_i p_i log p_i)
```

This is another effective-rank measure. It is less aggressively dominated by the largest eigenvalue than participation ratio, but it should move in the same direction if the story is real.

### 5.3 Top-1, Top-10, And Top-32 Variance Share

These ask:

```text
How much total variance is explained by the largest 1, 10, or 32 principal directions?
```

If top-1 share is near 1.0, one direction explains almost all centered variance.

### 5.4 k90 And k95

`k90` is the number of principal components needed to explain 90 percent of variance.

- `k90 = 1` means one direction explains at least 90 percent of variance.
- Large `k90` means variance is more distributed.

### 5.5 Top Principal Component

The top principal component, or top PC, is the direction of maximum variance in the centered token cloud.

In this project, "dominant direction" means the top PC of the raw residual stream in a given layer.

### 5.6 Feature-Subspace Novelty

Feature-subspace novelty compares the top principal subspace of one layer to the next layer. Low novelty means consecutive layers' dominant subspaces are similar. Higher novelty means the dominant subspace changes more.

This is not the same as effective dimension. A layer can be low-dimensional but change direction a lot across depth, or high-dimensional but have stable top directions.

### 5.7 RMSNorm Directional Compression

For a raw input activation `h` and its top PC `v`, we compute:

```text
raw_var_v = Var(h @ v)
norm_var_v = Var(RMSNorm(h) @ v)
compression_v = norm_var_v / raw_var_v
```

Then we compare `compression_v` to compression along random directions:

```text
specificity_vs_random = compression_top_pc / mean(compression_random_directions)
```

If this number is tiny, RMSNorm is not merely scaling everything equally. It is suppressing the raw dominant direction much more than typical random directions.

## 6. What We Found

## Finding 1: Redundancy Is Strongly Non-Uniform Across Depth

Every model has a depth-local redundancy hotspot. The lowest effective dimension occurs early or early-middle, not at the final layer.

| Model | Minimum Layer | Normalized Depth | Minimum `D_PR / d` | `k90` at Hotspot | Top-32 Share |
|---|---:|---:|---:|---:|---:|
| Mixtral-8x7B | 2 | 0.065 | 0.000244 | 1 | 0.999916 |
| Qwen2.5-14B base | 5 | 0.106 | 0.000196 | 1 | 0.998848 |
| Qwen2.5-14B Instruct | 5 | 0.106 | 0.000196 | 1 | 0.998846 |
| Qwen2.5-7B base | 5 | 0.185 | 0.000280 | 1 | 0.998037 |
| Qwen2.5-7B Instruct | 5 | 0.185 | 0.000280 | 1 | 0.998267 |
| GPT-2 small | 3 | 0.273 | 0.001721 | 4 | 0.936675 |
| GPT-2 medium | 4 | 0.174 | 0.001493 | 5 | 0.927342 |
| Pythia-1.4B | 5 | 0.217 | 0.000894 | 353 | 0.805600 |

The profile is not monotonic collapse. The typical shape is:

1. relatively high effective dimension at the first residual state,
2. sharp collapse within the first few layers,
3. long low-dimensional plateau,
4. partial recovery near the final layers.

The final/minimum recovery ratios are large:

| Model | Final `D_PR / d` divided by minimum `D_PR / d` |
|---|---:|
| Qwen2.5-14B base | 44.75x |
| Qwen2.5-14B Instruct | 37.78x |
| Mixtral-8x7B | 37.12x |
| Qwen2.5-7B base | 17.63x |
| GPT-2 medium | 15.60x |
| Qwen2.5-7B Instruct | 11.24x |
| Pythia-1.4B | 9.91x |
| GPT-2 small | 2.98x |

Interpretation:

The residual stream has a depth-dependent bottleneck profile. The interesting region is not simply "late layers become redundant." Instead, early and middle layers can become highly anisotropic, then later layers partially re-expand.

Figure examples:

![Qwen2.5-14B normalized effective dimension ablation](data/diagnostics/rank1_cause/qwen2_5_14b/normalization_ablation_d_pr_norm.png)

![Mixtral normalized effective dimension ablation](data/diagnostics/rank1_cause/mixtral_8x7b/normalization_ablation_d_pr_norm.png)

## Finding 2: Qwen2.5 And Mixtral Have A Sustained Near Rank-1 Raw Residual Regime

Using the criterion:

```text
top1_share >= 0.99 and k90 <= 1
```

we find sustained near rank-1 raw residual regimes in Qwen2.5 and Mixtral.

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

This is why Qwen and Mixtral are the central models. Their raw residual covariance is not just "somewhat low-dimensional." For many layers, the first principal component alone explains almost all variance.

Contrast:

- GPT-2 small and medium have low-dimensional hotspots, but no sustained near rank-1 plateau.
- Pythia has raw anisotropy, but its hotspot has `k90 = 353`, which is completely different from Qwen/Mixtral's `k90 = 1`.

Figure examples:

![Qwen2.5-14B top-1 share ablation](data/diagnostics/rank1_cause/qwen2_5_14b/normalization_ablation_top1_share.png)

![Pythia top-1 share ablation](data/diagnostics/rank1_cause/pythia_1_4b/normalization_ablation_top1_share.png)

## Finding 3: The Dominant Direction Is Stable Across Layers

The near rank-1 plateau could have meant two different things:

1. each layer independently has a different low-rank direction,
2. the same direction persists across many layers.

The diagnostics support the second interpretation.

For Qwen2.5-14B base and instruct, the top-PC cosine similarity among sampled collapsed and middle-layer inputs is approximately `0.999+` for many non-adjacent pairs. Qwen2.5-7B shows the same pattern from layers 4, 5, 10, 16, and 20. Mixtral shows near-perfect alignment from layers 2 through 20 in the sampled diagnostics.

Representative summary:

| Model | Representative Stable Region | Alignment Pattern |
|---|---|---|
| Qwen2.5-14B base | L05, L10, L20, L30, L40 | mostly `0.999+` |
| Qwen2.5-14B Instruct | L05, L10, L20, L30, L40 | mostly `0.999+` |
| Qwen2.5-7B base | L04, L05, L10, L16, L20 | mostly `0.997+` to `0.999+` |
| Mixtral-8x7B | L02, L03, L04, L05, L10, L20 | mostly `0.999+` |

Why this matters:

If the dominant direction were different at every layer, the result would be less mechanistically coherent. The stability suggests a persistent common-mode direction in the raw residual stream.

Figure examples:

![Qwen2.5-14B top-PC alignment heatmap](data/diagnostics/rank1_cause/qwen2_5_14b/top_pc_alignment_heatmap.png)

![Mixtral top-PC alignment heatmap](data/diagnostics/rank1_cause/mixtral_8x7b/top_pc_alignment_heatmap.png)

## Finding 4: Normalization Removes The Apparent Collapse

This is the key interpretive turn.

The raw residual stream can look nearly rank-1. But when we apply token-wise L2 normalization, token-wise RMS normalization, or inspect RMSNorm-normalized sublayer inputs, the apparent collapse largely disappears.

This means:

> The model is not simply computing in a rank-1 space. The raw residual stream contains a huge common direction, but the normalized computational view is much higher-dimensional.

The strongest evidence comes from RMSNorm directional compression.

| Model | Layer | Top-PC Compression | Random-Direction Mean Compression | Specificity vs Random |
|---|---:|---:|---:|---:|
| Qwen2.5-14B base | 5 | `1.77e-07` | `3.18e-02` | `5.55e-06` |
| Qwen2.5-14B Instruct | 5 | `1.76e-07` | `3.17e-02` | `5.54e-06` |
| Qwen2.5-7B base | 4 | `5.00e-07` | `2.71e-01` | `1.85e-06` |
| Qwen2.5-7B Instruct | 4 | `4.66e-07` | `2.94e-01` | `1.58e-06` |
| Mixtral-8x7B | 2 | `6.82e-06` | `4.78` | `1.43e-06` |

How to read this table:

- `Top-PC Compression` is `Var(after RMSNorm along raw top PC) / Var(raw along raw top PC)`.
- Smaller means stronger suppression.
- The random-direction mean is the same ratio averaged over random directions.
- The `specificity_vs_random` column is the top-PC compression divided by the random-direction mean.
- Values such as `5.55e-06` mean the raw top-PC direction is suppressed far more strongly than typical random directions.

This is not a small effect. It is orders of magnitude.

Figure examples:

![Qwen2.5-14B RMSNorm compression](data/diagnostics/rmsnorm_cycle/qwen2_5_14b/rmsnorm_compression_ratio.png)

![Qwen2.5-7B RMSNorm compression](data/diagnostics/rmsnorm_cycle/qwen2_5_7b/rmsnorm_compression_ratio.png)

![Mixtral RMSNorm compression](data/diagnostics/rmsnorm_cycle/mixtral_8x7b/rmsnorm_compression_ratio.png)

## Finding 5: RMSNorm Fits A Repeated Corrective Cycle

The stage-wise diagnostics support a repeated cycle:

```text
raw residual dominance
  -> RMSNorm suppression
  -> attention does not primarily inject the spike
  -> MLP/block output restores raw dominance
  -> next layer starts from dominant raw residual again
```

The table below shows variance share along the raw input top-PC direction at different stages.

| Model | Layer | Raw Input Share | RMSNorm Input Share | Attention Output Share | MLP Output Share | Block Output Share |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-14B base | 5 | 0.9967 | 0.000114 | 0.001614 | 0.8083 | 0.9960 |
| Qwen2.5-14B base | 10 | 0.9917 | 0.000147 | 0.007436 | 0.0187 | 0.9897 |
| Qwen2.5-7B base | 4 | 0.9947 | 0.000052 | 0.02004 | 0.8987 | 0.9923 |
| Qwen2.5-7B base | 10 | 0.9884 | 0.000167 | 0.04322 | 0.0393 | 0.9876 |
| Mixtral-8x7B | 2 | 0.9997 | 0.000076 | 0.1440 | 0.0632 | 0.9993 |
| Mixtral-8x7B | 10 | 0.9813 | 0.000438 | 0.0684 | 0.0975 | 0.9755 |

How to read this:

- In collapsed raw inputs, the raw top-PC direction explains nearly all variance.
- After RMSNorm, the same direction explains almost none of the normalized variance.
- Attention output is not usually the main source of the raw spike.
- Block output often restores the raw dominant direction.

This is why the "RMSNorm as geometric corrective" frame is compelling. RMSNorm repeatedly suppresses the dominant raw direction before computation.

Figure examples:

![Qwen2.5-14B layer 5 RMSNorm cycle](data/diagnostics/rmsnorm_cycle/qwen2_5_14b/L05_cycle_variance_share.png)

![Qwen2.5-7B layer 4 RMSNorm cycle](data/diagnostics/rmsnorm_cycle/qwen2_5_7b/L04_cycle_variance_share.png)

![Mixtral layer 2 RMSNorm cycle](data/diagnostics/rmsnorm_cycle/mixtral_8x7b/L02_cycle_variance_share.png)

## Finding 6: Collapse Onset Is MLP/Block-Associated, But W_down Is Not The Whole Cause

Around the onset of collapse in Qwen, attention outputs and normalized inputs are not collapsed, while MLP outputs and block outputs become near rank-1.

For Qwen2.5-14B base:

| Capture | `D_PR / d` | Top-1 Share | `k90` |
|---|---:|---:|---:|
| L04 attention output | 0.02554 | 0.0434 | 499 |
| L04 input norm | 0.01511 | 0.0604 | 412 |
| L04 MLP output | 0.000195 | 0.9997 | 1 |
| L04 block output | 0.000196 | 0.9983 | 1 |
| L05 input | 0.000196 | 0.9983 | 1 |

For Qwen2.5-7B base:

| Capture | `D_PR / d` | Top-1 Share | `k90` |
|---|---:|---:|---:|
| L03 attention output | 0.03806 | 0.0386 | 439 |
| L03 input norm | 0.02811 | 0.0533 | 426 |
| L03 MLP output | 0.000280 | 0.9991 | 1 |
| L03 block output | 0.000281 | 0.9971 | 1 |
| L04 input | 0.000281 | 0.9971 | 1 |

This supports localization:

> The raw dominant direction appears at MLP/block outputs rather than attention outputs or normalized sublayer inputs.

But localization is not a complete cause. W_down alignment is mixed:

| Model | W_down Pattern | Interpretation |
|---|---|---|
| Qwen2.5-7B base/instruct | high after onset, around `0.70` to `0.82` | W_down may help sustain or shape the direction |
| Qwen2.5-14B base/instruct | weak at onset, around `0.08` to `0.19`, moderate later, around `0.59` to `0.65` | W_down alone does not explain onset |
| Pythia-1.4B | high, around `0.65` to `0.88`, but no sustained Qwen-like plateau | alignment is not sufficient |
| Mixtral-8x7B | current W_down CSV is empty | no current W_down claim |

The correct current statement is:

> MLP/block outputs are associated with onset and restoration of the raw dominant direction, but the exact weight-space or activation-space mechanism remains open.

This is an important unresolved gap, not a minor footnote.

Figure examples:

![Qwen2.5-14B block localization](data/diagnostics/rank1_cause/qwen2_5_14b/block_localization_top1_share.png)

![Qwen2.5-7B block localization](data/diagnostics/rank1_cause/qwen2_5_7b/block_localization_top1_share.png)

![Qwen2.5-7B W_down alignment](data/diagnostics/rmsnorm_cycle/qwen2_5_7b/w_down_alignment.png)

![Qwen2.5-14B W_down alignment](data/diagnostics/rmsnorm_cycle/qwen2_5_14b/w_down_alignment.png)

## Finding 7: Instruction Tuning Preserves The Measured Qwen2.5 Geometry

The Qwen base and instruct pairs are very similar under these measurements.

| Pair | Mean Absolute `D_PR / d` Difference | Mean Relative Difference | Maximum Absolute Difference | Shared Hotspot |
|---|---:|---:|---:|---|
| Qwen2.5-7B base vs instruct | `9.92e-05` | `-1.62%` | `0.00179` at final layer | layer 5 |
| Qwen2.5-14B base vs instruct | `4.65e-05` | `-0.80%` | `0.00137` at final layer | layer 5 |

Interpretation:

Instruction tuning does not appear to create the middle-layer raw residual geometry in Qwen2.5. The measured geometry seems largely inherited from the base model and preserved through instruction tuning.

Boundary:

This is only for Qwen2.5, Wikitext-103 validation, and this measurement protocol. It is not a general claim about all instruction tuning.

Figure examples:

![Qwen2.5-14B Instruct alignment](data/diagnostics/rank1_cause/qwen2_5_14b_instruct/top_pc_alignment_heatmap.png)

![Qwen2.5-14B Instruct RMSNorm compression](data/diagnostics/rmsnorm_cycle/qwen2_5_14b_instruct/rmsnorm_compression_ratio.png)

## Finding 8: Mixtral Collapse Is Not Explained By Simple Router Imbalance

Mixtral is important because it is the MoE architecture contrast. It has a strong raw residual collapse:

- mean `D_PR / d`: `0.001847`
- minimum `D_PR / d`: `0.000244`
- hotspot layer: `2`
- extreme near rank-1 layers: `2-10`

But its router is not collapsed in the simple aggregate sense:

- mean normalized router entropy: `0.995`
- minimum normalized router entropy: `0.975`
- mean load imbalance: `1.191`
- maximum load imbalance: `1.418`

Router correlations are not enough to explain the residual geometry:

| Pair | Correlation |
|---|---:|
| `D_PR / d` vs router entropy norm | -0.261 |
| `D_PR / d` vs load imbalance | 0.580 |
| top-32 variance share vs load imbalance | -0.325 |
| top-32 variance share vs router entropy norm | -0.037 |

Interpretation:

Mixtral's collapse is not caused by simple expert-load collapse. The router remains fairly balanced while the residual stream enters a near rank-1 raw regime.

Boundary:

Token-level routing structure, expert identity persistence, and expert-output geometry may still matter. We have not ruled those out.

Figure examples:

![Mixtral RMSNorm cycle by layer](data/diagnostics/rmsnorm_cycle/mixtral_8x7b/cycle_variance_share_by_layer.png)

![Mixtral block localization](data/diagnostics/rank1_cause/mixtral_8x7b/block_localization_top1_share.png)

## Finding 9: Pythia And GPT-2 Are Necessary Contrasts

Pythia and GPT-2 prevent us from overclaiming universality.

| Model | Mean `D_PR / d` | Mean Feature-Subspace Novelty | Sustained Near Rank-1 Plateau? |
|---|---:|---:|---|
| Pythia-1.4B | 0.012551 | 0.409332 | no |
| GPT-2 medium | 0.007067 | 0.247226 | no |
| Qwen2.5-7B base | 0.005694 | 0.362506 | yes |
| GPT-2 small | 0.005506 | 0.334623 | no |
| Qwen2.5-14B base | 0.002826 | 0.283365 | yes |
| Mixtral-8x7B | 0.001847 | 0.304971 | yes |

Pythia has the highest mean normalized effective dimension and highest mean feature-subspace novelty. It shows some anisotropy, but not the Qwen/Mixtral-style near rank-1 plateau.

Figure examples:

![Pythia block localization](data/diagnostics/rank1_cause/pythia_1_4b/block_localization_top1_share.png)

![Pythia RMSNorm cycle by layer](data/diagnostics/rmsnorm_cycle/pythia_1_4b/cycle_variance_share_by_layer.png)

## Finding 10: The Main Metrics Agree

Across all layers and models, the metrics mostly agree directionally.

| Metric Pair | Correlation |
|---|---:|
| `D_PR / d` vs entropy effective rank norm | 0.967 |
| `D_PR / d` vs top-1 variance share | -0.745 |
| `D_PR / d` vs top-32 variance share | -0.764 |
| entropy effective rank norm vs top-32 variance share | -0.858 |
| top-1 variance share vs top-32 variance share | 0.988 |

This is important because the paper should not depend on one fragile metric. Participation ratio, entropy effective rank, and spectral concentration all tell the same broad story.

Feature-subspace novelty is different. It measures how much the dominant subspace changes between consecutive layers, not how many dimensions are active within a layer.

## 7. The Central Interpretation

The central distinction is:

```text
raw residual geometry != normalized computational geometry
```

The raw residual stream in Qwen2.5 and Mixtral can be dominated by a stable common direction. If we only look at raw covariance, this looks like rank collapse.

But transformer sublayers in these architectures do not simply consume the raw residual stream directly. They consume normalized views. RMSNorm suppresses the dominant raw direction before sublayer computation.

So the best interpretation is:

> The raw pre-normalization residual stream carries a large stable common-mode direction. RMSNorm repeatedly suppresses this direction before computation, preserving a higher-dimensional normalized computational space.

This reframes the result.

Bad headline:

> The model computes in rank 1.

Good headline:

> The raw residual stream can look rank-1, but RMSNorm removes the dominant raw direction before computation.

## 8. What We Are Not Claiming

The following claims are not supported by the current evidence:

- We are not claiming the model computes in a rank-1 space.
- We are not claiming the raw rank collapse is semantic collapse.
- We are not claiming the dominant direction is functionally irrelevant.
- We are not claiming RMSNorm is functionally necessary.
- We are not claiming removing RMSNorm would break the model.
- We are not claiming W_down alone causes the dominant direction.
- We are not claiming instruction tuning generally preserves geometry in all model families.
- We are not claiming MoE routing structure is irrelevant.
- We are not claiming the phenomenon is universal across all transformers.
- We are not claiming robustness across datasets, checkpoints, sequence lengths, or seeds.

These limitations are not just defensive wording. They are scientifically important. The paper is strongest when it is disciplined about them.

## 9. The Biggest Open Question

The current evidence is consistent with two different stories:

### Story A: Inert Common-Mode Bookkeeping

The dominant raw direction could be mostly inert bookkeeping. RMSNorm removes it, and the model's actual computation does not depend on it much.

Prediction:

- Ablating the top raw PC should have small effect on loss/logits.
- Random-direction ablations of similar norm may have similar or larger effect.

### Story B: Load-Bearing Signal Re-Encoded By Normalization

The dominant raw direction could carry real signal, but RMSNorm changes how it is represented before computation.

Prediction:

- Ablating the top raw PC should significantly change loss or logit KL.
- The effect should be larger than random-direction controls.
- The effect may depend on where in the block the ablation is applied.

The current results do not distinguish these stories. This is the most important next experiment.

## 10. Recommended Next Experiments

### 10.1 Top-PC Causal Ablation

Goal:

Determine whether the dominant raw direction is functionally important.

Design:

1. Choose a model and layer, for example Qwen2.5-7B layer 4 or Qwen2.5-14B layer 5.
2. Estimate the raw residual top PC from a held-out calibration batch.
3. During forward pass, project residual activations away from that direction:

```text
h_ablated = h - ((h - mean) @ v) v^T
```

4. Measure:
   - next-token loss change,
   - logit KL divergence,
   - top-token agreement,
   - optionally downstream text effects.
5. Compare against:
   - random direction ablations,
   - removing top 5 PCs,
   - ablating after RMSNorm rather than before RMSNorm.

Interpretation:

| Outcome | Meaning |
|---|---|
| Top-PC ablation has little effect | dominant direction may be inert/common-mode bookkeeping |
| Top-PC ablation has large effect | dominant direction is functionally load-bearing |
| Random directions have similar effect | top PC may not be special functionally |
| Pre-RMSNorm ablation matters but post-RMSNorm ablation does not | raw direction may matter mainly through normalization/radial effects |

### 10.2 Artifact Probe

Goal:

Check whether the dominant direction is mostly a trivial artifact.

Test correlations with:

- token position,
- BOS/EOS behavior,
- whitespace,
- punctuation,
- digit tokens,
- token frequency,
- token norm.

Some projection-correlation diagnostics already exist in `top_pc_projection_correlations.csv`, but this should be made explicit and paper-ready. If the direction is heavily tied to position or token frequency, the interpretation changes.

### 10.3 Clean Mixtral W_down Rerun

Goal:

Repair the Mixtral mechanism gap.

Current state:

- Mixtral RMSNorm compression and stage-variance data exist.
- Mixtral W_down CSV is empty.
- `logs/rmsnorm_mixtral.log` has a successful save followed by CUDA OOM/conversion errors.

Needed:

- rerun W_down alignment with lower memory pressure,
- possibly process fewer layers,
- possibly load expert weights more carefully,
- then compare Mixtral W_down alignment with Qwen and Pythia.

### 10.4 Second-Corpus Sanity Check

Goal:

Make sure the central result is not Wikitext-specific.

This does not need a full robustness sweep. A small second corpus on the most surprising layers is enough:

- Qwen2.5-7B layer 4 or 5,
- Qwen2.5-14B layer 5,
- Mixtral layer 2.

### 10.5 Expert-Conditional Mixtral Geometry

Goal:

Understand whether Mixtral's collapse comes from expert outputs despite balanced router load.

Possible analyses:

- compute residual geometry by most-used expert,
- compute geometry for tokens routed to each expert,
- compare expert-output covariance spectra,
- check whether the common direction is shared across experts.

## 11. File And Artifact Map

### Main Results

| Artifact | Meaning |
|---|---|
| `data/results/*_metrics.csv` | per-layer spectral metrics |
| `data/results/*_novelty.csv` | feature-subspace novelty between consecutive layers |
| `data/results/*_metadata.json` | run metadata per model |
| `data/results/phase1_redundancy_summary.csv` | compact summary of hotspots and averages |
| `data/results/table1_model_metadata.csv` | selected model metadata table |
| `data/results/table2_compute_budget.csv` | actual compute/data budget record |
| `data/results/mixtral_8x7b_router.csv` | Mixtral router entropy/load statistics |

### Rank-Cause Diagnostics

| Artifact | Meaning |
|---|---|
| `data/diagnostics/rank1_cause/<model>/diagnostic_metrics.csv` | raw/normalized/removal spectra for selected captures |
| `data/diagnostics/rank1_cause/<model>/top_pc_alignment.csv` | top-PC cosine similarities across captures |
| `data/diagnostics/rank1_cause/<model>/top_pc_alignment_heatmap.png` | heatmap of top-PC stability |
| `data/diagnostics/rank1_cause/<model>/top_pc_projection_correlations.csv` | correlations with norm, position, token frequency/categories |
| `data/diagnostics/rank1_cause/<model>/block_localization_top1_share.png` | where top-1 variance appears inside block |
| `data/diagnostics/rank1_cause/<model>/normalization_ablation_top1_share.png` | top-1 share under raw/token-normalized/removal variants |
| `data/diagnostics/rank1_cause/<model>/normalization_ablation_d_pr_norm.png` | normalized effective dimension under variants |

### RMSNorm-Cycle Diagnostics

| Artifact | Meaning |
|---|---|
| `data/diagnostics/rmsnorm_cycle/<model>/rmsnorm_directional_compression.csv` | top-PC vs random-direction RMSNorm compression |
| `data/diagnostics/rmsnorm_cycle/<model>/rmsnorm_cycle_stage_variance.csv` | variance share along raw input top PC at each block stage |
| `data/diagnostics/rmsnorm_cycle/<model>/rmsnorm_compression_ratio.png` | plot of compression ratio vs layer |
| `data/diagnostics/rmsnorm_cycle/<model>/cycle_variance_share_by_layer.png` | plot of stage-wise top-PC share across layers |
| `data/diagnostics/rmsnorm_cycle/<model>/Lxx_cycle_variance_share.png` | per-layer cycle plot |
| `data/diagnostics/rmsnorm_cycle/<model>/w_down_alignment.csv` | W_down top output direction alignment |
| `data/diagnostics/rmsnorm_cycle/<model>/w_down_alignment.png` | W_down alignment plot |

### Logs

| Log | Status |
|---|---|
| `logs/rmsnorm_qwen7b_base.log` | saved diagnostics, no error trace |
| `logs/rmsnorm_qwen7b_instruct.log` | saved diagnostics, no error trace |
| `logs/rmsnorm_qwen14b_base.log` | saved diagnostics, no error trace |
| `logs/rmsnorm_qwen14b_instruct.log` | saved diagnostics, no error trace |
| `logs/rmsnorm_pythia.log` | saved diagnostics, no error trace |
| `logs/rmsnorm_mixtral.log` | saved diagnostics, then later CUDA OOM/conversion trace |

## 12. Bottom Line For Team Discussion

The result is coherent and paper-worthy if framed carefully.

What we can say:

> Qwen2.5 and Mixtral develop a stable dominant direction in the raw pre-normalization residual stream. RMSNorm suppresses this direction before sublayer computation, so raw near rank-1 covariance should not be interpreted as collapse of normalized computational geometry.

What makes it strong:

- near rank-1 raw residual regimes are extreme and sustained in Qwen/Mixtral,
- the top direction is stable across layers,
- normalization strongly removes the apparent collapse,
- RMSNorm suppresses the top PC orders of magnitude more than random directions,
- block-stage diagnostics show a repeated raw-dominance/suppression/restoration cycle,
- Qwen base/instruct pairs are nearly identical,
- Mixtral collapse is not explained by simple router imbalance,
- GPT-2 and Pythia provide real contrast models.

What remains open:

- Is the dominant direction functionally important?
- Is it a token/position/frequency artifact?
- What exactly creates or restores it inside MLP/block outputs?
- Why does Mixtral show it despite balanced aggregate routing?
- How robust is it across corpora, checkpoints, and sequence lengths?

The next decisive experiment is top-PC ablation with loss/logit-KL and random-direction controls.
