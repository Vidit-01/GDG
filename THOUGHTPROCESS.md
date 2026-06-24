# Analysis Thought Process and Audit Trail

## Goal

The task was to inspect `data/`, find patterns in the Phase 1 results, and write down all findings, including findings that contradict the initial hypothesis.

I treated the analysis as a results audit:

1. Inventory the data artifacts.
2. Load metric, novelty, router, metadata, and summary files.
3. Recompute aggregate comparisons from the raw CSVs.
4. Compare the observed results against the original hypotheses.
5. Separate supported claims, contradicted claims, and caveats.

This file is a transparent analysis summary, not a hidden chain-of-thought dump.

---

## Data Inventory

The result directory contains:

- per-model metric CSVs,
- per-model novelty CSVs,
- per-model eigenvalue `.npz` files,
- per-model metadata JSON files,
- Mixtral router statistics,
- generated figures,
- summary tables.

Analyzed result files:

```text
data/results/gpt2_small_metrics.csv
data/results/gpt2_medium_metrics.csv
data/results/pythia_1_4b_metrics.csv
data/results/qwen2_5_7b_metrics.csv
data/results/qwen2_5_7b_instruct_metrics.csv
data/results/qwen2_5_14b_metrics.csv
data/results/qwen2_5_14b_instruct_metrics.csv
data/results/mixtral_8x7b_metrics.csv
data/results/*_novelty.csv
data/results/mixtral_8x7b_router.csv
data/results/table2_compute_budget.csv
data/results/phase1_redundancy_summary.csv
```

Generated figures already present:

```text
data/figures/fig2_effective_dimension_depth.png
data/figures/fig3_effective_dimension_heatmap.png
data/figures/fig4_top32_spectral_concentration.png
data/figures/fig5_feature_subspace_novelty.png
data/figures/fig7_moe_router_summary.png
```

---

## Metrics Used

The main per-layer metrics were:

- `d_pr_norm`: participation-ratio effective dimension divided by hidden dimension,
- `d_entropy_norm`: entropy effective rank divided by hidden dimension,
- `top1_share`: variance share explained by the first principal component,
- `top32_share`: variance share explained by the top 32 principal components,
- `k90`: number of components needed to explain 90% of variance,
- `k95`: number of components needed to explain 95% of variance,
- `feature_subspace_novelty`: novelty between consecutive layers' top feature-space eigenspaces,
- `linear_cka`: CKA between bounded activation samples from consecutive layers,
- `layer_cosine_sim`: token-wise cosine similarity between consecutive layers,
- `router_entropy_norm`: normalized Mixtral router entropy,
- `load_imbalance`: Mixtral expert-load imbalance.

The most important metric is `d_pr_norm`, but I checked whether it agreed with entropy effective rank and spectral concentration.

---

## Recomputed Aggregates

I recomputed:

1. Mean and minimum `d_pr_norm` per model.
2. Raw participation-ratio dimension: `d_pr_norm * hidden_dim`.
3. Early/middle/late depth-region means.
4. First-layer, minimum-layer, maximum-layer, and final-layer values.
5. Base-vs-instruct differences for Qwen 7B and 14B.
6. Extreme near rank-1 layer ranges.
7. Metric correlations across all layers.
8. Mean/min/max feature-subspace novelty by model.
9. Mixtral router summary statistics and correlations with geometry.

---

## Key Computation Definitions

### Early/Middle/Late Regions

Each model's depth was normalized:

```text
normalized_depth = layer / (num_layers - 1)
```

Regions:

```text
early:  [0, 1/3]
middle: (1/3, 2/3]
late:   (2/3, 1]
```

### Extreme Near Rank-1 Criterion

I defined an "extreme near rank-1" layer as:

```text
top1_share >= 0.99 and k90 <= 1
```

This is stricter than just low effective dimension. It means the first principal component alone explains at least 90% of the variance and at least 99% by direct top-1 share.

---

## Hypothesis Check

### Hypothesis 1: Redundancy is non-uniform across depth

Result: supported.

Every model has a distinct low-effective-dimension hotspot. The profile is not flat in any model.

The hotspot layers:

```text
Mixtral-8x7B: layer 2
GPT-2 small: layer 3
GPT-2 medium: layer 4
Pythia-1.4B: layer 5
Qwen2.5-7B base: layer 5
Qwen2.5-7B Instruct: layer 5
Qwen2.5-14B base: layer 5
Qwen2.5-14B Instruct: layer 5
```

### Hypothesis 2: Redundancy is architecture/family dependent

Result: supported.

The profiles differ substantially across model families.

Examples:

- Pythia has the highest mean normalized effective dimension.
- Qwen and Mixtral show long near rank-1 plateaus.
- GPT-2 models show a collapse, but less extreme than Qwen/Mixtral.
- Mixtral has a sharp early collapse and late recovery despite balanced routing.

### Hypothesis 3: Instruction tuning changes geometry

Result: not supported by the Qwen runs.

Qwen2.5 base and instruct are almost identical at both 7B and 14B.

The observed differences are mostly late-layer and small:

```text
Qwen2.5-7B mean relative difference: -1.62%
Qwen2.5-14B mean relative difference: -0.80%
```

Both pairs share the same hotspot layer.

### Hypothesis 4: MoE should be flatter or more diverse

Result: not supported as stated.

Mixtral is different, but not flatter by effective dimension. It has one of the most extreme early collapses:

```text
Mixtral extreme near rank-1 layers: 2-10
Mixtral minimum D_PR / d: 0.000244
Mixtral hotspot top32 share: 0.999916
```

The router is also highly balanced, so the collapse is not explained by simple expert-load imbalance.

---

## Important Patterns Found

### Pattern 1: Early collapse is universal in these runs

All models have their redundancy minimum in the first quarter-ish of depth.

This is a stronger and cleaner pattern than the original "early-to-mid" hypothesis.

### Pattern 2: Qwen has a long near rank-1 plateau

The Qwen models enter a highly concentrated region after a few layers.

Extreme near rank-1 layers:

```text
Qwen2.5-7B base: layers 4-17
Qwen2.5-7B Instruct: layers 4-18
Qwen2.5-14B base: layers 5-25
Qwen2.5-14B Instruct: layers 5-25
```

The 14B plateau is longer than the 7B plateau.

### Pattern 3: Qwen base and instruct are nearly identical

This was the main contradiction to the original expectation.

The curves are so similar that instruction tuning should not be presented as a major geometry-changing factor for this dataset/protocol.

A better interpretation is:

> Qwen's measured redundancy profile appears largely preserved through instruction tuning.

### Pattern 4: Pythia is the most distributed by these metrics

Pythia has:

- the highest mean `D_PR / d`,
- the highest mean feature-subspace novelty,
- no extreme near rank-1 layers under the strict criterion.

This suggests architecture/training recipe matters more than raw parameter count.

### Pattern 5: Mixtral's router is balanced, but its residual stream is still highly concentrated

Mixtral router entropy is near maximum:

```text
mean router_entropy_norm: 0.995
minimum router_entropy_norm: 0.975
mean load_imbalance: 1.191
```

Yet Mixtral layers 2-10 are near rank-1 by the strict criterion.

This means simple expert-load balance does not explain the residual geometry.

### Pattern 6: Metrics agree directionally

The main metric correlations are sensible:

```text
D_PR / d vs entropy effective rank norm: 0.967
D_PR / d vs top1 variance share: -0.745
D_PR / d vs top32 variance share: -0.764
entropy effective rank norm vs top32 variance share: -0.858
top1 variance share vs top32 variance share: 0.988
```

This supports the reliability of the observed geometry pattern within this run.

---

## Surprises

### Surprise 1: Modern large models are not more dimensionally distributed

The Qwen and Mixtral models are more spectrally concentrated than GPT-2/Pythia for large portions of depth.

This argues against a simple "larger model uses more directions" story.

### Surprise 2: The Qwen 14B models are more concentrated than Qwen 7B

Both normalized and raw effective dimension are lower for Qwen2.5-14B than Qwen2.5-7B on average.

Raw mean participation-ratio dimension:

```text
Qwen2.5-7B base: 20.41
Qwen2.5-14B base: 14.47
```

### Surprise 3: Mixtral is not obviously more diverse despite MoE routing

The MoE model has balanced routing but still shows a highly concentrated residual stream. MoE routing diversity and residual-stream variance diversity are not the same thing.

---

## Caveats and Validity Boundaries

### No robustness sweeps

There is one fixed data sample and one checkpoint per model. The analysis should not claim statistical robustness.

### Tokenizers differ

Each model uses its native tokenizer. Cross-family comparisons are therefore not token-identical.

### Activations are residual-stream inputs

The measurement captures hidden states entering each block. It does not include final post-block residual states unless separately added.

### Effective dimension is not semantic dimension

Low effective dimension means variance concentration, not necessarily loss of information or capability.

### First-principal-component dominance needs follow-up

The Qwen/Mixtral near rank-1 plateaus are striking. Before making a strong mechanistic claim, it would be useful to check:

- position dependence,
- BOS/EOS/token-frequency effects,
- norm effects,
- pre-norm vs post-norm behavior,
- projection onto the top principal component across tokens.

### MoE routing analysis is aggregate

The current Mixtral analysis uses expert-load and entropy summaries. It does not inspect expert-specific hidden-state geometry or token-level routing persistence.

---

## Recommended Paper Framing

The strongest honest framing is:

> We present a fixed-protocol empirical atlas of residual-stream geometry across pretrained dense and MoE language models. We observe early depth-wise bottlenecks and architecture-specific redundancy profiles. Qwen2.5 and Mixtral show long near rank-1 regimes, while GPT-2 and Pythia are less extreme. Matched Qwen base/instruct pairs are surprisingly similar, suggesting the measured geometry is largely preserved through instruction tuning.

This framing is faithful to the data and does not overclaim.

---

## Recommended Next Analysis Before Writing Final Paper

These are not required to interpret the current data, but they would strengthen the story:

1. Add a top-PC projection plot for Qwen layer 5 and Mixtral layer 2.
2. Check whether the top PC correlates with token position.
3. Compare pre-norm and post-norm at the collapse layer.
4. Measure final post-block residual state.
5. For Mixtral, split activations by selected expert and recompute effective dimension within expert groups.
6. Run a small second-corpus sanity check only for the surprising Qwen/Mixtral layers.

