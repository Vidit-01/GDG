# Results

## 1. Residual Redundancy Is Depth-Localized Rather Than Monotonic

Across all evaluated models, residual-stream effective dimensionality is not uniform across depth. The lowest-dimensional region appears early or in the early-middle part of the network, rather than only at the final layer. This already rules out a simple story in which residual representations gradually collapse as depth increases.

Instead, the typical depth profile has four stages: an initially broader residual state, a sharp early drop in effective dimension, a low-dimensional middle regime, and partial re-expansion near the final layers.

| Model | Minimum Layer | Normalized Depth | Minimum $D_{PR}/d$ | $k_{90}$ at Hotspot | Top-32 Share |
|---|---:|---:|---:|---:|---:|
| Mixtral-8x7B | 2 | 0.065 | 0.000244 | 1 | 0.999916 |
| Qwen2.5-14B base | 5 | 0.106 | 0.000196 | 1 | 0.998848 |
| Qwen2.5-14B Instruct | 5 | 0.106 | 0.000196 | 1 | 0.998846 |
| Qwen2.5-7B base | 5 | 0.185 | 0.000280 | 1 | 0.998037 |
| Qwen2.5-7B Instruct | 5 | 0.185 | 0.000280 | 1 | 0.998267 |
| GPT-2 small | 3 | 0.273 | 0.001721 | 4 | 0.936675 |
| GPT-2 medium | 4 | 0.174 | 0.001493 | 5 | 0.927342 |
| Pythia-1.4B | 5 | 0.217 | 0.000894 | 353 | 0.805600 |

**Table 1.** Minimum normalized participation-ratio effective dimension across models. The most anisotropic regions occur early or in the early-middle layers.

The recovery from the minimum is substantial. For Qwen2.5-14B base, the final normalized effective dimension is 44.75 times larger than the minimum value; for Qwen2.5-14B Instruct, the ratio is 37.78; and for Mixtral-8x7B, it is 37.12. Thus, the observed low-dimensional regime is not an irreversible late-layer collapse. It is a depth-local bottleneck followed by re-expansion.

![Qwen2.5-14B normalized effective dimension ablation](data/diagnostics/rank1_cause/qwen2_5_14b/normalization_ablation_d_pr_norm.png)

![Mixtral normalized effective dimension ablation](data/diagnostics/rank1_cause/mixtral_8x7b/normalization_ablation_d_pr_norm.png)

**Figure 1.** Normalized effective dimension across selected layers and normalization variants. Raw residual geometry can become extremely low-dimensional, while normalized variants recover substantially higher effective dimension.

---

## 2. Qwen2.5 and Mixtral Exhibit Sustained Near Rank-1 Raw Residual Regimes

The depth-local bottleneck is especially extreme in Qwen2.5 and Mixtral. We define a near rank-1 raw residual layer using the criterion

```text
top1_share >= 0.99 and k90 <= 1
```

Under this criterion, Qwen2.5 and Mixtral contain sustained near rank-1 regimes across consecutive layers.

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

**Table 2.** Layers satisfying the near rank-1 criterion in the raw residual stream.

The Qwen2.5-14B models satisfy this criterion across 21 consecutive layers, meaning that one principal direction explains at least 99% of centered residual variance for nearly half the network. This is qualitatively different from ordinary anisotropy. It is also not universal: GPT-2 small and medium have low-dimensional hotspots but no sustained near rank-1 plateau, and Pythia-1.4B has a hotspot with $k_{90}=353$, not $k_{90}=1$.

![Qwen2.5-14B top-1 share ablation](data/diagnostics/rank1_cause/qwen2_5_14b/normalization_ablation_top1_share.png)

![Pythia top-1 share ablation](data/diagnostics/rank1_cause/pythia_1_4b/normalization_ablation_top1_share.png)

**Figure 2.** Top-1 variance share under raw and normalized variants. Qwen2.5 enters an extreme raw top-1 regime, while Pythia does not show the same sustained near rank-1 structure.

---

## 3. The Dominant Direction Is Stable Across Layers

The near rank-1 plateau could reflect independent low-rank directions appearing separately at each layer. That would make the result weaker, because each layer would simply have its own local anisotropy. Instead, top-principal-component alignment shows that the dominant direction is highly stable across depth.

For Qwen2.5-14B base and instruct, the cosine similarity between raw top principal components across sampled collapsed and middle layers is approximately 0.999 or higher for many non-adjacent pairs. Qwen2.5-7B shows the same pattern from layers 4, 5, 10, 16, and 20. Mixtral shows near-perfect alignment from layers 2 through 20 in the sampled diagnostics.

| Model | Representative Stable Region | Alignment Pattern |
|---|---|---|
| Qwen2.5-14B base | L05, L10, L20, L30, L40 | mostly 0.999+ |
| Qwen2.5-14B Instruct | L05, L10, L20, L30, L40 | mostly 0.999+ |
| Qwen2.5-7B base | L04, L05, L10, L16, L20 | mostly 0.997+ to 0.999+ |
| Mixtral-8x7B | L02, L03, L04, L05, L10, L20 | mostly 0.999+ |

**Table 3.** Representative top-PC alignment patterns across sampled layers.

This stability is what turns the result from a local spectral anomaly into a coherent geometric phenomenon. The middle layers are not merely low-dimensional; they carry a persistent common-mode direction through the raw residual stream.

![Qwen2.5-14B top-PC alignment heatmap](data/diagnostics/rank1_cause/qwen2_5_14b/top_pc_alignment_heatmap.png)

![Mixtral top-PC alignment heatmap](data/diagnostics/rank1_cause/mixtral_8x7b/top_pc_alignment_heatmap.png)

**Figure 3.** Pairwise cosine similarity between raw residual top principal components. The dominant direction remains highly aligned across non-adjacent layers in Qwen2.5 and Mixtral.

---

## 4. Normalization Removes the Apparent Collapse

The key interpretive result is that raw near rank-1 covariance is not equivalent to computational rank collapse. When token-wise L2 normalization, token-wise RMS normalization, or RMSNorm-normalized sublayer inputs are examined, the apparent collapse largely disappears.

This means that the raw residual stream can contain a very large common-mode direction while the normalized representation consumed by attention and MLP sublayers remains much higher-dimensional. The correct distinction is therefore:

```text
raw residual geometry != normalized computational geometry
```

The strongest quantitative evidence comes from RMSNorm directional compression. For a raw input activation $h$ and its raw top principal component $v$, we compute

```text
raw_var_v = Var(h @ v)
norm_var_v = Var(RMSNorm(h) @ v)
compression_v = norm_var_v / raw_var_v
```

We then compare this compression against compression along random directions.

| Model | Layer | Top-PC Compression | Random-Direction Mean Compression | Specificity vs Random |
|---|---:|---:|---:|---:|
| Qwen2.5-14B base | 5 | 1.77e-07 | 3.18e-02 | 5.55e-06 |
| Qwen2.5-14B Instruct | 5 | 1.76e-07 | 3.17e-02 | 5.54e-06 |
| Qwen2.5-7B base | 4 | 5.00e-07 | 2.71e-01 | 1.85e-06 |
| Qwen2.5-7B Instruct | 4 | 4.66e-07 | 2.94e-01 | 1.58e-06 |
| Mixtral-8x7B | 2 | 6.82e-06 | 4.78 | 1.43e-06 |

**Table 4.** RMSNorm compression of the raw top-PC direction compared with random directions.

The dominant direction is suppressed orders of magnitude more strongly than typical random directions. Thus RMSNorm is not acting only as a uniform rescaling operation. In these layers, it selectively removes the dominant raw direction before sublayer computation.

![Qwen2.5-14B RMSNorm compression](data/diagnostics/rmsnorm_cycle/qwen2_5_14b/rmsnorm_compression_ratio.png)

![Qwen2.5-7B RMSNorm compression](data/diagnostics/rmsnorm_cycle/qwen2_5_7b/rmsnorm_compression_ratio.png)

![Mixtral RMSNorm compression](data/diagnostics/rmsnorm_cycle/mixtral_8x7b/rmsnorm_compression_ratio.png)

**Figure 4.** RMSNorm compression of the raw top-PC direction versus random directions. The top-PC direction is suppressed far more strongly than random controls.

---

## 5. RMSNorm Participates in a Repeated Geometric Correction Cycle

Stage-wise diagnostics show that the raw dominant direction is repeatedly suppressed and restored across transformer blocks. The observed cycle is:

```text
raw residual dominance
  -> RMSNorm suppression
  -> attention does not primarily inject the spike
  -> MLP/block output restores raw dominance
  -> next layer starts from dominant raw residual again
```

The table below reports the variance share along the raw input top-PC direction at different block stages.

| Model | Layer | Raw Input Share | RMSNorm Input Share | Attention Output Share | MLP Output Share | Block Output Share |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-14B base | 5 | 0.9967 | 0.000114 | 0.001614 | 0.8083 | 0.9960 |
| Qwen2.5-14B base | 10 | 0.9917 | 0.000147 | 0.007436 | 0.0187 | 0.9897 |
| Qwen2.5-7B base | 4 | 0.9947 | 0.000052 | 0.02004 | 0.8987 | 0.9923 |
| Qwen2.5-7B base | 10 | 0.9884 | 0.000167 | 0.04322 | 0.0393 | 0.9876 |
| Mixtral-8x7B | 2 | 0.9997 | 0.000076 | 0.1440 | 0.0632 | 0.9993 |
| Mixtral-8x7B | 10 | 0.9813 | 0.000438 | 0.0684 | 0.0975 | 0.9755 |

**Table 5.** Variance share along the raw-input top principal component across block stages.

In collapsed raw inputs, the top-PC direction explains nearly all variance. After RMSNorm, the same direction explains almost none of the normalized variance. Attention outputs generally do not recreate the spike. By the block output, however, the raw dominant direction has returned. This repeated suppression-and-restoration pattern is the main reason to interpret RMSNorm as a geometric corrective in these models.

![Qwen2.5-14B layer 5 RMSNorm cycle](data/diagnostics/rmsnorm_cycle/qwen2_5_14b/L05_cycle_variance_share.png)

![Qwen2.5-7B layer 4 RMSNorm cycle](data/diagnostics/rmsnorm_cycle/qwen2_5_7b/L04_cycle_variance_share.png)

![Mixtral layer 2 RMSNorm cycle](data/diagnostics/rmsnorm_cycle/mixtral_8x7b/L02_cycle_variance_share.png)

**Figure 5.** Stage-wise variance share along the raw-input dominant direction. RMSNorm suppresses the direction, while MLP/block outputs restore it in the raw residual stream.

---

## 6. Onset Is Associated With MLP/Block Outputs, But the Cause Remains Open

To localize where the raw dominant direction first appears, we examined block-internal activations around the onset of collapse in Qwen2.5. Attention outputs and RMSNorm-normalized inputs remain comparatively high-dimensional, while MLP outputs and block outputs become near rank-1.

For Qwen2.5-14B base:

| Capture | $D_{PR}/d$ | Top-1 Share | $k_{90}$ |
|---|---:|---:|---:|
| L04 attention output | 0.02554 | 0.0434 | 499 |
| L04 input norm | 0.01511 | 0.0604 | 412 |
| L04 MLP output | 0.000195 | 0.9997 | 1 |
| L04 block output | 0.000196 | 0.9983 | 1 |
| L05 input | 0.000196 | 0.9983 | 1 |

For Qwen2.5-7B base:

| Capture | $D_{PR}/d$ | Top-1 Share | $k_{90}$ |
|---|---:|---:|---:|
| L03 attention output | 0.03806 | 0.0386 | 439 |
| L03 input norm | 0.02811 | 0.0533 | 426 |
| L03 MLP output | 0.000280 | 0.9991 | 1 |
| L03 block output | 0.000281 | 0.9971 | 1 |
| L04 input | 0.000281 | 0.9971 | 1 |

**Table 6.** Block-localization diagnostics around the onset of raw residual collapse.

This supports the localization claim that the raw dominant direction appears at MLP/block outputs rather than attention outputs or normalized sublayer inputs. However, this is not a complete causal explanation. Weight-space diagnostics involving $W_{down}$ are mixed: Qwen2.5-7B shows high alignment after onset, Qwen2.5-14B shows weak alignment at onset and moderate alignment later, and Pythia shows high alignment without developing a Qwen-like plateau. Therefore, the safe conclusion is that MLP/block outputs are associated with the onset and restoration of the raw dominant direction, while the exact mechanism remains unresolved.

![Qwen2.5-14B block localization](data/diagnostics/rank1_cause/qwen2_5_14b/block_localization_top1_share.png)

![Qwen2.5-7B block localization](data/diagnostics/rank1_cause/qwen2_5_7b/block_localization_top1_share.png)

**Figure 6.** Block-localization diagnostics. The near rank-1 direction appears in MLP/block outputs rather than normalized inputs or attention outputs.

---

## 7. Scope: The Phenomenon Is Not Universal Across All Transformers

GPT-2 and Pythia provide necessary contrast cases. They show that the result is not simply a generic property of all transformer residual streams.

| Model | Mean $D_{PR}/d$ | Mean Feature-Subspace Novelty | Sustained Near Rank-1 Plateau? |
|---|---:|---:|---|
| Pythia-1.4B | 0.012551 | 0.409332 | no |
| GPT-2 medium | 0.007067 | 0.247226 | no |
| Qwen2.5-7B base | 0.005694 | 0.362506 | yes |
| GPT-2 small | 0.005506 | 0.334623 | no |
| Qwen2.5-14B base | 0.002826 | 0.283365 | yes |
| Mixtral-8x7B | 0.001847 | 0.304971 | yes |

**Table 7.** Contrast between models with and without sustained near rank-1 raw residual regimes.

GPT-2 small and medium have low-dimensional hotspots but do not form sustained near rank-1 plateaus. Pythia-1.4B has the highest mean normalized effective dimension and the highest mean feature-subspace novelty among the evaluated models, and its hotspot remains qualitatively different from Qwen2.5 and Mixtral. These contrasts support a scoped claim: the phenomenon appears in the modern RMSNorm-based architectures measured here, but should not be described as universal across transformers.

![Pythia block localization](data/diagnostics/rank1_cause/pythia_1_4b/block_localization_top1_share.png)

![Pythia RMSNorm cycle by layer](data/diagnostics/rmsnorm_cycle/pythia_1_4b/cycle_variance_share_by_layer.png)

**Figure 7.** Pythia diagnostics. Pythia shows anisotropy but not the sustained Qwen/Mixtral-style near rank-1 raw residual plateau.

---

## 8. Instruction Tuning Preserves the Measured Qwen2.5 Geometry

The Qwen2.5 base and instruction-tuned pairs are nearly identical under this measurement protocol. This suggests that the measured middle-layer raw residual geometry is not created by instruction tuning, but is largely inherited from the base model.

| Pair | Mean Absolute $D_{PR}/d$ Difference | Mean Relative Difference | Maximum Absolute Difference | Shared Hotspot |
|---|---:|---:|---:|---|
| Qwen2.5-7B base vs instruct | 9.92e-05 | -1.62% | 0.00179 at final layer | layer 5 |
| Qwen2.5-14B base vs instruct | 4.65e-05 | -0.80% | 0.00137 at final layer | layer 5 |

**Table 8.** Base/instruct comparison for Qwen2.5 models.

This is a null result, but an important one. It closes the obvious question of whether instruction tuning creates the raw residual common-mode direction. Within Qwen2.5, Wikitext-103 validation, and the present measurement protocol, instruction tuning appears to preserve rather than generate the geometry.

![Qwen2.5-14B Instruct alignment](data/diagnostics/rank1_cause/qwen2_5_14b_instruct/top_pc_alignment_heatmap.png)

![Qwen2.5-14B Instruct RMSNorm compression](data/diagnostics/rmsnorm_cycle/qwen2_5_14b_instruct/rmsnorm_compression_ratio.png)

**Figure 8.** Qwen2.5-14B Instruct diagnostics. The instruction-tuned model preserves the same dominant-direction structure and RMSNorm compression pattern.

---

## 9. Mixtral's Collapse Is Not Explained by Simple Router Imbalance

Mixtral is included as a sparse MoE architecture contrast. It exhibits a strong raw residual collapse, with mean $D_{PR}/d = 0.001847$, minimum $D_{PR}/d = 0.000244$, hotspot layer 2, and extreme near rank-1 layers from 2 to 10. However, its router does not collapse in the simple aggregate sense.

The mean normalized router entropy is 0.995, the minimum normalized router entropy is 0.975, the mean load imbalance is 1.191, and the maximum load imbalance is 1.418. Correlations between residual geometry and router statistics are also insufficient to explain the phenomenon.

| Pair | Correlation |
|---|---:|
| $D_{PR}/d$ vs router entropy norm | -0.261 |
| $D_{PR}/d$ vs load imbalance | 0.580 |
| Top-32 variance share vs load imbalance | -0.325 |
| Top-32 variance share vs router entropy norm | -0.037 |

**Table 9.** Mixtral router statistics do not support a simple expert-load-collapse explanation.

Thus, Mixtral's near rank-1 raw residual regime is not explained by aggregate router imbalance. Token-level routing structure, expert identity persistence, and expert-output geometry may still matter, but simple router entropy and load imbalance do not account for the collapse.

![Mixtral RMSNorm cycle by layer](data/diagnostics/rmsnorm_cycle/mixtral_8x7b/cycle_variance_share_by_layer.png)

![Mixtral block localization](data/diagnostics/rank1_cause/mixtral_8x7b/block_localization_top1_share.png)

**Figure 9.** Mixtral diagnostics. Mixtral exhibits the raw dominance/RMSNorm suppression cycle despite relatively balanced aggregate routing.

---

## 10. Metric Agreement

The main spectral metrics agree directionally across layers and models. This reduces the risk that the result is an artifact of a single dimensionality measure.

| Metric Pair | Correlation |
|---|---:|
| $D_{PR}/d$ vs entropy effective rank norm | 0.967 |
| $D_{PR}/d$ vs top-1 variance share | -0.745 |
| $D_{PR}/d$ vs top-32 variance share | -0.764 |
| Entropy effective rank norm vs top-32 variance share | -0.858 |
| Top-1 variance share vs top-32 variance share | 0.988 |

**Table 10.** Correlations among residual-geometry metrics.

Participation-ratio effective dimension, entropy effective rank, and top-k variance concentration all support the same broad story. Feature-subspace novelty is different: it measures how much the dominant subspace changes across adjacent layers, not how many dimensions are active within a layer.

---

## 11. Summary of the Results

The results support a precise distinction between raw residual geometry and normalized computational geometry. Qwen2.5 and Mixtral develop sustained near rank-1 raw residual regimes, and the dominant direction is stable across many layers. However, RMSNorm sharply suppresses this direction before sublayer computation, so the model should not be described as computing in a rank-1 space.

The strongest interpretation is that some modern RMSNorm-based transformers carry a large, stable common-mode direction in the raw residual stream. RMSNorm repeatedly removes or suppresses this direction before computation, while MLP/block outputs restore it in the raw residual pathway. This creates a repeated geometric correction cycle:

```text
raw common-mode dominance
  -> RMSNorm suppression
  -> higher-dimensional normalized computation
  -> MLP/block restoration in raw residual space
  -> repeated suppression at the next block
```

This interpretation is strengthened by contrast models and controls. GPT-2 and Pythia do not show the same sustained near rank-1 plateau; Qwen2.5 base and instruct models are nearly identical; Mixtral's behavior is not explained by simple router imbalance; and multiple spectral metrics agree directionally.

The central unresolved question is whether the raw dominant direction is functionally load-bearing or mostly inert common-mode bookkeeping. The most direct next experiment is a top-PC causal ablation: project away the dominant direction at selected layers and measure next-token loss, logit KL divergence, and top-token agreement against random-direction controls. That experiment would determine whether RMSNorm is discarding an inert raw component or transforming a load-bearing signal into a normalized computational representation.
