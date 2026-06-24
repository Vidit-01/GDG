# Results

## 1. Residual Redundancy Is Strongly Non-Uniform Across Depth

Every model exhibits a depth-local redundancy hotspot. The lowest effective dimension occurs in early or early-middle layers, not at the final layer. The resulting profile is therefore not a monotonic collapse with depth. Instead, the typical pattern is: high effective dimension at the first residual state, rapid collapse in the first few layers, a low-dimensional middle regime, and partial recovery near the final layers.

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

**Table 1.** Lowest-dimensional residual-stream layer for each model.

The recovery after the hotspot is substantial. In Qwen2.5-14B base, the final normalized participation ratio is $44.75\times$ larger than the minimum value. Qwen2.5-14B Instruct and Mixtral also recover by more than $37\times$. This recovery rules out a simple story in which residual representations progressively collapse toward the output. The better interpretation is that the residual stream passes through a depth-dependent bottleneck before re-expanding in later layers.

| Model | Final $D_{PR}/d$ divided by minimum $D_{PR}/d$ |
|---|---:|
| Qwen2.5-14B base | 44.75x |
| Qwen2.5-14B Instruct | 37.78x |
| Mixtral-8x7B | 37.12x |
| Qwen2.5-7B base | 17.63x |
| GPT-2 medium | 15.60x |
| Qwen2.5-7B Instruct | 11.24x |
| Pythia-1.4B | 9.91x |
| GPT-2 small | 2.98x |

**Figure 1. Normalization ablation for normalized participation-ratio effective dimension.** Raw Qwen and Mixtral activations show an extreme low-dimensional regime, while token-normalized and top-PC-removed variants recover substantially higher effective dimension.


![Mixtral normalized effective dimension ablation](data/diagnostics/rank1_cause/mixtral_8x7b/normalization_ablation_d_pr_norm.png)

---

## 2. Qwen2.5 and Mixtral Exhibit Sustained Near Rank-1 Raw Residual Regimes

We define an extreme near rank-1 raw residual layer using the criterion

```text
top1_share >= 0.99 and k90 <= 1
```

Under this definition, Qwen2.5 and Mixtral contain sustained near rank-1 plateaus, while GPT-2 and Pythia do not.

| Model                | Extreme Layers | Count |
| -------------------- | -------------- | ----: |
| Qwen2.5-14B base     | 5-25           |    21 |
| Qwen2.5-14B Instruct | 5-25           |    21 |
| Qwen2.5-7B Instruct  | 4-18           |    15 |
| Qwen2.5-7B base      | 4-17           |    14 |
| Mixtral-8x7B         | 2-10           |     9 |
| GPT-2 small          | none           |     0 |
| GPT-2 medium         | none           |     0 |
| Pythia-1.4B          | none           |     0 |

**Table 2.** Sustained near rank-1 raw residual regimes by model.

This distinction is important. GPT-2 small and medium have low-dimensional hotspots, but they do not form a sustained near rank-1 plateau. Pythia-1.4B has raw anisotropy, but its hotspot requires $k_{90}=353$ components to explain 90% of variance, which is qualitatively different from the Qwen/Mixtral case where $k_{90}=1$. Thus, the phenomenon is not a generic property of all Transformer residual streams.

**Figure 2. Top-1 variance share under normalization ablations.** In Qwen2.5-14B, the raw top-1 share reaches almost one across the collapsed region, while normalized and top-PC-removed variants remain much less concentrated. Pythia provides a contrast case without the same sustained raw rank-1 plateau.

![Qwen2.5-14B top-1 share ablation](data/diagnostics/rank1_cause/qwen2_5_14b/normalization_ablation_top1_share.png)

![Pythia top-1 share ablation](data/diagnostics/rank1_cause/pythia_1_4b/normalization_ablation_top1_share.png)

---

## 3. The Dominant Raw Direction Is Stable Across Layers

A near rank-1 plateau could arise in two different ways. Each layer might independently collapse onto a different direction, or the same direction might persist across depth. Top-principal-component alignment supports the second interpretation.

For Qwen2.5-14B base and instruct, top-PC cosine similarity among sampled collapsed and middle-layer inputs is approximately $0.999+$ for many non-adjacent pairs. Qwen2.5-7B shows the same pattern across layers 4, 5, 10, 16, and 20. Mixtral shows near-perfect alignment from layers 2 through 20 in the sampled diagnostics.

| Model | Representative Stable Region | Alignment Pattern |
|---|---|---|
| Qwen2.5-14B base | L05, L10, L20, L30, L40 | mostly 0.999+ |
| Qwen2.5-14B Instruct | L05, L10, L20, L30, L40 | mostly 0.999+ |
| Qwen2.5-7B base | L04, L05, L10, L16, L20 | mostly 0.997+ to 0.999+ |
| Mixtral-8x7B | L02, L03, L04, L05, L10, L20 | mostly 0.999+ |

**Table 3.** Cross-layer stability of the raw residual top principal component.

The stability of the top PC makes the result mechanistically more coherent. The near rank-1 regime is not merely a sequence of unrelated local degeneracies. It is better described as a persistent common-mode direction carried through the raw residual stream.

**Figure 3. Top-PC alignment heatmaps.** The bright blocks indicate high cosine similarity between raw residual top PCs across non-adjacent layers, consistent with a stable dominant direction.

![Qwen2.5-14B top-PC alignment heatmap](data/diagnostics/rank1_cause/qwen2_5_14b/top_pc_alignment_heatmap.png)

![Mixtral top-PC alignment heatmap](data/diagnostics/rank1_cause/mixtral_8x7b/top_pc_alignment_heatmap.png)

---

## 4. Normalization Removes the Apparent Collapse

The key interpretive turn is that raw residual collapse does not imply computational collapse. The raw residual stream in Qwen2.5 and Mixtral can look nearly rank-1, but token-wise L2 normalization, token-wise RMS normalization, and RMSNorm-normalized sublayer inputs largely remove the apparent collapse.

This means the model is not simply computing in a one-dimensional representation. Instead, the raw residual stream contains a large common direction, while the normalized computational view remains substantially higher-dimensional.

The strongest evidence comes from RMSNorm directional compression. For a raw activation $h$ and raw-input top principal component $v$, we compute

$$
\text{compression}(v)=
\frac{\mathrm{Var}(\mathrm{RMSNorm}(h)\cdot v)}
{\mathrm{Var}(h\cdot v)}.
$$

We then compare this value to the same ratio along random directions.

| Model | Layer | Top-PC Compression | Random-Direction Mean Compression | Specificity vs Random |
|---|---:|---:|---:|---:|
| Qwen2.5-14B base | 5 | 1.77e-07 | 3.18e-02 | 5.55e-06 |
| Qwen2.5-14B Instruct | 5 | 1.76e-07 | 3.17e-02 | 5.54e-06 |
| Qwen2.5-7B base | 4 | 5.00e-07 | 2.71e-01 | 1.85e-06 |
| Qwen2.5-7B Instruct | 4 | 4.66e-07 | 2.94e-01 | 1.58e-06 |
| Mixtral-8x7B | 2 | 6.82e-06 | 4.78 | 1.43e-06 |

**Table 4.** RMSNorm directional compression of the raw dominant direction.

The dominant direction is suppressed several orders of magnitude more strongly than typical random directions. RMSNorm is therefore not merely scaling all directions uniformly. It acts as a selective geometric filter that suppresses the common-mode direction before sublayer computation.

**Figure 4. RMSNorm compression ratio.** The raw top-PC compression curve lies far below the random-direction band, showing that RMSNorm specifically suppresses the dominant raw direction.

![Qwen2.5-14B RMSNorm compression](data/diagnostics/rmsnorm_cycle/qwen2_5_14b/rmsnorm_compression_ratio.png)

![Qwen2.5-7B RMSNorm compression](data/diagnostics/rmsnorm_cycle/qwen2_5_7b/rmsnorm_compression_ratio.png)

![Mixtral RMSNorm compression](data/diagnostics/rmsnorm_cycle/mixtral_8x7b/rmsnorm_compression_ratio.png)

---

## 5. RMSNorm Fits a Repeated Corrective Cycle

Stage-wise diagnostics show that the dominant raw direction is repeatedly suppressed and restored across Transformer blocks. The observed cycle is:

```text
raw residual dominance
  -> RMSNorm suppression
  -> attention does not primarily inject the spike
  -> MLP/block output restores raw dominance
  -> next layer starts from dominant raw residual again
```

To quantify this cycle, we measure the variance share along the raw-input top-PC direction at multiple stages inside the block.

| Model | Layer | Raw Input Share | RMSNorm Input Share | Attention Output Share | MLP Output Share | Block Output Share |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-14B base | 5 | 0.9967 | 0.000114 | 0.001614 | 0.8083 | 0.9960 |
| Qwen2.5-14B base | 10 | 0.9917 | 0.000147 | 0.007436 | 0.0187 | 0.9897 |
| Qwen2.5-7B base | 4 | 0.9947 | 0.000052 | 0.02004 | 0.8987 | 0.9923 |
| Qwen2.5-7B base | 10 | 0.9884 | 0.000167 | 0.04322 | 0.0393 | 0.9876 |
| Mixtral-8x7B | 2 | 0.9997 | 0.000076 | 0.1440 | 0.0632 | 0.9993 |
| Mixtral-8x7B | 10 | 0.9813 | 0.000438 | 0.0684 | 0.0975 | 0.9755 |

**Table 5.** Variance share along the raw-input dominant direction through block stages.

In collapsed raw inputs, the raw top-PC direction explains nearly all centered variance. After RMSNorm, the same direction explains almost none of the normalized variance. Attention outputs are usually not the main source of the spike. The dominant direction often reappears at the MLP and block-output stages, causing the next layer to again begin from a raw residual state dominated by the same direction.

**Figure 5. Stage-wise variance share along the raw-input top PC.** These plots show the repeated drop after RMSNorm and reappearance by block output.

![Qwen2.5-14B layer 5 RMSNorm cycle](data/diagnostics/rmsnorm_cycle/qwen2_5_14b/L05_cycle_variance_share.png)

![Qwen2.5-7B layer 4 RMSNorm cycle](data/diagnostics/rmsnorm_cycle/qwen2_5_7b/L04_cycle_variance_share.png)

![Mixtral layer 2 RMSNorm cycle](data/diagnostics/rmsnorm_cycle/mixtral_8x7b/L02_cycle_variance_share.png)

---

## 6. Collapse Onset Is MLP/Block-Associated, but $W_{down}$ Is Not a Complete Explanation

Block-localization diagnostics show that collapse onset in Qwen is associated with MLP and block outputs rather than attention outputs or normalized inputs.

For Qwen2.5-14B base, the layer-4 attention output and input-normalized view remain relatively high-dimensional. The layer-4 MLP output and block output, however, become near rank-1, and the layer-5 input inherits that collapsed raw geometry.

| Capture | $D_{PR}/d$ | Top-1 Share | $k_{90}$ |
|---|---:|---:|---:|
| L04 attention output | 0.02554 | 0.0434 | 499 |
| L04 input norm | 0.01511 | 0.0604 | 412 |
| L04 MLP output | 0.000195 | 0.9997 | 1 |
| L04 block output | 0.000196 | 0.9983 | 1 |
| L05 input | 0.000196 | 0.9983 | 1 |

**Table 6.** Collapse localization around Qwen2.5-14B onset.

The same pattern appears in Qwen2.5-7B base.

| Capture | $D_{PR}/d$ | Top-1 Share | $k_{90}$ |
|---|---:|---:|---:|
| L03 attention output | 0.03806 | 0.0386 | 439 |
| L03 input norm | 0.02811 | 0.0533 | 426 |
| L03 MLP output | 0.000280 | 0.9991 | 1 |
| L03 block output | 0.000281 | 0.9971 | 1 |
| L04 input | 0.000281 | 0.9971 | 1 |

**Table 7.** Collapse localization around Qwen2.5-7B onset.

These results support the localization claim that the raw dominant direction appears at MLP/block outputs rather than attention outputs. However, the available $W_{down}$ alignment evidence does not fully explain the phenomenon. Qwen2.5-7B shows high $W_{down}$ alignment after onset, but Qwen2.5-14B shows weak alignment at onset and only moderate alignment later. Pythia also shows high $W_{down}$ alignment without developing a sustained Qwen-like plateau. Thus, MLP/block outputs are associated with onset and restoration, but the exact weight-space or activation-space mechanism remains unresolved.

**Figure 6. Block-localization diagnostics.** Top-1 share rises sharply at MLP/block outputs, while attention outputs and normalized inputs remain comparatively non-collapsed.

![Qwen2.5-14B block localization](data/diagnostics/rank1_cause/qwen2_5_14b/block_localization_top1_share.png)

![Qwen2.5-7B block localization](data/diagnostics/rank1_cause/qwen2_5_7b/block_localization_top1_share.png)

![Qwen2.5-7B W_down alignment](data/diagnostics/rmsnorm_cycle/qwen2_5_7b/w_down_alignment.png)

![Qwen2.5-14B W_down alignment](data/diagnostics/rmsnorm_cycle/qwen2_5_14b/w_down_alignment.png)

---

## 7. Instruction Tuning Preserves the Measured Qwen2.5 Geometry

The Qwen2.5 base and instruction-tuned pairs are nearly identical under this measurement protocol. Both 7B and 14B pairs share the same hotspot layer and have very small mean absolute differences in normalized effective dimension.

| Pair | Mean Absolute $D_{PR}/d$ Difference | Mean Relative Difference | Maximum Absolute Difference | Shared Hotspot |
|---|---:|---:|---:|---|
| Qwen2.5-7B base vs instruct | 9.92e-05 | -1.62% | 0.00179 at final layer | layer 5 |
| Qwen2.5-14B base vs instruct | 4.65e-05 | -0.80% | 0.00137 at final layer | layer 5 |

**Table 8.** Base/instruct similarity in Qwen2.5 residual geometry.

This suggests that the measured middle-layer raw residual geometry is largely inherited from the base model and preserved through instruction tuning. The result should be interpreted narrowly: it applies to Qwen2.5 under WikiText-103 validation and this measurement protocol, not to all instruction-tuned models in general.

**Figure 7. Qwen2.5-14B Instruct diagnostics.** The instruction-tuned model preserves both the top-PC alignment structure and RMSNorm compression behavior observed in the base model.

![Qwen2.5-14B Instruct alignment](data/diagnostics/rank1_cause/qwen2_5_14b_instruct/top_pc_alignment_heatmap.png)

![Qwen2.5-14B Instruct RMSNorm compression](data/diagnostics/rmsnorm_cycle/qwen2_5_14b_instruct/rmsnorm_compression_ratio.png)

---

## 8. Mixtral Collapse Is Not Explained by Simple Router Imbalance

Mixtral is the main architecture contrast because it uses a sparse Mixture-of-Experts structure. It exhibits a strong raw residual collapse, with mean $D_{PR}/d = 0.001847$, minimum $D_{PR}/d = 0.000244$, a hotspot at layer 2, and extreme near rank-1 layers from 2 to 10.

However, the router does not appear collapsed in the simple aggregate sense. Mean normalized router entropy is 0.995, minimum normalized router entropy is 0.975, mean load imbalance is 1.191, and maximum load imbalance is 1.418.

| Pair | Correlation |
|---|---:|
| $D_{PR}/d$ vs router entropy norm | -0.261 |
| $D_{PR}/d$ vs load imbalance | 0.580 |
| Top-32 variance share vs load imbalance | -0.325 |
| Top-32 variance share vs router entropy norm | -0.037 |

**Table 9.** Correlations between Mixtral residual geometry and aggregate router statistics.

These values do not support a simple explanation in which residual collapse is caused by expert-load collapse. The router remains fairly balanced while the residual stream enters a near rank-1 raw regime. Token-level routing structure, expert identity persistence, and expert-output geometry may still matter, but those mechanisms are not resolved by the current aggregate statistics.

**Figure 8. Mixtral diagnostics.** Mixtral shows the same RMSNorm correction cycle despite balanced aggregate routing statistics.

![Mixtral RMSNorm cycle by layer](data/diagnostics/rmsnorm_cycle/mixtral_8x7b/cycle_variance_share_by_layer.png)

![Mixtral block localization](data/diagnostics/rank1_cause/mixtral_8x7b/block_localization_top1_share.png)

---

## 9. GPT-2 and Pythia Provide Necessary Contrast Models

GPT-2 and Pythia prevent the result from being framed as universal. They show non-uniform residual geometry and some anisotropy, but they do not develop the sustained Qwen/Mixtral-style near rank-1 plateau.

| Model | Mean $D_{PR}/d$ | Mean Feature-Subspace Novelty | Sustained Near Rank-1 Plateau? |
|---|---:|---:|---|
| Pythia-1.4B | 0.012551 | 0.409332 | no |
| GPT-2 medium | 0.007067 | 0.247226 | no |
| Qwen2.5-7B base | 0.005694 | 0.362506 | yes |
| GPT-2 small | 0.005506 | 0.334623 | no |
| Qwen2.5-14B base | 0.002826 | 0.283365 | yes |
| Mixtral-8x7B | 0.001847 | 0.304971 | yes |

**Table 10.** Cross-model contrast in mean effective dimension and subspace novelty.

Pythia has the highest mean normalized effective dimension and the highest feature-subspace novelty among the analyzed models. This is a useful contrast: it exhibits anisotropy, but not the persistent common-mode raw residual direction observed in Qwen2.5 and Mixtral.

**Figure 9. Pythia contrast diagnostics.** Pythia shows anisotropy without the sustained near rank-1 raw residual plateau.

![Pythia block localization](data/diagnostics/rank1_cause/pythia_1_4b/block_localization_top1_share.png)

![Pythia RMSNorm cycle by layer](data/diagnostics/rmsnorm_cycle/pythia_1_4b/cycle_variance_share_by_layer.png)

---

## 10. Metric Agreement Supports the Robustness of the Descriptive Result

The main spectral metrics agree directionally across models and layers. Participation-ratio effective dimension, entropy effective rank, and top-$k$ variance concentration all recover the same broad structure.

| Metric Pair | Correlation |
|---|---:|
| $D_{PR}/d$ vs entropy effective rank norm | 0.967 |
| $D_{PR}/d$ vs top-1 variance share | -0.745 |
| $D_{PR}/d$ vs top-32 variance share | -0.764 |
| Entropy effective rank norm vs top-32 variance share | -0.858 |
| Top-1 variance share vs top-32 variance share | 0.988 |

**Table 11.** Agreement among residual spectral metrics.

This agreement is important because the central result does not depend on a single fragile statistic. Low participation ratio, low entropy effective rank, and high top-1/top-32 variance share all point to the same raw residual anisotropy. Feature-subspace novelty should be interpreted separately: it measures how much the dominant subspace changes across adjacent layers, not how many dimensions are active within a layer.

---

## 11. Summary of Results

The experiments support a distinction between raw residual geometry and normalized computational geometry. Qwen2.5 and Mixtral develop a stable dominant direction in the raw pre-normalization residual stream. This direction can make the raw covariance spectrum appear nearly rank-1 across sustained middle-layer regions. However, RMSNorm suppresses the dominant direction before sublayer computation, and normalized activation views are substantially higher-dimensional.

The best current interpretation is therefore:

> Some modern RMSNorm-based models carry a large, stable common-mode direction in the raw residual stream. RMSNorm repeatedly suppresses this direction before computation, while MLP/block outputs restore it in the raw residual pathway.

This framing avoids the unsupported claim that the model computes in rank 1. The evidence instead points to a repeated geometric cycle: raw common-mode dominance, normalization-based suppression, sublayer computation in a less collapsed view, and restoration of the common-mode direction by block outputs. The remaining open question is whether this dominant direction is inert bookkeeping or a load-bearing signal re-encoded through normalization.

---

## Notes for Figure Placement

The following figure paths from the experiment artifacts should be included in the paper version where available:

| Figure | Suggested File |
|---|---|
| Normalized effective dimension ablation, Qwen2.5-14B | `data/diagnostics/rank1_cause/qwen2_5_14b/normalization_ablation_d_pr_norm.png` |
| Normalized effective dimension ablation, Mixtral | `data/diagnostics/rank1_cause/mixtral_8x7b/normalization_ablation_d_pr_norm.png` |
| Top-1 share ablation, Qwen2.5-14B | `data/diagnostics/rank1_cause/qwen2_5_14b/normalization_ablation_top1_share.png` |
| Top-PC alignment heatmap, Qwen2.5-14B | `data/diagnostics/rank1_cause/qwen2_5_14b/top_pc_alignment_heatmap.png` |
| Top-PC alignment heatmap, Mixtral | `data/diagnostics/rank1_cause/mixtral_8x7b/top_pc_alignment_heatmap.png` |
| RMSNorm compression, Qwen2.5-14B | `data/diagnostics/rmsnorm_cycle/qwen2_5_14b/rmsnorm_compression_ratio.png` |
| RMSNorm compression, Mixtral | `data/diagnostics/rmsnorm_cycle/mixtral_8x7b/rmsnorm_compression_ratio.png` |
| Block-stage cycle, Qwen2.5-14B layer 5 | `data/diagnostics/rmsnorm_cycle/qwen2_5_14b/L05_cycle_variance_share.png` |
| Block-stage cycle, Qwen2.5-7B layer 4 | `data/diagnostics/rmsnorm_cycle/qwen2_5_7b/L04_cycle_variance_share.png` |
| Block localization, Qwen2.5-14B | `data/diagnostics/rank1_cause/qwen2_5_14b/block_localization_top1_share.png` |
| Mixtral cycle variance by layer | `data/diagnostics/rmsnorm_cycle/mixtral_8x7b/cycle_variance_share_by_layer.png` |
