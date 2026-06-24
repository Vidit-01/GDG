Since you're asking for text that will go directly into the paper, I'll write it in a paper-style **Results** section matching the tone and structure of your draft, while using the findings from the residual geometry experiment document.

---

# 4 Results

We evaluate residual-stream geometry across a suite of pretrained causal language models, including dense Transformers (GPT-2, Pythia, Qwen2.5) and a sparse Mixture-of-Experts model (Mixtral). Across all models, we observe substantial variation in representational dimensionality across depth. However, the strongest and most consistent phenomenon is not a global collapse of representation, but the emergence of a stable dominant direction in the raw residual stream of several modern RMSNorm-based architectures. We therefore organize the results around six empirical findings.

---

## 4.1 Residual Redundancy Is Strongly Non-Uniform Across Depth

Effective dimensionality varies substantially across layers in every model. Rather than monotonically decreasing with depth, residual geometry follows a characteristic bottleneck profile consisting of:

1. relatively high effective dimensionality in the earliest layers,
    
2. rapid dimensional collapse in the first few transformer blocks,
    
3. a prolonged low-dimensional regime,
    
4. partial re-expansion in later layers.
    

Table 1 summarizes the strongest redundancy hotspot observed in each model.

|Model|Minimum Layer|Normalized Depth|Minimum $D_{PR}/d$|$k_{90}$|Top-32 Variance Share|
|---|---|---|---|---|---|
|Mixtral-8x7B|2|0.065|0.000244|1|0.999916|
|Qwen2.5-14B Base|5|0.106|0.000196|1|0.998848|
|Qwen2.5-14B Instruct|5|0.106|0.000196|1|0.998846|
|Qwen2.5-7B Base|5|0.185|0.000280|1|0.998037|
|Qwen2.5-7B Instruct|5|0.185|0.000280|1|0.998267|
|GPT-2 Small|3|0.273|0.001721|4|0.936675|
|GPT-2 Medium|4|0.174|0.001493|5|0.927342|
|Pythia-1.4B|5|0.217|0.000894|353|0.805600|

**Table 1:** Strongest redundancy hotspots across model families.

The location of the minimum-dimensional region occurs consistently in early or early-middle layers rather than near the output. Moreover, all models exhibit substantial recovery in effective dimensionality after the bottleneck, indicating that the observed collapse is not terminal.

**Figure 1. Depth-wise normalized participation-ratio effective dimension ($D_{PR}/d$) across model families.**

_Insert Figure: depth_profile_dpr.png_

---

## 4.2 Qwen2.5 and Mixtral Exhibit Sustained Near Rank-1 Raw Residual Regimes

To identify extreme anisotropy, we define a near rank-1 layer as satisfying

[  
\text{Top1 Share} \ge 0.99  
\quad\text{and}\quad  
k_{90} \le 1.  
]

Under this criterion, Qwen2.5 and Mixtral exhibit extended depth ranges in which a single principal component explains nearly all centered residual variance.

|Model|Extreme Layers|Count|
|---|---|---|
|Qwen2.5-14B Base|5–25|21|
|Qwen2.5-14B Instruct|5–25|21|
|Qwen2.5-7B Base|4–17|14|
|Qwen2.5-7B Instruct|4–18|15|
|Mixtral-8x7B|2–10|9|
|GPT-2 Small|None|0|
|GPT-2 Medium|None|0|
|Pythia-1.4B|None|0|

**Table 2:** Sustained near rank-1 raw residual regimes.

For Qwen2.5 and Mixtral, the dominant principal component frequently explains more than 99% of the centered residual variance across many consecutive layers. In contrast, GPT-2 and Pythia exhibit low-dimensional bottlenecks but never enter an extended near rank-1 regime.

These results indicate that extreme anisotropy is not a universal property of Transformer residual streams, but instead emerges selectively in specific modern architectures.

**Figure 2. Top-1 variance share across depth.**

_Insert Figure: top1_share_depth.png_

---

## 4.3 The Dominant Direction Persists Across Layers

The near rank-1 plateau could arise from either:

1. independent low-rank directions appearing separately at each layer, or
    
2. a single dominant direction persisting across depth.
    

Top-principal-component alignment analysis strongly supports the second interpretation.

Across Qwen2.5 and Mixtral, cosine similarities between top principal components of non-adjacent layers frequently exceed 0.999. Representative examples are shown in Table 3.

|Model|Sampled Layers|Alignment Pattern|
|---|---|---|
|Qwen2.5-14B Base|L05, L10, L20, L30, L40|mostly 0.999+|
|Qwen2.5-14B Instruct|L05, L10, L20, L30, L40|mostly 0.999+|
|Qwen2.5-7B Base|L04, L05, L10, L16, L20|0.997–0.999+|
|Mixtral-8x7B|L02, L03, L04, L05, L10, L20|mostly 0.999+|

**Table 3:** Cross-layer alignment of dominant residual directions.

The persistence of a shared dominant direction suggests the presence of a global common-mode component carried through large portions of the residual stream rather than repeated local collapses.

**Figure 3. Pairwise cosine similarity between raw residual top principal components across layers.**

_Insert Figure: top_pc_alignment_heatmap.png_

---

## 4.4 Normalization Removes the Apparent Collapse

Although the raw residual stream often appears nearly rank-1, this collapse largely disappears after token-wise normalization or when examining RMSNorm-normalized computational states.

Across all analyzed Qwen and Mixtral layers, effective dimensionality increases dramatically after normalization, while top-1 variance share drops by orders of magnitude.

This observation changes the interpretation of the rank-1 phenomenon. The results do **not** imply that the model performs computation in a one-dimensional space. Instead, the raw residual stream contains a dominant common direction that is substantially removed before the attention and MLP sublayers perform computation.

**Figure 4. Effective dimension before and after normalization.**

_Insert Figure: normalization_ablation_dpr.png_

---

## 4.5 RMSNorm Selectively Suppresses the Dominant Direction

To quantify the effect of RMSNorm, we measure variance along the raw-input top principal component before and after normalization.

For a raw activation (h) and dominant direction (v),

# [  
\text{Compression}(v)

\frac{\mathrm{Var}(\mathrm{RMSNorm}(h)\cdot v)}  
{\mathrm{Var}(h\cdot v)}.  
]

Table 4 compares compression of the dominant direction against random directions.

|Model|Layer|Top-PC Compression|Random Mean Compression|Specificity|
|---|---|---|---|---|
|Qwen2.5-14B Base|5|(1.77\times10^{-7})|(3.18\times10^{-2})|(5.55\times10^{-6})|
|Qwen2.5-14B Instruct|5|(1.76\times10^{-7})|(3.17\times10^{-2})|(5.54\times10^{-6})|
|Qwen2.5-7B Base|4|(5.00\times10^{-7})|(2.71\times10^{-1})|(1.85\times10^{-6})|
|Qwen2.5-7B Instruct|4|(4.66\times10^{-7})|(2.94\times10^{-1})|(1.58\times10^{-6})|
|Mixtral-8x7B|2|(6.82\times10^{-6})|(4.78)|(1.43\times10^{-6})|

**Table 4:** RMSNorm directional compression.

The dominant direction is suppressed several orders of magnitude more strongly than random directions. Consequently, RMSNorm acts not merely as a scale normalizer but as a highly selective geometric filter that removes the dominant common-mode component before computation.

**Figure 5. RMSNorm compression ratio for the dominant direction versus random directions.**

_Insert Figure: rmsnorm_compression.png_

---

## 4.6 RMSNorm Participates in a Repeated Geometric Correction Cycle

Stage-wise diagnostics reveal a recurring pattern throughout collapsed regions of Qwen and Mixtral:

[  
\text{Raw Residual Dominance}  
\rightarrow  
\text{RMSNorm Suppression}  
\rightarrow  
\text{Attention Computation}  
\rightarrow  
\text{MLP Reconstruction}  
\rightarrow  
\text{Raw Residual Dominance}.  
]

Table 5 illustrates this cycle.

|Model|Layer|Raw Input|RMSNorm Input|Attention Output|MLP Output|Block Output|
|---|---|---|---|---|---|---|
|Qwen2.5-14B Base|5|0.9967|0.000114|0.001614|0.8083|0.9960|
|Qwen2.5-14B Base|10|0.9917|0.000147|0.007436|0.0187|0.9897|
|Qwen2.5-7B Base|4|0.9947|0.000052|0.02004|0.8987|0.9923|
|Qwen2.5-7B Base|10|0.9884|0.000167|0.04322|0.0393|0.9876|
|Mixtral-8x7B|2|0.9997|0.000076|0.1440|0.0632|0.9993|
|Mixtral-8x7B|10|0.9813|0.000438|0.0684|0.0975|0.9755|

**Table 5:** Variance share along the raw-input dominant direction through the Transformer block.

The dominant direction explains nearly all variance at the raw block input, almost none after RMSNorm, and then re-emerges by the block output. Attention outputs generally do not recreate the dominant direction. Instead, the strongest reappearance occurs at the MLP and block-output stages.

**Figure 6. Variance share along the raw-input top principal component across Transformer block stages.**

_Insert Figure: stagewise_variance_cycle.png_

---

## 4.7 Collapse Emerges at MLP Outputs Rather Than Attention Outputs

To localize the origin of the dominant direction, we analyzed activation geometry around the onset of collapse.

For both Qwen2.5-7B and Qwen2.5-14B, attention outputs and RMSNorm-normalized inputs remain substantially higher-dimensional. In contrast, MLP outputs immediately transition into the near rank-1 regime.

This localization indicates that the dominant residual direction is not generated primarily by attention mechanisms. Instead, it emerges at the MLP/block-output stage and is subsequently carried through the residual pathway until being suppressed again by RMSNorm in the next layer.

**Figure 7. Localization of collapse onset around the Qwen bottleneck region.**

_Insert Figure: collapse_localization.png_

---

### Summary

Across model families, residual geometry exhibits strong depth-dependent anisotropy. However, the central result is not representational collapse. Rather, Qwen2.5 and Mixtral develop a stable dominant direction that persists across many layers of the raw residual stream. RMSNorm selectively removes this direction before computation, while MLP and residual pathways subsequently restore it. Together, these findings support a geometric interpretation in which RMSNorm acts as a repeated corrective mechanism operating on a persistent common-mode residual component.