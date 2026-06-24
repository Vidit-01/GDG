We study the internal geometry of pretrained transformer language models by measuring residual-stream activations across depth. All models are evaluated in a frozen setting: no training, fine-tuning, weight updates, or activation interventions are performed. The goal of the experiment is to characterize how token representations are distributed across the residual-stream feature space at different layers and across different model families.

**Models**

We evaluate a suite of pretrained causal language models chosen to cover model scale, architecture family, instruction tuning, and mixture-of-experts routing:

|Model|Role|
|---|---|
|GPT-2 small|Small dense baseline|
|GPT-2 medium|Same-family scale comparison|
|Pythia-1.4B|Intermediate dense baseline|
|Qwen2.5-7B|Modern dense base model|
|Qwen2.5-7B-Instruct|Matched instruction-tuned 7B model|
|Qwen2.5-14B|Larger dense base model|
|Qwen2.5-14B-Instruct|Matched instruction-tuned 14B model|
|Mixtral-8x7B|Sparse mixture-of-experts model|

This model suite allows comparison across small dense transformers, larger modern dense transformers, base versus instruction-tuned checkpoints, and dense versus MoE architectures.

**Dataset and Tokenization**

All models are evaluated on text from the Wikitext-103 validation split. Each model uses its native tokenizer. The same raw text source is used across models, but token sequences are not identical because tokenizers differ across model families. Each model is evaluated on a fixed token budget, with activations collected over batches of fixed sequence length.

### Residual-Stream Geometry Analysis

For each model, we capture the residual stream entering every transformer block. Let

$$  
X_l \in \mathbb{R}^{n \times d}  
$$

denote the token-by-feature activation matrix at layer (l), where (n) is the number of observed tokens and (d) is the hidden dimension. Activations are centered across tokens and used to compute the empirical covariance matrix

$$  
C_l=\frac{1}{n-1}\tilde X_l^\top \tilde X_l,  
\qquad  
\tilde X_l=X_l-\mu_l,  
$$

where ($\mu_l$) is the token-wise mean activation. We then eigendecompose ($C_l$) to obtain the covariance spectrum

$$  
\lambda_1 \ge \lambda_2 \ge \cdots \ge \lambda_d.  
$$

To avoid storing all activations, covariance statistics are accumulated online during dataset traversal.

#### Geometry Metrics

From the covariance spectrum, we compute effective-dimensionality and spectral-concentration metrics. The primary measure is the participation-ratio effective dimension,

 $$  
D_{\mathrm{PR}}

\frac{\left(\sum_i \lambda_i\right)^2}  
{\sum_i \lambda_i^2},  
$$

which we report in normalized form as ($D_{\mathrm{PR}}/d$). We additionally compute entropy effective rank,

$$ D_{\mathrm{entropy}} = \exp\left( -\sum_i p_i \log p_i \right), \qquad p_i= \frac{\lambda_i}{\sum_j \lambda_j} $$


To characterize spectral concentration, we record top-1, top-10, and top-32 variance share, together with $k_{90}$ and $k_{95}$, the number of principal components required to explain 90% and 95% of total variance, respectively.

Finally, we compute feature-subspace novelty between consecutive layers by comparing their leading principal subspaces, providing a measure of how dominant feature directions evolve across depth.
### Diagnostic Analyses

To investigate the mechanisms underlying residual-stream geometry, we conduct a set of targeted diagnostics on selected layers. Activations are captured at multiple stages within a transformer block,

$$
\text{Input}
\rightarrow
\text{Norm}
\rightarrow
\text{Attention}
\rightarrow
\text{Post-Norm}
\rightarrow
\text{MLP}
\rightarrow
\text{Output},
$$

and the same spectral metrics used in the main residual-stream analysis are computed at each stage. These diagnostics are designed to localize where geometric concentration emerges and how it evolves throughout block computation.

#### Diagnostic Summary

| Diagnostic              | Purpose                                                                  | Measurements                                                                                |
| ----------------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| Block-stage activations | Localize geometric changes within a transformer block                    | Spectral metrics at Input, Norm, Attention, Post-Norm, MLP, and Output                      |
| Normalization ablations | Distinguish true low-dimensional structure from normalization artifacts  | Raw, L2-normalized, RMS-normalized, feature-standardized, remove top-1 PC, remove top-5 PCs |
| RMSNorm cycle           | Track the fate of dominant residual directions through block computation | Variance and variance-share along the raw input top principal direction                     |
| RMSNorm compression     | Test whether RMSNorm suppresses dominant directions selectively          | Compression of the top principal direction relative to random directions                    |
| MoE routing (Mixtral)   | Compare residual geometry with expert-routing behavior                   | Expert load, router entropy, normalized entropy, and load imbalance                         |

#### Normalization Ablations

For selected activations, spectra are additionally computed under several transformed views.

| View         | Transformation                                   |
| ------------ | ------------------------------------------------ |
| Raw          | Original captured activations                    |
| L2           | Token-wise L2 normalization                      |
| RMS          | Token-wise RMS normalization                     |
| Standardized | Feature-wise standardization across tokens       |
| −PC1         | Removal of the leading principal component       |
| −PC5         | Removal of the leading five principal components |

These ablations distinguish concentration arising from global scale or dominant common directions from concentration that persists under normalization.

#### RMSNorm-Cycle Diagnostic

For RMSNorm-based models, we compute the top principal direction of the raw block input and track its variance contribution throughout the block. We additionally compare RMSNorm-induced compression along this direction against randomly sampled control directions. This diagnostic determines whether dominant residual directions are preserved, suppressed, or reintroduced across normalization, attention, MLP, and residual-addition stages.

#### Mixture-of-Experts Routing

For Mixtral-8x7B, we additionally collect aggregate routing statistics from MoE layers, including expert load, router entropy, normalized entropy, and load imbalance. These measurements allow residual-stream geometry to be compared against expert-routing behavior and test whether geometric concentration can be explained by simple routing imbalance.
