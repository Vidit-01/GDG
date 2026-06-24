# Related Work Notes: Rank Collapse, MLPs, and Normalization

## Why This Matters for Our Framing

Our results show near rank-1 residual-stream regimes in some pretrained transformers, especially Qwen2.5 and Mixtral. The closest literature supports this as a meaningful geometric phenomenon, but it does not support a simple causal statement such as "the MLP causes collapse" for transformers.

A safer framing is:

> Rank collapse and low-dimensional activation geometry are known failure modes in deep networks and self-attention systems. In feed-forward networks, unnormalized depth can drive rank collapse, while normalization can preserve rank or push representations toward more isometric geometry. In transformers, prior theory more often attributes token-rank collapse to repeated self-attention dynamics, with residual scaling, skip connections, LayerNorm, masking, and sometimes MLP blocks modulating or preventing degeneration. Our pretrained-model measurements therefore should be read as empirical residual-stream geometry, not as proof that the MLP sublayer causes the observed bottleneck.

## Papers to Cite

### Normalization prevents rank collapse in feed-forward networks

Daneshmand et al. (NeurIPS 2020), "Batch Normalization Provably Avoids Rank Collapse for Randomly Initialised Deep Networks."

- Core point: unnormalized randomly initialized deep networks can suffer rapid rank collapse in intermediate representations.
- They show BatchNorm avoids rank collapse in deep linear networks and empirically extends rank robustness to ReLU networks.
- Useful for our paper: this is the cleanest citation for "normalization prevents rank collapse" in deep feed-forward/MLP-like networks.
- Link: https://arxiv.org/abs/2003.01652

Joudaki, Daneshmand, and Bach (NeurIPS 2023), "On the impact of activation and normalization in obtaining isometric embeddings at initialization."

- Core point: previous normalization/rank-collapse theory did not fully cover LayerNorm, which is central to transformers.
- They prove that LayerNorm together with nonlinear activation biases the Gram matrix of an MLP toward the identity with depth at initialization.
- Useful for our paper: this is the closest match to "LayerNorm plus MLP activations prevents collapse / promotes isometry."
- Link: https://arxiv.org/abs/2305.18399

### Transformer rank collapse is usually attributed to attention dynamics

Dong, Cordonnier, and Loukas (ICML 2021), "Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth."

- Core point: pure self-attention without skip connections or MLPs converges doubly exponentially toward rank-1 token representations.
- They report that skip connections and MLPs stop this degeneration in standard transformer variants.
- Useful for our paper: cite this when connecting near rank-1 token/residual geometry to the rank-collapse literature, but do not use it to claim MLPs cause collapse.
- Link: https://arxiv.org/abs/2103.03404

Noci et al. (NeurIPS 2022), "Signal Propagation in Transformers: Theoretical Perspectives and the Role of Rank Collapse."

- Core point: rank collapse at initialization can hinder transformer training by causing query/key gradients to vanish.
- They discuss prevention through depth-dependent residual-branch scaling.
- Useful for our paper: this links rank collapse to trainability and Q/K learning dynamics.
- Link: https://arxiv.org/abs/2206.03126

Wu et al. (NeurIPS 2024), "On the Role of Attention Masks and LayerNorm in Transformers."

- Core point: masked self-attention can still collapse, sparse/local masks slow collapse, and LayerNorm changes the dynamical picture rather than being irrelevant.
- They show both collapse cases and counterexamples where LayerNorm permits equilibria of ranks from one to full.
- Useful for our paper: use this to avoid overclaiming that LayerNorm always prevents collapse in transformers.
- Link: https://arxiv.org/abs/2405.18781

Joseph et al. (ICLR 2025), "Lambda-Skip Connections: the architectural component that prevents Rank Collapse."

- Core point: skip connections, LayerNorm, and MLPs are empirically implicated in mitigating rank collapse, while their lambda-skip formulation gives sufficient conditions for collapse prevention across sequence models.
- Useful for our paper: cite this for the broader architectural-components story, especially residual/skip strength.
- Link: https://arxiv.org/abs/2410.10609

Nait Saada, Naderi, and Tanner (ICML 2025), "Mind the Gap: a Spectral Analysis of Rank Collapse and Signal Propagation in Attention Layers."

- Core point: softmax attention can create a spectral gap that drives rank collapse, including a width/context-length form of collapse.
- Useful for our paper: cite if discussing spectral spikes and top-principal-component dominance as attention-relevant geometry.
- Link: https://arxiv.org/abs/2410.07799

Giorlandino and Goldt (ICLR 2026), "Two failure modes of deep transformers and how to avoid them: a unified theory of signal propagation at initialisation."

- Core point: transformer initialization can fail through rank collapse or entropy collapse; their framework includes self-attention, LayerNorm, skip connections, and ReLU MLPs.
- Useful for our paper: cite as a recent synthesis of initialization, normalization, residual strength, and MLP effects in deep transformers.
- Link: https://arxiv.org/abs/2505.24333

## Suggested Paper Paragraph

Prior work identifies rank collapse as a recurring geometric failure mode in deep networks and attention systems. In feed-forward networks, unnormalized depth can rapidly concentrate intermediate representations into low-rank subspaces, while BatchNorm provably preserves nontrivial rank in deep linear networks and empirically improves rank robustness in ReLU networks (Daneshmand et al., 2020). More directly relevant to transformer-style normalization, Joudaki et al. (2023) show that LayerNorm combined with nonlinear activations drives the Gram matrix of multilayer perceptrons toward an isometric structure at initialization. Transformer-specific analyses, however, usually locate token-rank collapse in repeated self-attention dynamics rather than in the MLP alone: pure attention can lose rank doubly exponentially with depth, while skip connections and MLPs counteract degeneration (Dong et al., 2021), and rank collapse can produce vanishing query/key gradients unless residual branches are scaled appropriately (Noci et al., 2022). Later work complicates the role of LayerNorm, showing that it can alter the set of possible equilibria but does not universally rule out collapse (Wu et al., 2024). We therefore treat the near rank-1 regimes observed here as empirical residual-stream bottlenecks whose mechanism remains open, motivating targeted pre/post-attention, pre/post-MLP, and pre/post-normalization diagnostics.

## How to Use This in Our Claims

Use:

- "Our observations are consistent with a broader rank-collapse literature."
- "Normalization and residual/skip structure are known to modulate low-rank collapse."
- "Feed-forward-network theory supports the idea that normalization can preserve representation rank."
- "Transformer-specific theory cautions that attention, residual scaling, LayerNorm, and MLPs interact."

Avoid:

- "The MLP causes the observed near rank-1 residual stream."
- "LayerNorm prevents rank collapse in transformers."
- "This proves collapse is an initialization artifact."
- "These pretrained residual-stream bottlenecks are the same phenomenon as theoretical pure-attention rank collapse."
