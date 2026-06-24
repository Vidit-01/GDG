# Mechanism Consistency Check

This report is generated from existing CSV artifacts. It checks sampled mechanism diagnostics against the all-layer near-rank-1 plateaus.

## Overall Judgment

The sampled mechanism diagnostics are consistent with the paper's mechanism story where the relevant data exist.

Important boundary: this is not an all-layer mechanism proof. The RMSNorm-cycle, block-localization, normalization-ablation, top-PC-alignment, and W_down diagnostics are sampled-layer diagnostics in the current artifacts.

- Consistent checks: 22
- Mixed/descriptive checks: 4
- Not available or not applicable checks: 6
- Failed checks: 0

## Detailed Checks

- **mixtral_8x7b / sampled top-PC alignment**: `consistent`. 10 plateau pairs; min cosine=0.99998, mean cosine=0.999992
- **mixtral_8x7b / sampled token-normalization ablation**: `consistent`. plateau sampled layers=2-5, 10; min raw top1=0.99249, max token-normalized top1=0.059362
- **mixtral_8x7b / sampled RMSNorm directional compression**: `consistent`. plateau sampled layers=2, 5, 10; max top-PC compression=6.13023e-05, max specificity=5.86795e-05, below random mean=True
- **mixtral_8x7b / sampled RMSNorm cycle**: `consistent`. plateau sampled layers=2, 5, 10; min raw share=0.98133, max norm share=0.00043767, max attn share=0.14396, min block share=0.97555, MLP>=0.5 layers=none
- **mixtral_8x7b / sampled block-localization onset**: `consistent`. candidate layers=1-4; passing layers=1, 3-4; MLP-high layers=1
- **mixtral_8x7b / sampled W_down alignment**: `not_available`. no usable W_down alignment CSV
- **qwen2_5_14b / sampled top-PC alignment**: `consistent`. 3 plateau pairs; min cosine=0.999708, mean cosine=0.999832
- **qwen2_5_14b / sampled token-normalization ablation**: `consistent`. plateau sampled layers=5, 10, 20; min raw top1=0.99088, max token-normalized top1=0.066123
- **qwen2_5_14b / sampled RMSNorm directional compression**: `consistent`. plateau sampled layers=5, 10, 20; max top-PC compression=5.74472e-07, max specificity=2.08008e-05, below random mean=True
- **qwen2_5_14b / sampled RMSNorm cycle**: `consistent`. plateau sampled layers=5, 10, 20; min raw share=0.98199, max norm share=0.0002429, max attn share=0.050187, min block share=0.98182, MLP>=0.5 layers=5
- **qwen2_5_14b / sampled block-localization onset**: `consistent`. candidate layers=4-6; passing layers=4-6; MLP-high layers=4
- **qwen2_5_14b / sampled W_down alignment**: `descriptive_mixed`. plateau sampled layers=5, 10, 20; min cosine=0.1903, max cosine=0.6512; all sampled layers=4-5, 10, 20
- **qwen2_5_14b_instruct / sampled top-PC alignment**: `consistent`. 3 plateau pairs; min cosine=0.999691, mean cosine=0.999826
- **qwen2_5_14b_instruct / sampled token-normalization ablation**: `consistent`. plateau sampled layers=5, 10, 20; min raw top1=0.99097, max token-normalized top1=0.066494
- **qwen2_5_14b_instruct / sampled RMSNorm directional compression**: `consistent`. plateau sampled layers=5, 10, 20; max top-PC compression=6.19653e-07, max specificity=2.16928e-05, below random mean=True
- **qwen2_5_14b_instruct / sampled RMSNorm cycle**: `consistent`. plateau sampled layers=5, 10, 20; min raw share=0.98193, max norm share=0.00025022, max attn share=0.051802, min block share=0.98178, MLP>=0.5 layers=5
- **qwen2_5_14b_instruct / sampled block-localization onset**: `consistent`. candidate layers=4-6; passing layers=4-6; MLP-high layers=4
- **qwen2_5_14b_instruct / sampled W_down alignment**: `descriptive_mixed`. plateau sampled layers=5, 10, 20; min cosine=0.1897, max cosine=0.6536; all sampled layers=4-5, 10, 20
- **qwen2_5_7b / sampled top-PC alignment**: `consistent`. 6 plateau pairs; min cosine=0.996757, mean cosine=0.99855
- **qwen2_5_7b / sampled token-normalization ablation**: `consistent`. plateau sampled layers=4-5, 10, 16; min raw top1=0.99099, max token-normalized top1=0.052724
- **qwen2_5_7b / sampled RMSNorm directional compression**: `consistent`. plateau sampled layers=4-5, 10; max top-PC compression=8.21821e-07, max specificity=2.85063e-05, below random mean=True
- **qwen2_5_7b / sampled RMSNorm cycle**: `consistent`. plateau sampled layers=4-5, 10; min raw share=0.98841, max norm share=0.00016715, max attn share=0.04322, min block share=0.98756, MLP>=0.5 layers=4
- **qwen2_5_7b / sampled block-localization onset**: `consistent`. candidate layers=3-6; passing layers=3-6; MLP-high layers=3
- **qwen2_5_7b / sampled W_down alignment**: `descriptive_mixed`. plateau sampled layers=4-5, 10; min cosine=0.7056, max cosine=0.8019; all sampled layers=3-5, 10, 20
- **qwen2_5_7b_instruct / sampled top-PC alignment**: `not_available`. no top_pc_alignment.csv
- **qwen2_5_7b_instruct / sampled token-normalization ablation**: `not_available`. no diagnostic_metrics.csv
- **qwen2_5_7b_instruct / sampled RMSNorm directional compression**: `consistent`. plateau sampled layers=4-5, 10; max top-PC compression=8.38253e-07, max specificity=2.88977e-05, below random mean=True
- **qwen2_5_7b_instruct / sampled RMSNorm cycle**: `consistent`. plateau sampled layers=4-5, 10; min raw share=0.98964, max norm share=0.00017602, max attn share=0.05172, min block share=0.98889, MLP>=0.5 layers=4
- **qwen2_5_7b_instruct / sampled block-localization onset**: `not_available`. no diagnostic_metrics.csv
- **qwen2_5_7b_instruct / sampled W_down alignment**: `descriptive_mixed`. plateau sampled layers=4-5, 10; min cosine=0.7069, max cosine=0.8023; all sampled layers=3-5, 10, 20
- **pythia_1_4b / sampled RMSNorm cycle**: `not_applicable`. no sampled RMSNorm-cycle layers inside plateau none
- **pythia_1_4b / sampled W_down alignment**: `not_applicable`. no W_down rows inside plateau none; all sampled min=0.655, max=0.8848
