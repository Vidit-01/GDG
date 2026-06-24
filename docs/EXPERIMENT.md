# Phase 1 Experimental Design: Representational Redundancy in Pretrained Transformers

## Purpose

This document defines the complete Phase 1 experiment for a paper-ready empirical study of representational redundancy in pretrained transformer language models.

The study measures frozen pretrained models only. There is no training, no fine-tuning, no intervention experiment, and no Phase 2 in the current scope.

The central question is:

> How does residual-stream redundancy vary across depth, scale, training regime, and architecture class in pretrained transformer language models?

The experiment is designed to produce clear, reproducible single-run measurements across a deliberately chosen model suite. It does not include model seed sweeps or formal robustness-validity experiments. Claims must therefore be phrased as patterns observed under a fixed measurement protocol.

---

## Paper-Level Claim

### Main Claim

Pretrained transformer models exhibit non-uniform depth-wise residual-stream geometry. The degree and location of representational redundancy differ across model scale, dense architecture families, instruction tuning, and mixture-of-experts routing.

### Supported Claim Type

The experiment supports:
- descriptive empirical characterization,
- cross-model comparison under a shared protocol,
- geometry-based hypotheses about residual-stream redundancy.

The experiment does not support:
- statistical generalization across random seeds,
- causal claims about training or architecture,
- claims that patterns are invariant across datasets or checkpoints,
- claims about downstream task performance.

---

## Model Suite

Use six models for the main Phase 1 paper. This gives a clean comparison across scale, family, tuning, and architecture.

| Role | Model | HuggingFace ID | Params | Layers | Hidden Dim | Architecture | Purpose |
|------|-------|----------------|--------|--------|------------|--------------|---------|
| Small dense baseline | GPT-2 small | `openai-community/gpt2` | 124M | 12 | 768 | Dense decoder-only | Fast sanity check and low-depth reference |
| Same-family scale | GPT-2 medium | `openai-community/gpt2-medium` | 355M | 24 | 1024 | Dense decoder-only | Tests depth/scale change within GPT-2 family |
| Intermediate dense | Pythia-1.4B | `EleutherAI/pythia-1.4b` | 1.4B | 24 | 2048 | Dense decoder-only | Bridge between GPT-2 and 7B-class models |
| Modern dense base | Llama-2-7B base | `meta-llama/Llama-2-7b-hf` | 7B | 32 | 4096 | Dense decoder-only | Main modern base model |
| Matched instruction/chat | Llama-2-7B chat | `meta-llama/Llama-2-7b-chat-hf` | 7B | 32 | 4096 | Dense decoder-only | Training-regime comparison against base |
| MoE architecture | Mixtral-8x7B | `mistralai/Mixtral-8x7B-v0.1` | ~47B total, ~13B active/token | 32 | 4096 | Sparse MoE decoder-only | Architecture contrast via expert routing |

### Fallback Model Choices

If gated access prevents use of Llama-2:
- Replace Llama-2 base/chat with a matched open base/instruct pair from the same family, such as Qwen, Mistral, Gemma, or Llama-3/3.1 if accessible.
- The base and instruction model should share architecture and size as closely as possible.

If Mixtral is too memory-intensive:
- Use a smaller open MoE model, such as `Qwen/Qwen1.5-MoE-A2.7B`, as the MoE architecture contrast.
- If no MoE can be run, report the study as dense-only and leave MoE as future work.

### Why This Suite Is Paper-Ready

The model set isolates four useful axes:

1. **Depth/scale within a family:** GPT-2 small vs GPT-2 medium.
2. **Scale transition:** GPT-2/Pythia vs 7B-class models.
3. **Training regime:** Llama-2-7B base vs Llama-2-7B chat.
4. **Architecture class:** dense Llama/Mistral-style models vs sparse MoE Mixtral.

---

## Data Protocol

### Dataset

Use one fixed text corpus sample for all models.

Recommended default:
- WikiText-103 validation set.

Acceptable alternative:
- A fixed OpenWebText or C4 validation subset.

### Token Budget

Use a fixed token budget per model.

| Model Class | Main Tokens | Sequence Length | Notes |
|-------------|-------------|-----------------|-------|
| GPT-2 small | 300k | 512 or 1024 | Cheap; useful for clean curves |
| GPT-2 medium | 300k | 512 or 1024 | Same as GPT-2 small |
| Pythia-1.4B | 200k-300k | 512 or 1024 | Intermediate cost |
| Llama-2-7B base | 100k-200k | 512 or 1024 | Use smaller batch |
| Llama-2-7B chat | 100k-200k | 512 or 1024 | Match base token budget |
| Mixtral-8x7B | 50k-100k | 512 | MoE is expensive; smaller budget acceptable |

### Sampling

Use one deterministic dataset sample:
- fixed document ordering,
- fixed truncation/chunking strategy,
- fixed maximum number of tokens per model,
- same raw text segments across models where possible.

Do not perform seed sweeps.

### Tokenizer Handling

Each model uses its native tokenizer. Because tokenizers differ, the same raw text does not yield identical token sequences across models. This must be reported as a limitation.

Record for each model:
- tokenizer name,
- number of raw documents used,
- number of model tokens processed,
- sequence length,
- whether BOS/EOS tokens were inserted.

---

## Activation Targets

### Primary Representation

Measure the residual stream entering each transformer block.

For layer `l`, collect:

```text
h_l = hidden state before block l
```

Also collect the final residual stream after the last block if convenient.

### Rationale

The residual stream is the shared representational workspace across layers. Measuring the block input provides a consistent depth index and avoids mixing attention/MLP internal implementation details.

### Model-Specific Hook Targets

| Family | Target |
|--------|--------|
| GPT-2 | hidden states entering each `GPT2Block` |
| Pythia/GPT-NeoX-style | hidden states entering each transformer layer |
| Llama | hidden states entering each decoder layer |
| Mixtral | hidden states entering each decoder layer, before self-attention and MoE MLP |

### Optional Diagnostic Activations

Only if needed for interpretation, collect one diagnostic pass on one or two models:
- post-block residual stream,
- post-attention residual stream,
- post-MLP residual stream,
- pre-normalization vs post-normalization hidden state.

These diagnostics should not expand into a second full study.

---

## MoE-Specific Measurement

Mixtral requires additional care because the MLP sublayer routes tokens to experts.

### Required MoE Outputs

For Mixtral, record:
- residual-stream geometry per layer, same as dense models,
- router logits or selected expert IDs per token if easily exposed,
- expert load per layer: fraction of tokens routed to each expert,
- router entropy per layer.

### MoE-Specific Questions

1. Does the MoE model show different redundancy depth profiles from dense 7B models?
2. Are low effective-dimension layers aligned with high or low router entropy?
3. Do layers with concentrated expert usage show more spectral concentration?
4. Does sparse expert routing preserve more feature-space novelty across depth?

### MoE Metrics

For each MoE layer:

```text
expert_load[e] = tokens_routed_to_expert_e / total_routed_tokens
router_entropy = -sum_e expert_load[e] * log(expert_load[e])
load_imbalance = max_e expert_load[e] / mean_e expert_load[e]
```

If top-2 routing is used, count both selected experts or report primary and secondary expert loads separately.

---

## Online Computation

Do not save full activation tensors.

### Stored Per-Layer State

For each model and layer, maintain:
- token count `n`,
- running mean vector `mu`,
- second moment or covariance accumulator,
- optional low-rank sketch,
- optional small activation cache for exact-SVD smoke testing.

### Full Covariance Mode

For hidden dimension up to 4096, full covariance is feasible on CPU RAM:

```text
4096 x 4096 fp32 covariance ~= 64 MB per layer
33 layers ~= 2.1 GB per model if all layer covariances are held
```

Use CPU-side accumulators to avoid GPU memory pressure.

### Sketch Mode

Use randomized sketching if full covariance becomes too slow or memory-heavy, especially for Mixtral.

Acceptable methods:
- randomized range finder,
- Frequent Directions,
- streaming low-rank covariance approximation.

If sketching is used for final results, document:
- sketch dimension,
- projection dtype,
- whether projection matrix is fixed,
- exact layers/models where sketching replaced full covariance.

### Exact-SVD Smoke Test

For GPT-2 small and one 7B/MoE model, cache a small activation matrix:

```text
5k-20k tokens x hidden_dim
```

Compare exact SVD metrics against online/sketched metrics on the same sample. This is a code sanity check, not a robustness experiment.

---

## Metrics

Let `H_l in R^{N x d}` be centered activations at layer `l`, with covariance eigenvalues:

```text
lambda_1 >= lambda_2 >= ... >= lambda_d
```

### Metric 1: Participation-Ratio Effective Dimension

```text
D_PR = (sum_i lambda_i)^2 / sum_i lambda_i^2
D_PR_norm = D_PR / d
```

Interpretation:
- high `D_PR_norm`: variance is spread over many directions,
- low `D_PR_norm`: variance is concentrated in fewer directions.

This is the primary redundancy metric.

### Metric 2: Entropy Effective Rank

```text
p_i = lambda_i / sum_j lambda_j
D_entropy = exp(-sum_i p_i log p_i)
D_entropy_norm = D_entropy / d
```

This guards against conclusions depending on a single effective-dimension definition.

### Metric 3: Spectral Concentration

Report:
- top-1 variance share,
- top-10 variance share,
- top-32 variance share,
- number of principal components needed for 90% variance,
- number of principal components needed for 95% variance,
- log-spectrum slope over ranks 10-200, adjusted for hidden dimension where needed.

### Metric 4: Feature-Subspace Novelty

For consecutive layers, compare top-k covariance eigenvectors in feature space:

```text
V_l = top-k eigenvectors of covariance at layer l
V_{l+1} = top-k eigenvectors of covariance at layer l+1
s = singular_values(V_l.T @ V_{l+1})
theta_i = arccos(clamp(s_i, -1, 1))
novelty = mean_i sin(theta_i)
```

Use:
- `k = 32` for all models,
- `k = 64` when compute permits.

Interpretation:
- low novelty: consecutive layers occupy similar dominant feature subspaces,
- high novelty: consecutive layers introduce more distinct dominant directions.

### Metric 5: Redundancy Hotspot Summary

For each model, compute:

```text
min_layer = argmin_l D_PR_norm[l]
min_value = min_l D_PR_norm[l]
mean_value = mean_l D_PR_norm[l]
hotspot_width = number of layers where D_PR_norm[l] <= min_value + 0.05
early_mid_late_region = region containing min_layer
```

Define regions:
- early: first third of layers,
- middle: second third,
- late: final third.

---

## Figures

### Figure 1: Model Suite and Measurement Protocol

Diagram showing:
- frozen model,
- fixed text sample,
- residual-stream hooks,
- online covariance,
- geometry metrics.

### Figure 2: Effective Dimension Across Depth

Line plot:
- x-axis: normalized depth `layer_index / num_layers`,
- y-axis: `D_PR_norm`,
- one line per model.

This is the main result figure.

### Figure 3: Heatmap of Redundancy

Heatmap:
- rows: models,
- columns: normalized layer bins or actual layers,
- color: `D_PR_norm`.

Use interpolation or normalized depth bins so different-depth models are visually comparable.

### Figure 4: Spectral Concentration

Either:
- cumulative explained variance curves for selected representative layers, or
- top-k variance share across depth.

Recommended layers:
- embedding/first residual state,
- early hotspot,
- middle layer,
- final layer.

### Figure 5: Feature-Subspace Novelty

Line plot:
- x-axis: transition `l -> l+1`,
- y-axis: novelty score,
- one line per model.

### Figure 6: Base vs Chat Comparison

Focused plot comparing:
- Llama-2-7B base,
- Llama-2-7B chat.

Show:
- `D_PR_norm`,
- top-32 variance share,
- novelty.

### Figure 7: Dense vs MoE Comparison

Focused plot comparing:
- Llama-2-7B base,
- Mixtral-8x7B,
- optionally Pythia-1.4B as a smaller dense reference.

Show:
- effective dimension across depth,
- router entropy/load imbalance for Mixtral on a secondary y-axis or separate panel.

---

## Tables

### Table 1: Model Metadata

Columns:
- model name,
- HF ID,
- parameter count,
- active parameters per token if MoE,
- layers,
- hidden dimension,
- attention type,
- MLP type,
- tokenizer,
- license/access notes.

### Table 2: Compute and Data Budget

Columns:
- model,
- tokens processed,
- sequence length,
- batch size,
- precision,
- hardware,
- runtime,
- peak GPU memory,
- CPU RAM estimate,
- storage written.

### Table 3: Redundancy Summary

Columns:
- model,
- mean `D_PR_norm`,
- minimum `D_PR_norm`,
- layer of minimum,
- depth region of minimum,
- mean `D_entropy_norm`,
- 90% variance component count at hotspot,
- mean novelty.

### Table 4: MoE Routing Summary

For Mixtral only:
- layer,
- router entropy,
- load imbalance,
- most-used expert,
- top expert load,
- `D_PR_norm`.

---

## Implementation Plan

### Repository Layout

```text
data_redundancy/
  configs/
    phase1_gpt2_small.yaml
    phase1_gpt2_medium.yaml
    phase1_pythia_1_4b.yaml
    phase1_llama2_7b.yaml
    phase1_llama2_7b_chat.yaml
    phase1_mixtral_8x7b.yaml
  src/
    models.py              # model loading and hook target resolution
    data.py                # fixed corpus sampling and tokenization
    hooks.py               # residual-stream hook registration
    online_stats.py        # streaming mean/covariance/sketch updates
    metrics.py             # effective dimension, spectra, novelty, hotspots
    moe.py                 # router/expert-load extraction for MoE models
    run_extract.py         # main extraction entrypoint
    run_metrics.py         # metric computation from saved stats
    plot_figures.py        # paper figures
  data/
    cache/                 # optional small activation caches
    stats/                 # saved online covariance/sketch states
    results/               # CSV/JSON metrics
    figures/               # final paper figures
  notebooks/
    01_smoke_test.ipynb
    02_main_results.ipynb
```

### Execution Steps

1. Implement GPT-2 small hook path.
2. Run GPT-2 small smoke test with 25k-50k tokens.
3. Verify metric outputs and exact-SVD smoke test.
4. Add GPT-2 medium and Pythia.
5. Add Llama base/chat.
6. Add Mixtral or smaller MoE fallback.
7. Generate all metric CSVs.
8. Generate paper figures and tables.
9. Write methods, results, limitations, and appendix.

---

## Reproducibility Record

For every run, save a machine-readable metadata file:

```yaml
model_id:
model_revision:
tokenizer_id:
tokenizer_revision:
dataset_name:
dataset_split:
dataset_revision:
raw_text_sample_file:
num_tokens:
sequence_length:
batch_size:
precision:
device:
gpu_name:
transformers_version:
torch_version:
hook_target:
activation_dtype:
covariance_dtype:
sketch_method:
sketch_dim:
```

No seed sweeps are required. If randomization is used internally for sampling or sketching, record the seed only for reproducibility of that exact run.

---

## Limitations to State in the Paper

The paper should explicitly state:

1. Measurements use one pretrained checkpoint per model.
2. Measurements use one fixed data sample per model.
3. Different tokenizers mean token-level comparisons are approximate across families.
4. No model seed sweeps are performed.
5. No dataset robustness sweep is performed.
6. No causal claims are made about why a model has a given redundancy profile.
7. MoE comparisons may reflect both architecture and training-data differences.
8. Effective dimension captures variance geometry, not semantic usefulness.

These limitations are acceptable if the paper is framed as a compute-efficient empirical characterization.

---

## Expected Results Narrative

The paper should be written around descriptive findings:

1. **Depth non-uniformity:** effective dimension is not flat across depth.
2. **Scale/family variation:** GPT-2 small, GPT-2 medium, and Pythia differ in depth profile.
3. **Base vs chat shift:** Llama base and chat may show shifted or flattened redundancy profiles.
4. **Dense vs MoE contrast:** Mixtral may show different spectral concentration and novelty, possibly related to routing entropy.
5. **Metric agreement:** participation ratio, entropy effective rank, spectral concentration, and novelty should tell a broadly coherent story, even if not identical.

If results are weak, the fallback narrative is still useful:

> Under a fixed measurement protocol, large pretrained transformers do not show a universal redundancy-collapse pattern; instead, geometry varies idiosyncratically by model family and architecture. This motivates stronger follow-up studies with controlled training seeds and datasets.

---

## Timeline

### Week 1: Pipeline and Smoke Tests

- [ ] Implement fixed data sampling.
- [ ] Implement residual-stream hooks for GPT-2.
- [ ] Implement online covariance.
- [ ] Run GPT-2 small smoke test.
- [ ] Run exact-SVD comparison on cached GPT-2 activations.

### Week 2: Dense Model Runs

- [ ] Run GPT-2 small full budget.
- [ ] Run GPT-2 medium full budget.
- [ ] Run Pythia-1.4B full budget.
- [ ] Generate preliminary curves.

### Week 3: 7B Base/Chat Runs

- [ ] Run Llama-2-7B base.
- [ ] Run Llama-2-7B chat.
- [ ] Generate base vs chat plots.
- [ ] Draft dense-model results.

### Week 4: MoE Run and Final Figures

- [ ] Run Mixtral or MoE fallback.
- [ ] Extract router/load metrics.
- [ ] Generate dense vs MoE plots.
- [ ] Produce final tables.

### Week 5: Paper Draft

- [ ] Write methods.
- [ ] Write results.
- [ ] Write limitations.
- [ ] Prepare appendix with model metadata and compute table.

---

## Final Deliverables

- Metric CSVs for all models.
- Per-model metadata YAML files.
- Paper figures 1-7.
- Tables 1-4.
- Methods section draft.
- Results section draft.
- Limitations section draft.
- Appendix compute and reproducibility notes.

