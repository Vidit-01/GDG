# RMSNorm as a Geometric Corrective

## Working Title

**RMSNorm as a Geometric Corrective: MLP-Injected Residual Anisotropy in Large Language Models**

## Core Idea

This paper studies a specific geometric cycle in modern pretrained transformer language models:

1. the raw pre-normalization residual stream develops a stable dominant direction,
2. MLP blocks re-inject that direction into the residual stream,
3. RMSNorm suppresses the direction before sublayer computation,
4. normalized sublayer inputs remain high-dimensional even when the raw residual stream appears near rank-1.

The paper is no longer best framed as a broad atlas of representational redundancy. The stronger story is about normalization as an active geometric corrective in RMSNorm-based architectures such as Qwen and Mixtral.

## Central Research Question

> Does RMSNorm serve a load-bearing geometric role by removing an MLP-injected dominant residual direction in modern large language models?

## Main Claim

Qwen2.5 and Mixtral develop a stable dominant direction in the raw pre-RMSNorm residual stream across substantial depth regions. This direction is introduced or amplified at MLP/block outputs, persists across layers, and creates near rank-1 raw residual covariance. However, token-wise normalization and sublayer RMSNorm views restore high-dimensional geometry, suggesting that the apparent rank collapse is a raw-residual common-mode phenomenon rather than collapse of the model's normalized computational space.

## Stronger Claim Under Test

The stronger Frame B claim is:

> RMSNorm is not merely a training stabilizer in these architectures. It repeatedly compresses a dominant MLP-injected residual direction before sublayer computation, making it geometrically load-bearing for preserving high-dimensional internal computation.

This stronger claim requires one more diagnostic layer beyond the current evidence: the RMSNorm-cycle test and W_down alignment test.

## Evidence Already Supporting The Frame

Current artifacts support the following:

- Qwen2.5-7B, Qwen2.5-14B, and Mixtral show layers where the raw residual stream has `D_PR` near 1 and top-1 variance share near 1.
- GPT-2 and Pythia do not show the same sustained near rank-1 regime under the same protocol.
- Token-wise L2/RMS normalization removes the apparent rank collapse and restores much higher effective dimension.
- Normalized sublayer inputs are high-dimensional at layers where raw residual inputs are nearly rank-1.
- Block localization points to MLP/block outputs rather than attention outputs as the onset site.
- The raw top principal component is extremely stable across middle layers in Qwen and Mixtral.
- Qwen base and instruct models are nearly identical geometrically, so instruction tuning is not the primary driver.
- Mixtral router entropy/load imbalance does not explain the residual-stream collapse.

## Missing Tests

### Test 1: RMSNorm Directional Compression

For each selected layer, compute:

```text
v = top PC of raw residual input h_in
var_raw_v = Var(h_in @ v)
var_norm_v = Var(RMSNorm(h_in) @ v)
compression_v = var_norm_v / var_raw_v
```

Compare this compression ratio against the same ratio for random directions.

Interpretation:

- If `compression_v` is much smaller than random-direction compression, RMSNorm is specifically suppressing the dominant residual direction.
- If compression is uniform across directions, RMSNorm still restores dimensionality, but the "geometric corrective" claim should be phrased more cautiously.

### Test 2: Sublayer Cycle Decomposition

For each selected layer, decompose variance along the raw input top PC at:

```text
h_in
h_norm
attn_out
post_attn_norm
mlp_out
h_res / block_output
```

Expected Frame B pattern:

- `h_in`: the dominant direction explains most raw residual variance.
- `h_norm`: the dominant direction's variance share drops sharply.
- `attn_out`: attention does not primarily inject the dominant direction.
- `post_attn_norm`: normalized post-attention space remains high-dimensional.
- `mlp_out`: the dominant direction returns strongly.
- `block_output`: residual addition restores the raw dominant direction.

### Test 3: W_down Output-Direction Alignment

For each selected MLP, estimate the top left singular vector of `down_proj.weight` and compare it to the raw residual top PC.

Interpretation:

- High alignment suggests a weight-space mechanism: the MLP output matrix itself has a dominant output direction aligned with the raw residual spike.
- Low alignment suggests an input-dependent mechanism: the MLP produces the direction because normalized inputs activate a shared pattern, not because `W_down` is nearly rank-1 in that direction.

## Claim Boundaries

The current evidence supports:

- a raw pre-normalization residual anisotropy claim,
- a normalization-removes-the-collapse claim,
- an MLP-associated injection/localization claim,
- an architecture-family contrast claim.

The current evidence does not yet prove:

- that removing RMSNorm would break the model,
- that the dominant direction is functionally necessary or irrelevant,
- that MLP weights alone cause the effect,
- that the phenomenon is universal across datasets, sequence lengths, or model families.

Use careful language:

- "we observe,"
- "is consistent with,"
- "suggests,"
- "under this measurement protocol,"
- "geometrically suppresses/compresses."

Avoid until causal evidence exists:

- "proves RMSNorm is necessary,"
- "RMSNorm's purpose is,"
- "the model would fail without this,"
- "MLP weights cause the direction."

## Paper Shape

### Introduction

Transformers use normalization for optimization stability, but our measurements show an additional geometric role in RMSNorm-based LLMs: suppressing a stable MLP-injected common direction in the raw residual stream.

### Related Work

Position against:

- representation anisotropy in contextual embeddings,
- transformer rank collapse,
- residual-stream geometry,
- MLP key-value and memory interpretations,
- normalization and signal propagation,
- layer redundancy and pruning.

The gap is sublayer-level measurement of the raw residual, normalized views, MLP outputs, and the repeated corrective cycle.

### Methods

Measure frozen pretrained models only. Use fixed text samples, residual-stream hooks, normalized sublayer hooks, MLP/attention output hooks, covariance spectra, top-PC stability, directional compression, and W_down alignment.

Main model groups:

- Qwen2.5 base/instruct as the primary RMSNorm dense family,
- Mixtral as the MoE RMSNorm family,
- GPT-2 and Pythia as contrast models.

### Results

1. **Raw residual near rank-1 regimes appear in Qwen/Mixtral but not GPT-2/Pythia.**
2. **The dominant direction is stable across depth and unchanged by instruction tuning.**
3. **Normalization removes the apparent collapse; normalized computation remains high-dimensional.**
4. **The dominant direction appears at MLP/block outputs, not attention outputs.**
5. **RMSNorm-cycle diagnostics test whether the corrective role is direction-specific.**
6. **W_down alignment distinguishes weight-space from input-space mechanisms.**

### Discussion

The paper should argue that pre-normalization residual geometry can be misleading if read as the model's computational geometry. In RMSNorm architectures, the raw residual stream may carry a large common-mode direction that is repeatedly corrected before computation. This matters for interpretability, pruning, residual-stream interventions, and any analysis that compares pre-norm and post-norm activations.

## Success Criteria

### Minimum Paper

- Establish near rank-1 raw residual regimes in Qwen/Mixtral.
- Show normalization removes the collapse.
- Localize onset to MLP/block outputs.
- Show GPT-2/Pythia do not have the same sustained regime.
- Frame claims as empirical geometry, not causal necessity.

### Strong Paper

- Show RMSNorm compresses the raw top-PC direction more than random directions.
- Show the repeated cycle: raw dominance -> RMSNorm suppression -> MLP reinjection -> raw dominance.
- Determine whether W_down's top output direction aligns with the raw residual top PC.
- Add a small causal top-PC ablation on loss/logit KL after the mechanism is pinned down.

### If Results Complicate The Frame

If RMSNorm compression is not direction-specific, revise the claim:

> RMSNorm restores high-dimensional normalized geometry despite raw residual anisotropy, but it does not specifically target the dominant direction beyond token-wise rescaling.

If W_down alignment is low, revise the mechanism:

> The MLP-injected direction is input-dependent rather than a simple low-rank output-weight property.

## Immediate Next Commands

Run the RMSNorm-cycle diagnostic first:

```bash
python src/diagnose_rmsnorm_cycle.py \
  --model-key qwen2_5_14b_instruct \
  --tokens 20000 \
  --seq-len 1024 \
  --batch-size 1 \
  --sample-limit 4096 \
  --layers 4,5,10,20 \
  --metric-device cuda
```

Then run the strongest contrasts:

```bash
python src/diagnose_rmsnorm_cycle.py --model-key qwen2_5_14b --tokens 20000 --seq-len 1024 --batch-size 1 --sample-limit 4096 --layers 4,5,10,20 --metric-device cuda
python src/diagnose_rmsnorm_cycle.py --model-key mixtral_8x7b --tokens 12000 --seq-len 1024 --batch-size 1 --sample-limit 4096 --layers 1,2,5,10 --metric-device cuda
python src/diagnose_rmsnorm_cycle.py --model-key pythia_1_4b --tokens 20000 --seq-len 1024 --batch-size 1 --sample-limit 4096 --layers 3,4,5,10 --metric-device cuda
```

The script writes:

- `data/diagnostics/rmsnorm_cycle/<model>/rmsnorm_cycle_stage_variance.csv`
- `data/diagnostics/rmsnorm_cycle/<model>/rmsnorm_directional_compression.csv`
- `data/diagnostics/rmsnorm_cycle/<model>/w_down_alignment.csv`
- per-layer cycle plots and summary plots.
