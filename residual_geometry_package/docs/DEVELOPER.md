# Developer Guide

This document is for contributors who want to understand or extend `representation-geometry`. It describes the current implementation, the architecture implied by `VISION.md`, and the exact places to modify when adding hook types, metrics, diagnostics, or output formats.

## Project Intent

`representation-geometry` is measurement infrastructure. It should compute quantitative properties of internal transformer representations without embedding paper-specific conclusions. The package should remain usable by downstream research projects that want to compare models, checkpoints, datasets, hook locations, or metric families.

The current implementation is intentionally small, but it already follows the four-layer architecture in `VISION.md`:

1. Activation collection: `hooks.py` and the collection loop in `api.py`.
2. Statistical backends: `online.py`.
3. Metrics and diagnostics: `metrics.py`, `diagnostics.py`, `moe.py`.
4. Outputs: `results.py`.

`api.py` is the orchestration layer that wires those pieces together.

## Package Layout

```text
src/representation_geometry/
  __init__.py       Public exports.
  api.py            Main analyze_model entrypoint and run orchestration.
  hooks.py          Hook target resolution, hook registration, tensor/device helpers.
  online.py         Streaming covariance accumulator.
  metrics.py        Spectrum, sample-SVD, novelty, CKA, and cosine metrics.
  diagnostics.py    Optional diagnostic tables, currently normalization ablation.
  moe.py            MoE/router load statistics from router logits.
  results.py        AnalysisResults container and artifact serialization.
  smoke.py          TinyTransformer, synthetic batches, smoke CLI.

examples/
  tiny_in_memory.py Minimal no-HF example.
  minimal_hf_gpt2.py Hugging Face GPT-2 example.
  hf_tiny_random_gpt2.py Small direct Hugging Face usage example.

tests/
  test_api_smoke.py API, save modes, hook points, metadata, metric subsets.
  test_online.py RunningCovariance tests.
  test_metrics.py Metric formula tests.
  test_diagnostics.py Diagnostic transform tests.
```

## Public API

The main public entrypoint is:

```python
from representation_geometry import analyze_model
```

The public exports in `__init__.py` are:

- `analyze_model`
- `AnalysisResults`
- `RunningCovariance`
- `metric_from_eigenvalues`
- `subspace_novelty`

Keep this public surface small unless there is a clear reusable abstraction. Most contributors should add implementation functions in the relevant module first, then export only stable pieces.

## Execution Flow

`analyze_model` in `api.py` runs the full pipeline:

1. Validate `dataloader`.
2. Normalize the requested metric families with `_normalize_metrics`.
3. Validate diagnostic names.
4. Resolve the model with `_resolve_model`.
5. Set eval mode.
6. Choose input device with `get_input_device`, unless `device` is supplied.
7. Resolve hook targets with `resolve_hook_targets`.
8. Create `ResidualStatsStore`.
9. Register hooks with `register_activation_hooks`.
10. Iterate over dataloader under `torch.no_grad()`.
11. Move batch tensors to the input device with `move_to_device`.
12. Call the model through `_call_model`.
13. Optionally update router stats from model outputs.
14. Remove hook handles in a `finally` block.
15. Compute metrics from collected `RunningCovariance` objects.
16. Compute requested diagnostics.
17. Assemble metadata.
18. Build `AnalysisResults`.
19. Save artifacts if `save_mode` is not `None`.

Important behavior: `max_tokens` stops before starting a new batch once the budget has been reached. It does not truncate the final batch, so `metadata["tokens_observed"]` may be greater than `max_tokens`.

## Model Resolution

`_resolve_model` accepts three calling styles:

```python
analyze_model(model_name="hf-model-id", dataloader=dataloader)
analyze_model(model_name=loaded_torch_model, dataloader=dataloader)
analyze_model(model=loaded_torch_model, model_name="optional-label", dataloader=dataloader)
```

If `model_name` is a string, the package imports `transformers.AutoModelForCausalLM` and calls `from_pretrained`. Extra Hugging Face options can be passed through `model_kwargs`, and `trust_remote_code` is forwarded explicitly.

If the model is already loaded, `_infer_model_id` prefers `model.name_or_path`, then `model.config._name_or_path`, then the class name. This keeps Hugging Face metadata stable even when users pass the model object directly.

## Activation Collection

Activation collection lives in `hooks.py`.

### HookTarget

`HookTarget` is a small dataclass:

```python
HookTarget(layer: int, module: torch.nn.Module, name: str)
```

The `layer` field is the integer key used in `ResidualStatsStore.stats` and the output tables. The `name` field is written to metadata as a human-readable hook target.

### Hook Point Resolution

`resolve_hook_targets(model, hook_point, layers)` supports:

- `residual_input`
- `residual_output`
- `module_input:<module_path>`
- `module_output:<module_path>`

For residual hooks, `get_transformer_blocks` searches common block containers in this order:

1. `model.transformer.h`
2. `model.model.layers`
3. `model.gpt_neox.layers`
4. `model.decoder.layers`
5. `model.layers`
6. `model.blocks`
7. `model.h`

For named module hooks, the module path must exist in `dict(model.named_modules())`. Named module hooks currently return a single target with `layer=0`; they reject explicit `layers` because there is no general mapping from arbitrary module paths to layer ids yet.

### Hook Registration

`register_activation_hooks` chooses hook type from `hook_point`:

- input capture uses `register_forward_pre_hook`,
- output capture uses `register_forward_hook`.

Both hook types pass their captured value to `ResidualStatsStore.update`. The helper `first_tensor` recursively finds the first tensor inside tensors, mappings, tuples, or lists. This lets hooks tolerate common Hugging Face block output structures, but it also means only the first tensor in a nested output is measured.

## Streaming Backend

`RunningCovariance` in `online.py` stores:

- `n`: number of observed vectors,
- `mean`: streaming mean on CPU,
- `m2`: covariance numerator on CPU,
- `_sample_chunks`: bounded activation sample for sample metrics and diagnostics,
- `_sample_n`: count of sampled rows.

The update uses the parallel form of Welford's algorithm. Input tensors are detached, reshaped to `(-1, dim)`, moved to CPU, and cast to the configured dtype, default `torch.float32`.

This is streaming over token vectors, not streaming over feature dimension. Dense covariance memory is `O(hidden_dim^2)`, so large hidden dimensions can still be expensive.

## Metric Pipeline

`compute_metrics_from_stats` in `metrics.py` consumes `dict[int, RunningCovariance]` and returns:

```python
metrics_df, novelty_df, eigenvalues = compute_metrics_from_stats(...)
```

For each collected layer it:

1. Calls `stat.covariance()`.
2. Uses `torch.linalg.eigh`.
3. Sorts eigenvalues and eigenvectors descending.
4. Stores eigenvalues under keys like `layer_00`.
5. Adds base columns:
   - `model_key`
   - `model_label`
   - `layer`
   - `num_layers`
   - `layer_norm_depth`
   - `tokens_observed`
   - `hidden_dim`
6. Adds requested metric families.

### Spectrum Family

Enabled by `metrics="default"` or `metrics=["spectrum"]`.

Implemented in `metric_from_eigenvalues`:

- `d_pr`
- `d_pr_norm`
- `d_entropy`
- `d_entropy_norm`
- `stable_rank`
- `top1_share`
- `top10_share`
- `top32_share`
- `k90`
- `k95`
- `log_spectrum_slope_10_200`

### Sample Family

Enabled by `metrics="default"` or `metrics=["sample"]`.

Implemented in `sample_svd_metrics` from `stat.sample()`:

- `sv_effective_rank`
- `sv_stable_rank`
- `sv_participation_ratio`
- `cos_sim_mean`
- `cos_sim_std`
- `ve_4`
- `ve_8`
- `ve_16`
- `ve_32`

### Novelty Family

Enabled by `metrics="default"` or `metrics=["novelty"]`.

Computed between consecutive collected layer ids:

- `feature_subspace_novelty`: uses top covariance eigenvectors and `subspace_novelty`.
- `linear_cka`: uses bounded activation samples.
- `layer_cosine_sim`: mean tokenwise cosine similarity over aligned sampled rows.

If a run collects only one layer or uses only `metrics=["spectrum"]`, `results.novelty` is empty.

## Diagnostics

Diagnostics are optional and registered in `diagnostics.py`:

```python
diagnostics=["normalization_ablation"]
```

`normalization_ablation_metrics` in `diagnostics.py` uses the bounded activation sample from each layer. It computes spectrum metrics after the following transforms:

- `raw`
- `token_l2`
- `token_rms`
- `feature_standardized`

The registry is:

```python
DIAGNOSTIC_REGISTRY = {
    "normalization_ablation": normalization_ablation_metrics,
}
```

Adding a diagnostic currently requires:

1. Implementing the diagnostic table function in `diagnostics.py` or a new module.
2. Adding it to `DIAGNOSTIC_REGISTRY`.
3. Calling it through the existing API diagnostic loop.
4. Adding tests for the transform/table behavior and API wiring.

The current registry is intentionally small; it is a first step toward the plugin-like metric and diagnostic system implied by the vision.

## Router Statistics

`MoERouterStats` in `moe.py` is activated when:

1. `output_router_logits` is not `False`,
2. the model config has `num_local_experts` or `num_experts`,
3. model outputs expose `router_logits`.

The API asks the model for `output_router_logits=True` when router stats are available. If the model forward does not accept that argument, `_call_model` falls back through less specific calls.

Router metrics include:

- `router_entropy`
- `router_entropy_norm`
- `load_imbalance`
- `most_used_expert`
- `top_expert_load`
- `routed_assignments`

The current router layer count is tied to the number of hook targets, so contributors should revisit this before claiming robust MoE support across architectures.

## Results and Serialization

`AnalysisResults` in `results.py` is the returned object:

```python
AnalysisResults(
    metrics: pd.DataFrame,
    novelty: pd.DataFrame,
    router: pd.DataFrame,
    diagnostics: dict[str, pd.DataFrame],
    eigenvalues: dict[str, np.ndarray],
    metadata: dict[str, Any],
    artifact_dir: Path | None,
)
```

`AnalysisResults.save(save_dir, save_mode)` supports:

- `bundle`
- `csv`
- `json`

Current behavior:

- `bundle` and `csv` write `metrics.csv`, `novelty.csv`, and optional `router.csv`.
- `json` writes `metrics.json`, `novelty.json`, and optional `router.json`.
- Diagnostics are written as JSON only in JSON mode; otherwise CSV.
- `eigenvalues.npz` is written whenever eigenvalues are available.
- `metadata.json` is always written for any save mode.
- `artifact_dir` is set to the resolved output path after saving.

`to_dict()` returns in-memory records for metrics, novelty, router, diagnostics, and metadata. It does not include eigenvalues.

## Metadata Contract

`api.py` currently writes these metadata fields:

- `artifact_schema_version`
- `model_id`
- `model_class`
- `max_tokens`
- `tokens_observed`
- `batches_observed`
- `num_blocks`
- `layers`
- `hook_point`
- `hook_targets`
- `sample_limit`
- `novelty_k`
- `metrics`
- `diagnostics`
- `input_device`
- `runtime_sec`
- `save_mode`
- `run_name`
- `tokenizer`
- `dataset`
- `model_config`
- `software`
- optional `run_metadata`

`AnalysisResults.save` adds `artifact_dir` to the serialized metadata file. It does not mutate `results.metadata` with that field.

## Adding A Metric

For a metric computed from covariance eigenvalues:

1. Add the formula to `metric_from_eigenvalues` in `metrics.py`.
2. Add or update tests in `tests/test_metrics.py`.
3. Document the output column in README.

For a metric computed from activation samples:

1. Add the formula to `sample_svd_metrics` or create a focused helper.
2. Decide whether it belongs to the `sample` family or a new family.
3. Update `_normalize_metrics` in `api.py` if adding a new family.
4. Thread an `include_<family>_metrics` flag into `compute_metrics_from_stats`.
5. Add API tests that verify the metric family can be included/excluded.

For a between-layer metric:

1. Add the helper in `metrics.py`.
2. Add the column in the novelty row assembly.
3. Test the helper directly and through `analyze_model`.

## Adding A Hook Type

Most hook changes belong in `hooks.py`.

Recommended steps:

1. Extend `resolve_hook_targets` to parse the new `hook_point` syntax.
2. Return concrete `HookTarget` objects plus metadata.
3. Extend `register_activation_hooks` only if the new hook requires different PyTorch hook mechanics.
4. Add API tests in `tests/test_api_smoke.py`.
5. Update README and this guide.

Keep hook syntax explicit. Avoid hidden conventions that make saved metadata hard to reproduce.

## Adding A Save Format

Save formats belong in `AnalysisResults.save`.

Recommended steps:

1. Add the mode string to the validation set.
2. Write all relevant tables and metadata.
3. Preserve the existing meaning of `bundle`, `csv`, and `json`.
4. Add tests that inspect actual files.
5. Update README output documentation.

## Testing And Validation

Run the default tests:

```bash
python -m pytest -q
```

Run the smoke module:

```bash
python -m representation_geometry.smoke --out-dir .tmp/smoke
```

Run the direct Hugging Face usage script when HF dependencies and network/cache access are available:

```bash
python examples/hf_tiny_random_gpt2.py
```

Before publishing package changes, also check editable installation:

```bash
python -m pip install -e ".[dev,hf]"
representation-geometry-smoke --out-dir .tmp/smoke_installed
```

Run linting and packaging checks:

```bash
python -m ruff check .
python -m build
```

GitHub Actions CI is configured in `.github/workflows/ci.yml` to run linting, tests, the smoke module, and package build on Python 3.10, 3.11, and 3.12.

Clean generated `.tmp`, `.pytest_cache`, and `__pycache__` artifacts before packaging or committing.

## Current Gaps Against The Vision

The vision is intentionally larger than the current implementation. Do not overclaim these areas:

- No distributed collection.
- No covariance sketching or randomized eigensolvers.
- No registry system for metrics; diagnostics have a small internal registry.
- No plotting or dashboard layer.
- No encoder-specific or multimodal-specific API.
- No causal intervention or activation patching API.
- No cross-checkpoint orchestration helper.
- No formal dataset/tokenizer object tracking beyond metadata labels supplied by the caller.
- Dense CPU covariance can be expensive for very wide hidden states.

These are good future directions, but they are not implemented yet.

## Contribution Style

Keep changes aligned with the package boundary:

- Prefer reusable measurement APIs over paper-specific helpers.
- Keep interpretation out of the package.
- Make metadata sufficient to reproduce a run.
- Keep metrics independently testable.
- Make hook targets explicit and serializable.
- Preserve the simple top-level `from representation_geometry import analyze_model` workflow.

When in doubt, update tests and documentation in the same change as the implementation. This package should be easy for researchers to trust without reading every source file.
