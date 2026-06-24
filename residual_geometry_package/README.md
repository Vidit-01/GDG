# residual-geometry

`residual-geometry` is a small Python package for reproducible residual-stream covariance analysis in transformer language models. It extracts layerwise residual activations with PyTorch hooks, accumulates streaming covariance statistics, computes spectral geometry metrics, and writes a machine-readable artifact bundle.

The package is intentionally isolated from the paper scripts in the parent repository. It does not import from `../src`, does not write into `../data`, and does not depend on any LaTeX or paper-generation files.

## Install

From this directory:

```bash
python -m pip install -e ".[dev]"
```

For HuggingFace model loading and dataset examples:

```bash
python -m pip install -e ".[dev,hf]"
```

## Quick API

```python
from residual_geometry import analyze_model

results = analyze_model(
    model_name=model,
    dataloader=dataloader,
    max_tokens=100_000,
    metrics="default",
    save_mode="json",
    save_dir="runs/my_model",
)

print(results.metrics.head())
print(results.metadata)
```

`model_name` may be either:

- a loaded `torch.nn.Module`, or
- a HuggingFace model id string, if `transformers` is installed.

For large models, prefer passing a preloaded model so you control dtype, device placement, and `device_map`.

## Metrics

The default metrics are:

- participation-ratio effective dimension, `d_pr`,
- normalized participation-ratio effective dimension, `d_pr_norm`,
- entropy effective rank, `d_entropy`,
- normalized entropy effective rank, `d_entropy_norm`,
- stable rank,
- top-1, top-10, and top-32 variance shares,
- `k90` and `k95`,
- log-spectrum slope over ranks 10-200 when possible,
- feature-subspace novelty between consecutive layers.

The near-rank-1 criterion used by the paper can be computed from the output as:

```python
near_rank1 = (results.metrics["top1_share"] >= 0.99) & (results.metrics["k90"] <= 1)
```

## Reproducibility Bundle

Use `save_mode="bundle"`, `"csv"`, or `"json"`.

```python
results = analyze_model(
    model_name=model,
    dataloader=dataloader,
    max_tokens=50_000,
    save_mode="bundle",
    save_dir="runs/qwen2_5_7b",
)
```

The bundle contains:

```text
metrics.csv
novelty.csv
router.csv                  # only for MoE/router outputs
diagnostics/*.csv           # optional diagnostics
eigenvalues.npz
metadata.json
```

The metadata records model id, token budget, observed tokens, number of layers, hook point, dtype hints, device, package versions, and run time.

## Examples

Tiny in-memory example with no HuggingFace dependency:

```bash
python examples/tiny_in_memory.py
```

HuggingFace GPT-2 example:

```bash
python examples/minimal_hf_gpt2.py
```

## Tests

Run unit tests:

```bash
python -m pytest
```

Run the package smoke test:

```bash
python -m residual_geometry.smoke --out-dir .tmp/smoke
```

or, after installation:

```bash
residual-geometry-smoke --out-dir .tmp/smoke
```

## Design Boundary

This package owns the reusable measurement protocol. It deliberately does not own:

- paper prose,
- LaTeX generation,
- hard-coded paper tables,
- existing result files under the parent repository's `data/`.

That keeps the package reproducible and reusable while the paper remains a separate consumer of its artifacts.
