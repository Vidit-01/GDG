from __future__ import annotations

from pathlib import Path

import pandas as pd

from residual_geometry import analyze_model
from residual_geometry.smoke import TinyTransformer, make_batches


def test_analyze_model_tiny_transformer_json_save(tmp_path: Path) -> None:
    model = TinyTransformer(num_layers=2)
    results = analyze_model(
        model_name=model,
        dataloader=make_batches(num_batches=3, batch_size=2, seq_len=4),
        max_tokens=24,
        metrics=[],
        diagnostics=["normalization_ablation"],
        save_mode="json",
        save_dir=tmp_path,
    )

    assert not results.metrics.empty
    assert set(results.metrics["layer"]) == {0, 1}
    assert "normalization_ablation" in results.diagnostics
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "novelty.json").exists()
    assert (tmp_path / "diagnostics" / "normalization_ablation.json").exists()
    assert (tmp_path / "metadata.json").exists()
    assert (tmp_path / "eigenvalues.npz").exists()


def test_analyze_model_tiny_transformer_bundle_save(tmp_path: Path) -> None:
    model = TinyTransformer(num_layers=3)
    results = analyze_model(
        model_name=model,
        dataloader=make_batches(num_batches=2, batch_size=2, seq_len=5),
        max_tokens=20,
        save_mode="bundle",
        save_dir=tmp_path,
    )

    metrics = pd.read_csv(tmp_path / "metrics.csv")
    novelty = pd.read_csv(tmp_path / "novelty.csv")
    assert results.artifact_dir == tmp_path.resolve()
    assert len(metrics) == 3
    assert len(novelty) == 2
    assert {"d_pr_norm", "top1_share", "k90"}.issubset(metrics.columns)
