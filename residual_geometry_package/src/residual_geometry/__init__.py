from residual_geometry.api import analyze_model
from residual_geometry.metrics import metric_from_eigenvalues, subspace_novelty
from residual_geometry.online import RunningCovariance
from residual_geometry.results import AnalysisResults

__all__ = [
    "AnalysisResults",
    "RunningCovariance",
    "analyze_model",
    "metric_from_eigenvalues",
    "subspace_novelty",
]
