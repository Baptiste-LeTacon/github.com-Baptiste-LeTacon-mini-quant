"""Machine learning signals, with the timing rules that keep them honest."""

from mini_quant.ml.dataset import Panel, feature_frames, make_panel
from mini_quant.ml.evaluation import (
    LeakageReport,
    cross_validated_ic,
    leakage_report,
    permutation_importance,
    rank_ic,
)
from mini_quant.ml.models import RidgeRegression, gradient_boosting
from mini_quant.ml.walk_forward import WalkForwardPrediction, walk_forward_predict

__all__ = [
    "LeakageReport",
    "Panel",
    "RidgeRegression",
    "WalkForwardPrediction",
    "cross_validated_ic",
    "feature_frames",
    "gradient_boosting",
    "leakage_report",
    "make_panel",
    "permutation_importance",
    "rank_ic",
    "walk_forward_predict",
]
