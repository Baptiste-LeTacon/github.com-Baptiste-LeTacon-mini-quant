"""Statistical validation: is a backtest skill, or luck after many tries?"""

from mini_quant.validation.bootstrap import (
    BootstrapCI,
    RealityCheckResult,
    SPAResult,
    bootstrap_ci,
    optimal_block_length,
    reality_check,
    spa_test,
    stationary_bootstrap_indices,
)
from mini_quant.validation.cross_validation import (
    CombinatorialPurgedCV,
    PurgedKFold,
    label_end_positions,
)
from mini_quant.validation.multiple_testing import (
    benjamini_hochberg,
    bonferroni,
    haircut_sharpe,
    holm,
)
from mini_quant.validation.pbo import PBOResult, probability_of_backtest_overfitting
from mini_quant.validation.sharpe_stats import (
    DeflatedSharpeResult,
    SharpeMoments,
    deflate_best_trial,
    deflated_sharpe_ratio,
    effective_number_of_trials,
    expected_max_sharpe,
    minimum_track_record_length,
    per_period_sharpe,
    probabilistic_sharpe_ratio,
    sharpe_moments,
    sharpe_standard_error,
    smallest_detectable_sharpe,
)

__all__ = [
    "BootstrapCI",
    "CombinatorialPurgedCV",
    "DeflatedSharpeResult",
    "PBOResult",
    "PurgedKFold",
    "RealityCheckResult",
    "SPAResult",
    "SharpeMoments",
    "benjamini_hochberg",
    "bonferroni",
    "bootstrap_ci",
    "deflate_best_trial",
    "deflated_sharpe_ratio",
    "effective_number_of_trials",
    "expected_max_sharpe",
    "haircut_sharpe",
    "holm",
    "label_end_positions",
    "minimum_track_record_length",
    "optimal_block_length",
    "per_period_sharpe",
    "probabilistic_sharpe_ratio",
    "probability_of_backtest_overfitting",
    "reality_check",
    "sharpe_moments",
    "sharpe_standard_error",
    "smallest_detectable_sharpe",
    "spa_test",
    "stationary_bootstrap_indices",
]
