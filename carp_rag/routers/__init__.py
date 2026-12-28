"""Stage-I query-type classification and Stage-II unified utility routing."""

from carp_rag.routers.dense_track import run_dense_71d_track
from carp_rag.routers.stage1 import (
    CANONICAL_BLOCKS,
    fit_lgbm_early_stop,
    run_stage1_suite,
    train_val_tune_lgbm,
)
from carp_rag.routers.stage2 import run_stage2_suite
from carp_rag.routers.utility import (
    calibrate_nested_target_savings,
    calibrate_nested_target_savings_multi,
    fit_hybrid_regressor_pair,
    fit_predict_oof_decoupled,
    fit_predict_oof_param_conditioned,
    recombine_asymmetric_cost_frozen,
)

__all__ = [
    "CANONICAL_BLOCKS",
    "calibrate_nested_target_savings",
    "calibrate_nested_target_savings_multi",
    "fit_hybrid_regressor_pair",
    "fit_lgbm_early_stop",
    "fit_predict_oof_decoupled",
    "fit_predict_oof_param_conditioned",
    "recombine_asymmetric_cost_frozen",
    "run_dense_71d_track",
    "run_stage1_suite",
    "run_stage2_suite",
    "train_val_tune_lgbm",
]
