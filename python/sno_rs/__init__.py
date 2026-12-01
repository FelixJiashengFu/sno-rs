"""sno-rs: Upgraded Symplectic Neural Operators with Rust/PyO3 acceleration."""

from sno_rs._core import RustSNOEngine, __version__
from sno_rs.evaluate import evaluate_models_rollout, format_evaluation_summary
from sno_rs.models import (
    CNO1d,
    DeepONet1d,
    FNO1d,
    GNO1d,
    NonSymplecticShearFNO1d,
    SelfAdjointLinearFNO1d,
    SymplecticFNO1d,
    count_real_parameters,
    match_width_for_real_params,
)
from sno_rs.pde import (
    PdeConfig,
    calculate_energy,
    generate_dataset,
    generate_dataset_scipy,
    grid_dx,
    maxwell_eb_from_ae,
    random_initial_condition,
    rollout_pde,
    step_pde,
    step_pde_scipy,
    x_grid,
)
from sno_rs.train import TrainConfig, generate_and_train, select_device, train_model
from sno_rs.verify import (
    SelfAdjointReport,
    SymplecticReport,
    check_self_adjoint,
    check_symplecticity,
)

__all__ = [
    "__version__",
    "RustSNOEngine",
    "SelfAdjointLinearFNO1d",
    "SymplecticFNO1d",
    "FNO1d",
    "NonSymplecticShearFNO1d",
    "CNO1d",
    "GNO1d",
    "DeepONet1d",
    "count_real_parameters",
    "match_width_for_real_params",
    "PdeConfig",
    "x_grid",
    "grid_dx",
    "random_initial_condition",
    "generate_dataset",
    "generate_dataset_scipy",
    "step_pde",
    "step_pde_scipy",
    "rollout_pde",
    "calculate_energy",
    "maxwell_eb_from_ae",
    "TrainConfig",
    "select_device",
    "train_model",
    "generate_and_train",
    "evaluate_models_rollout",
    "format_evaluation_summary",
    "SelfAdjointReport",
    "SymplecticReport",
    "check_self_adjoint",
    "check_symplecticity",
]
