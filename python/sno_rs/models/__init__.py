"""Neural operator architectures and fair parameter-matched baselines."""

from sno_rs.models.baselines import (
    CNO1d,
    DeepONet1d,
    FNO1d,
    GNO1d,
    NonSymplecticShearFNO1d,
    count_real_parameters,
    match_width_for_real_params,
)
from sno_rs.models.safno import SelfAdjointLinearFNO1d
from sno_rs.models.sno import SymplecticFNO1d
from sno_rs.models.u1_sno import U1EquivariantSNO1d

__all__ = [
    "SelfAdjointLinearFNO1d",
    "SymplecticFNO1d",
    "U1EquivariantSNO1d",
    "FNO1d",
    "NonSymplecticShearFNO1d",
    "CNO1d",
    "GNO1d",
    "DeepONet1d",
    "count_real_parameters",
    "match_width_for_real_params",
]
