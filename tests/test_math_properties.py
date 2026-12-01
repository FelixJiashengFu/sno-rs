"""Tests for self-adjointness, indefiniteness, symplecticity, and real parameter counting."""

import numpy as np
import torch

from sno_rs.models import (
    FNO1d,
    NonSymplecticShearFNO1d,
    SelfAdjointLinearFNO1d,
    SymplecticFNO1d,
    count_real_parameters,
)
from sno_rs.verify import check_self_adjoint, check_symplecticity


def test_safno_self_adjoint_even_and_odd_both_boundaries():
    torch.manual_seed(0)
    for boundary in ("dirichlet", "periodic"):
        for n_layers in (3, 4):
            op = SelfAdjointLinearFNO1d(
                modes=10, width=8, n_layers=n_layers, in_channels=1, boundary=boundary
            )
            rep64 = check_self_adjoint(op, nx=24, boundary=boundary, dtype=torch.float64)
            rep32 = check_self_adjoint(op, nx=24, boundary=boundary, dtype=torch.float32)
            assert rep64.relative_asymmetry < 1e-13, f"{boundary} L={n_layers}: {rep64}"
            assert rep32.relative_asymmetry < 1e-5, f"{boundary} L={n_layers}: {rep32}"

            if boundary == "dirichlet":
                x = torch.randn(2, 1, 24)
                y = op(x)
                assert torch.all(y[..., 0] == 0.0)
                assert torch.all(y[..., -1] == 0.0)


def test_odd_layer_safno_breaks_psd_restriction():
    # Even layer count (4) must be PSD (all eigenvalues >= 0)
    torch.manual_seed(123)
    op_even = SelfAdjointLinearFNO1d(
        modes=12, width=8, n_layers=4, in_channels=1, boundary="dirichlet"
    )
    rep_even = check_self_adjoint(op_even, nx=20, boundary="dirichlet", dtype=torch.float64)
    assert rep_even.is_psd
    assert rep_even.min_eigenvalue >= -1e-12

    # Odd layer count (3) allows negative eigenvalues (indefinite)
    seen_indefinite = False
    for seed in range(10):
        torch.manual_seed(seed + 500)
        op_odd = SelfAdjointLinearFNO1d(
            modes=12, width=8, n_layers=3, in_channels=1, boundary="dirichlet"
        )
        rep_odd = check_self_adjoint(op_odd, nx=20, boundary="dirichlet", dtype=torch.float64)
        if rep_odd.min_eigenvalue < -1e-3 and rep_odd.max_eigenvalue > 1e-3:
            seen_indefinite = True
            break
    assert seen_indefinite, "Expected odd-layer SAFNO to produce indefinite spectrum"


def test_sno_jacobian_symplecticity_all_smooth_activations():
    for boundary in ("dirichlet", "periodic"):
        for act in ("gelu", "silu", "tanh"):
            for use_lin in (False, True):
                torch.manual_seed(42)
                model = SymplecticFNO1d(
                    n_blocks=4,
                    modes=8,
                    width=6,
                    sa_layers=3,
                    mlp_hidden=(8, 8),
                    activation=act,
                    dt=0.05,
                    boundary=boundary,
                    use_linear_term=use_lin,
                )
                rep64 = check_symplecticity(model, nx=14, boundary=boundary, dtype=torch.float64)
                rep32 = check_symplecticity(model, nx=14, boundary=boundary, dtype=torch.float32)
                assert rep64.max_abs_error < 1e-12, f"{boundary}/{act}/lin={use_lin}: {rep64}"
                assert rep32.max_abs_error < 1e-5, f"{boundary}/{act}/lin={use_lin}: {rep32}"


def test_non_symplectic_baselines_violate_symplecticity():
    torch.manual_seed(7)
    non_symp_shear = NonSymplecticShearFNO1d(
        n_blocks=4, modes=8, width=6, fno_layers=3, mlp_hidden=(8, 8), dt=1.0, boundary="dirichlet"
    )
    res_fno = FNO1d(
        in_channels=2, out_channels=2, modes=8, width=8, n_layers=3, residual=True, dt=1.0
    )
    direct_fno = FNO1d(
        in_channels=2, out_channels=2, modes=8, width=8, n_layers=3, residual=False, dt=1.0
    )
    rep_shear = check_symplecticity(non_symp_shear, nx=14, boundary="dirichlet", dtype=torch.float64)
    rep_rfno = check_symplecticity(res_fno, nx=14, boundary="periodic", dtype=torch.float64)
    rep_dfno = check_symplecticity(direct_fno, nx=14, boundary="periodic", dtype=torch.float64)
    assert rep_shear.max_abs_error > 1e-3
    assert rep_rfno.max_abs_error > 1e-3
    assert rep_dfno.max_abs_error > 0.5


def test_count_real_parameters_handles_complex_weights():
    m_periodic = SymplecticFNO1d(
        n_blocks=2, modes=8, width=8, sa_layers=3, mlp_hidden=(8,), boundary="periodic", use_linear_term=False
    )
    naive_numel = sum(p.numel() for p in m_periodic.parameters())
    real_cnt = count_real_parameters(m_periodic)
    assert real_cnt > naive_numel
    # Every complex tensor adds exactly p.numel() extra real scalars
    expected_extra = sum(p.numel() for p in m_periodic.parameters() if p.is_complex())
    assert real_cnt - naive_numel == expected_extra
