"""Parity tests between PyTorch SymplecticFNO1d and compiled RustSNOEngine."""

import numpy as np
import pytest
import torch

from sno_rs.models import SymplecticFNO1d


@pytest.mark.parametrize("boundary", ["dirichlet", "periodic"])
@pytest.mark.parametrize("sa_layers", [3, 4])
@pytest.mark.parametrize("use_linear_term", [False, True])
@pytest.mark.parametrize("activation", ["gelu", "silu", "tanh", "relu"])
def test_pytorch_rust_single_step_and_rollout_parity(
    boundary, sa_layers, use_linear_term, activation
):
    torch.manual_seed(101)
    nx = 64
    model = SymplecticFNO1d(
        n_blocks=3,
        modes=16,
        width=16,
        sa_layers=sa_layers,
        mlp_hidden=(16, 16),
        activation=activation,
        dt=0.001,
        boundary=boundary,
        use_linear_term=use_linear_term,
    ).eval()

    eng = model.to_rust_engine(nx=nx)
    rng = np.random.default_rng(7)
    u0 = (rng.standard_normal((4, 2, nx)) * 0.25).astype(np.float32)
    if boundary == "dirichlet":
        u0[..., 0] = 0.0
        u0[..., -1] = 0.0

    # Single-step forward parity
    with torch.no_grad():
        y_torch = model(torch.from_numpy(u0)).numpy()
    y_rust = eng.forward(u0)
    max_step_diff = float(np.max(np.abs(y_torch - y_rust)))
    assert max_step_diff < 1e-5, (
        f"Single-step parity failed ({boundary}, L={sa_layers}, lin={use_linear_term}, {activation}): {max_step_diff}"
    )

    # 200-step autoregressive rollout parity
    steps = 200
    cur = torch.from_numpy(u0.copy())
    with torch.no_grad():
        for _ in range(steps):
            cur = model(cur)
    roll_torch = cur.numpy()
    roll_rust = eng.rollout(u0, steps=steps, record_steps=[steps])[:, 0, :, :]

    max_roll_diff = float(np.max(np.abs(roll_torch - roll_rust)))
    rel_roll_diff = float(np.linalg.norm(roll_torch - roll_rust) / (np.linalg.norm(roll_torch) + 1e-12))
    assert max_roll_diff < 2e-4 and rel_roll_diff < 1e-5, (
        f"200-step rollout parity failed ({boundary}, L={sa_layers}, lin={use_linear_term}, {activation}): "
        f"abs={max_roll_diff}, rel={rel_roll_diff}"
    )
