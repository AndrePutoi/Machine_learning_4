import numpy as np

from src.classical_models import MLPModel
from src.pinn_projectile import PINNModel
from src.simulate_projectile import make_observations
from src.utils import pinn_cfg

FAST = {**pinn_cfg(), "epochs_adam": 60, "lbfgs_iters": 5, "n_colloc": 40}


def test_same_seed_same_data():
    a, b = make_observations("R2", 0.2, 1), make_observations("R2", 0.2, 1)
    assert np.array_equal(a["x"], b["x"]) and np.array_equal(a["t"], b["t"])


def test_different_seed_different_noise():
    a, b = make_observations("R2", 0.2, 1), make_observations("R2", 0.2, 2)
    assert not np.array_equal(a["x"], b["x"]) and np.array_equal(a["t"], b["t"])


def test_pinn_reproducible():
    obs = make_observations("R3", 0.2, 0)
    t = np.linspace(0, 4, 20)
    a = PINNModel(3, cfg=FAST).fit(obs)(t)
    b = PINNModel(3, cfg=FAST).fit(obs)(t)
    assert np.allclose(a, b, atol=1e-12)
    c = PINNModel(4, cfg=FAST).fit(obs)(t)
    assert not np.allclose(a, c)


def test_mlp_reproducible():
    obs = make_observations("R3", 0.2, 0)
    t = np.linspace(0, 4, 20)
    a = MLPModel(1, FAST).fit(obs)(t)
    b = MLPModel(1, FAST).fit(obs)(t)
    assert np.allclose(a, b, atol=1e-12)
