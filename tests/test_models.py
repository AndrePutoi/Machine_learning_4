from src.classical_models import PolyModel, SplineModel
from src.metrics import evaluate_model
from src.ode_fit import ODEFitModel
from src.pinn_projectile import PINNModel
from src.simulate_projectile import make_observations, params_from_cfg
from src.utils import pinn_cfg

P = params_from_cfg("quad")


def test_poly_spline_fit_clean_dense():
    obs = make_observations("R1", 0.0, 0)
    for m in (PolyModel(10).fit(obs), SplineModel().fit(obs)):
        r = evaluate_model(m, obs, P)
        assert r["rmse_interp"] < 0.05


def test_baselines_fail_extrapolating_r3():
    obs = make_observations("R3", 0.2, 0)
    for m in (PolyModel(5).fit(obs), PolyModel(10).fit(obs), SplineModel().fit(obs)):
        r = evaluate_model(m, obs, P)
        assert r["rmse_interp"] < 0.5 and r["rmse_extrap"] > 5 * r["rmse_interp"]


def test_odefit_recovers_k_and_ic():
    obs = make_observations("R2", 0.05, 0)
    m = ODEFitModel(P, ("k",), k_init=0.05).fit(obs)
    assert abs(m.k_hat - P.k) / P.k < 0.05
    mj = ODEFitModel(P, ("k", "v0", "theta"), k_init=0.05, ic_init=(33, 55)).fit(obs)
    assert abs(mj.v0_hat - P.v0) < 0.5 and abs(mj.theta_hat - P.theta_deg) < 1.0


def test_pinn_learns_something():
    cfg = {**pinn_cfg(), "epochs_adam": 400, "lbfgs_iters": 30, "n_colloc": 80}
    obs = make_observations("R3", 0.05, 0)
    m = PINNModel(0, cfg=cfg).fit(obs)
    assert m.history["loss"][-1] < m.history["loss"][0]
    r = evaluate_model(m, obs, P)
    assert r["rmse_interp"] < 1.0


def test_pinn_inverse_moves_k_towards_truth():
    cfg = {**pinn_cfg(), "epochs_adam": 600, "lbfgs_iters": 30, "n_colloc": 80}
    obs = make_observations("R2", 0.05, 0)
    m = PINNModel(0, cfg=cfg, learn_k=True, k_init=0.05).fit(obs)
    assert abs(m.k_hat - P.k) < abs(0.05 - P.k)
