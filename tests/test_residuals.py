import numpy as np
import torch
from numpy.polynomial import Polynomial
from scipy.integrate import solve_ivp

from src.metrics import eval_grid, impossible_flags, landing, ode_residuals
from src.pinn_projectile import PINN
from src.simulate_projectile import params_from_cfg, rhs
from src.utils import pinn_cfg


def _exact_predict(p):
    sol = solve_ivp(rhs, (0, 8), p.z0, args=(p,), dense_output=True, rtol=1e-12, atol=1e-13)
    # integra também para t<0 (dif. finitas em t=0)
    solb = solve_ivp(rhs, (0, -0.1), p.z0, args=(p,), dense_output=True, rtol=1e-12, atol=1e-13)
    def f(t):
        t = np.asarray(t, float)
        out = np.where(t[:, None] >= 0, sol.sol(np.maximum(t, 0)).T, solb.sol(np.minimum(t, 0)).T)
        return out[:, :2]
    return f


def test_ode_residual_zero_on_true_solution():
    p = params_from_cfg("quad")
    g = eval_grid(p)
    r = ode_residuals(_exact_predict(p), g["t"], p)
    assert np.max(np.abs(r["res_x"])) < 1e-4 and np.max(np.abs(r["res_y"])) < 1e-4


def test_ode_residual_detects_wrong_physics():
    p, pn = params_from_cfg("quad"), params_from_cfg("none")
    g = eval_grid(p)
    r = ode_residuals(_exact_predict(p), g["t"], pn)     # avalia trajetória com arrasto contra física sem arrasto
    assert np.sqrt(np.mean(r["res_x"] ** 2)) > 0.5


def test_pinn_residual_zero_on_true_solution():
    """Substitui a rede por um polinómio (grau 14) ajustado à solução exata (adimensional): resíduo ≈ 0."""
    p = params_from_cfg("quad")
    net = PINN(p, pinn_cfg(), "quad")
    tau = np.linspace(0, 1, 400)
    sol = solve_ivp(rhs, (0, net.Ts), p.z0, args=(p,), t_eval=tau * net.Ts, rtol=1e-12, atol=1e-13)
    Zn = sol.y.T / np.array([net.L, net.L, net.V, net.V])
    polys = [Polynomial.fit(tau, Zn[:, i], 14) for i in range(4)]
    coefs = [torch.tensor(pl.convert().coef) for pl in polys]

    def fwd(t):
        out = []
        for c in coefs:
            out.append(sum(c[j] * t[:, 0] ** j for j in range(len(c))))
        return torch.stack(out, dim=1)

    net.forward = fwd
    r = net.residuals(torch.linspace(0.02, 0.98, 100).unsqueeze(1))
    assert r.abs().max() < 2e-4, float(r.abs().max())


def test_pinn_residual_nonzero_with_wrong_k():
    p = params_from_cfg("quad")
    good = PINN(p, pinn_cfg(), "quad")
    bad = PINN(p, pinn_cfg(), "quad", k_init=10 * p.k)
    tau = np.linspace(0, 1, 400)
    sol = solve_ivp(rhs, (0, good.Ts), p.z0, args=(p,), t_eval=tau * good.Ts, rtol=1e-12, atol=1e-13)
    Zn = sol.y.T / np.array([good.L, good.L, good.V, good.V])
    coefs = [torch.tensor(Polynomial.fit(tau, Zn[:, i], 14).convert().coef) for i in range(4)]
    f = lambda t: torch.stack([sum(c[j] * t[:, 0] ** j for j in range(len(c))) for c in coefs], dim=1)
    good.forward, bad.forward = f, f
    t = torch.linspace(0.02, 0.98, 100).unsqueeze(1)
    assert bad.residuals(t).abs().max() > 50 * good.residuals(t).abs().max()


def test_landing_function():
    t = np.linspace(0, 4, 4001)
    y = 10 * t - 5 * t**2
    T, R = landing(t, y, 3 * t)
    assert abs(T - 2.0) < 1e-3 and abs(R - 6.0) < 1e-2
    assert np.isnan(landing(t, np.ones_like(t), t)[0])


def test_impossible_flags_true_vs_polynomial():
    from src.classical_models import PolyModel
    from src.simulate_projectile import make_observations
    p = params_from_cfg("quad")
    g = eval_grid(p)
    assert not impossible_flags(_exact_predict(p), g, p)["premature_ground"]
    assert not impossible_flags(_exact_predict(p), g, p)["energy_gain"]
    obs = make_observations("R3", 0.2, 0)
    f = impossible_flags(PolyModel(10).fit(obs), g, p)
    assert f["premature_ground"] or f["energy_gain"]


def test_hmax_bounded_when_model_never_lands():
    """Regressão (debug): h_max de um modelo sem aterragem só conta a janela de voo verdadeira."""
    from src.metrics import physical_metrics
    f = lambda t: np.stack([10 * t, 5 + 1e9 * (t > 5)], axis=1)   # sobe a 1e9 fora da janela de voo
    r = physical_metrics(f, 4.29, 66.9, 22.6)
    assert r["no_landing"] and r["hmax_model"] == 5.0
