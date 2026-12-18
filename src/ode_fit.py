"""[Extra A] Baseline grey-box: ajuste da EDO por shooting (solve_ivp + least_squares) + bootstrap + perfil de k."""
from __future__ import annotations

import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from .simulate_projectile import Params, params_from_cfg, rhs


def _integrate(p: Params, t_max: float, rtol: float = 1e-8, atol: float = 1e-10):
    return solve_ivp(rhs, (0.0, max(t_max, 1e-3)), p.z0, args=(p,), dense_output=True,
                     rtol=rtol, atol=atol, method="RK45")


class ODEFitModel:
    """Ajusta k (e opcionalmente v0, θ) minimizando o erro de posição às observações."""

    name = "odefit"

    def __init__(self, p_nom: Params | None = None, free=("k",), k_init: float | None = None,
                 ic_init: tuple | None = None, sigma_ref: float = 0.1, drag: str | None = None):
        self.p_nom = p_nom or params_from_cfg("quad")
        if drag is not None:
            self.p_nom = self.p_nom.with_(drag=drag)
        self.free = tuple(free)
        self.k_init = self.p_nom.k if k_init is None else k_init
        self.ic_init = ic_init if ic_init is not None else (self.p_nom.v0, self.p_nom.theta_deg)
        self.sigma_ref = sigma_ref

    # θ = [log k, (v0), (theta_deg)] segundo `free`
    def _params(self, theta) -> Params:
        i = 0
        k, v0, th = self.p_nom.k, self.p_nom.v0, self.p_nom.theta_deg
        if "k" in self.free:
            k = float(np.exp(theta[i])); i += 1
        if "v0" in self.free:
            v0 = float(theta[i]); i += 1
        if "theta" in self.free:
            th = float(theta[i]); i += 1
        return self.p_nom.with_(k=k, v0=v0, theta_deg=th)

    def _x0(self):
        x = []
        if "k" in self.free: x.append(np.log(self.k_init))
        if "v0" in self.free: x.append(self.ic_init[0])
        if "theta" in self.free: x.append(self.ic_init[1])
        return np.array(x, float)

    def _resid(self, theta, obs):
        p = self._params(theta)
        sol = _integrate(p, float(obs["t"].max()))
        z = sol.sol(obs["t"])
        return np.concatenate([z[0] - obs["x"], z[1] - obs["y"]]) / self.sigma_ref

    def fit(self, obs: dict, x0: np.ndarray | None = None):
        t0 = time.time()
        x0 = self._x0() if x0 is None else x0
        lo, hi = [], []
        if "k" in self.free: lo.append(np.log(1e-7)); hi.append(np.log(5.0))
        if "v0" in self.free: lo.append(1.0); hi.append(200.0)
        if "theta" in self.free: lo.append(1.0); hi.append(89.0)
        self.res = least_squares(self._resid, x0, args=(obs,), bounds=(lo, hi), x_scale="jac", method="trf")
        self.theta = self.res.x
        self.p_hat = self._params(self.theta)
        self.k_hat, self.v0_hat, self.theta_hat = self.p_hat.k, self.p_hat.v0, self.p_hat.theta_deg
        self.fit_time = time.time() - t0
        self.rss = float(np.sum(self.res.fun**2) * self.sigma_ref**2)
        n, m = 2 * len(obs["t"]), len(self.theta)
        # desvio-padrão aproximado de k via Jacobiano (Gauss-Newton): cov = s² (JᵀJ)⁻¹
        try:
            J = self.res.jac
            s2 = np.sum(self.res.fun**2) / max(n - m, 1)
            cov = s2 * np.linalg.inv(J.T @ J)
            self.k_std_lin = float(self.k_hat * np.sqrt(cov[0, 0])) if "k" in self.free else float("nan")
        except np.linalg.LinAlgError:
            self.k_std_lin = float("nan")
        self._sol = _integrate(self.p_hat, 12.0)
        return self

    def __call__(self, t):
        return self._sol.sol(np.asarray(t, float))[:2].T

    def predict_full(self, t):
        return self._sol.sol(np.asarray(t, float)).T


def bootstrap_k(obs: dict, B: int = 100, seed: int = 0, free=("k",), p_nom: Params | None = None,
                k_init: float | None = None, ic_init: tuple | None = None) -> np.ndarray:
    """Bootstrap de pares (t, x, y): reamostra observações com reposição e reajusta."""
    base = ODEFitModel(p_nom, free, k_init, ic_init).fit(obs)
    rng = np.random.default_rng(seed)
    n = len(obs["t"])
    ks = []
    for _ in range(B):
        idx = np.sort(rng.integers(0, n, n))
        if len(np.unique(idx)) < 4:
            continue
        ob = {"t": obs["t"][idx], "x": obs["x"][idx], "y": obs["y"][idx]}
        try:
            m = ODEFitModel(p_nom, free, k_init, ic_init)
            m.fit(ob, x0=base.theta)
            ks.append(m.k_hat)
        except Exception:
            continue
    return np.array(ks)


def profile_k(obs: dict, k_grid: np.ndarray, free_other=(), p_nom: Params | None = None,
              sigma_ref: float = 0.1) -> np.ndarray:
    """Perfil de verosimilhança: RSS(k) com k fixo e (v0, θ) livres se `free_other` os contiver."""
    p_nom = p_nom or params_from_cfg("quad")
    out = []
    for k in k_grid:
        pk = p_nom.with_(k=float(k))
        if not free_other:
            sol = _integrate(pk, float(obs["t"].max()))
            z = sol.sol(obs["t"])
            out.append(float(np.sum((z[0] - obs["x"]) ** 2 + (z[1] - obs["y"]) ** 2)))
        else:
            m = ODEFitModel(pk, free=tuple(free_other), sigma_ref=sigma_ref).fit(obs)
            out.append(m.rss)
    return np.array(out)
