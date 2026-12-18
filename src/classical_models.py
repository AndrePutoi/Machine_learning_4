"""Baselines data-only: polinómios (graus 2, 5, 10), spline de suavização e MLP t -> (x, y) sem física."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from numpy.polynomial import Polynomial
from scipy.interpolate import UnivariateSpline

from .utils import pinn_cfg, set_seed

POLY_DEGREES = (2, 5, 10)


class PolyModel:
    """Regressão polinomial separada em x(t) e y(t) (com domínio normalizado para estabilidade)."""

    def __init__(self, degree: int):
        self.degree = degree
        self.name = f"poly{degree}"

    def fit(self, obs: dict):
        deg = min(self.degree, len(obs["t"]) - 1)
        dom = [0.0, float(max(obs["t"].max(), 1e-6))]
        self.px = Polynomial.fit(obs["t"], obs["x"], deg, domain=dom)
        self.py = Polynomial.fit(obs["t"], obs["y"], deg, domain=dom)
        return self

    def __call__(self, t):
        t = np.asarray(t, float)
        return np.stack([self.px(t), self.py(t)], axis=1)


class SplineModel:
    """Spline cúbica de suavização (UnivariateSpline); s = n·σ² (interpolante se σ=0)."""

    name = "spline"

    def fit(self, obs: dict):
        n = len(obs["t"])
        s = n * obs["sigma"] ** 2
        # pequeno 'jitter' evita s=0 exato com t repetidos; s=0 → interpolação
        self.sx = UnivariateSpline(obs["t"], obs["x"], k=3, s=s)
        self.sy = UnivariateSpline(obs["t"], obs["y"], k=3, s=s)
        return self

    def __call__(self, t):
        t = np.asarray(t, float)
        return np.stack([self.sx(t), self.sy(t)], axis=1)


def make_mlp(n_in: int, n_out: int, hidden: int, layers: int) -> nn.Sequential:
    mods, d = [], n_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.Tanh()]
        d = hidden
    mods.append(nn.Linear(d, n_out))
    net = nn.Sequential(*mods)
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)
    return net


class MLPModel:
    """MLP t -> (x, y) sem física; mesma arquitetura/otimizador da PINN (λ_phys = 0), sem condições iniciais."""

    name = "mlp"

    def __init__(self, seed: int = 0, cfg: dict | None = None, t_scale: float = 4.0, y_scale: float = 90.0):
        self.cfg = cfg or pinn_cfg()
        self.seed = seed
        self.ts, self.ys = t_scale, y_scale
        self.history = []

    def fit(self, obs: dict):
        set_seed(self.seed)
        c = self.cfg
        self.net = make_mlp(1, 2, c["hidden"], c["layers"]).double()
        t = torch.tensor(obs["t"] / self.ts, dtype=torch.float64).unsqueeze(1)
        y = torch.tensor(np.stack([obs["x"], obs["y"]], 1) / self.ys, dtype=torch.float64)
        w = c["data_scale"] / self.ys
        opt = torch.optim.Adam(self.net.parameters(), lr=c["lr"])
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=c["lr_final_factor"] ** (1 / c["epochs_adam"]))
        for ep in range(c["epochs_adam"]):
            opt.zero_grad()
            loss = torch.mean(((self.net(t) - y) / w) ** 2)
            loss.backward()
            opt.step()
            sched.step()
            if ep % 200 == 0:
                self.history.append(float(loss.detach()))
        lb = torch.optim.LBFGS(self.net.parameters(), lr=1.0, max_iter=c["lbfgs_iters"],
                               tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad()
            l = torch.mean(((self.net(t) - y) / w) ** 2)
            l.backward()
            return l

        lb.step(closure)
        self.final_loss = float(closure().detach())
        return self

    def __call__(self, t):
        with torch.no_grad():
            tt = torch.tensor(np.asarray(t, float) / self.ts, dtype=torch.float64).unsqueeze(1)
            return (self.net(tt) * self.ys).numpy()


def fit_classical(obs: dict, seed: int = 0, include_mlp: bool = True, cfg: dict | None = None) -> dict:
    """Ajusta todos os baselines data-only a um conjunto de observações."""
    models = {f"poly{d}": PolyModel(d).fit(obs) for d in POLY_DEGREES}
    models["spline"] = SplineModel().fit(obs)
    if include_mlp:
        models["mlp"] = MLPModel(seed, cfg).fit(obs)
    return models
