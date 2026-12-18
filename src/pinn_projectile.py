"""PINN para o projétil com arrasto: rede t -> [x, y, vx, vy] com derivadas por autodiff.

Loss  L = L_data + λ_phys · L_ode + λ_ic · L_ic        (L_ic só se hard_ic=False)

Tudo é adimensionalizado:  τ = t/T_s,  X = x/L,  U = vx/V   com
    T_s = 2 v0 sin(θ)/g,   V = v0,   L = v0²/g.
EDOs adimensionais (arrasto quadrático, κ = k V T_s,  a = T_s V / L,  b = g T_s / V):
    dX/dτ = a U ,  dY/dτ = a W
    dU/dτ = -κ |u| U ,  dW/dτ = -b - κ |u| W        com |u| = sqrt(U² + W²)
Modo inverso: log k é parâmetro treinável (k = exp(log k) > 0); opcionalmente v0, θ também.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from .classical_models import make_mlp
from .simulate_projectile import Params, params_from_cfg
from .utils import pinn_cfg, set_seed

torch.set_default_dtype(torch.float64)


class PINN(nn.Module):
    def __init__(self, p_nom: Params, cfg: dict, physics: str = "quad", learn_k: bool = False,
                 learn_ic: bool = False, k_init: float | None = None, ic_init: tuple | None = None):
        super().__init__()
        self.cfg, self.physics, self.learn_k, self.learn_ic = cfg, physics, learn_k, learn_ic
        self.p = p_nom
        g, v0 = p_nom.g, p_nom.v0
        self.g = g
        self.Ts = 2 * v0 * np.sin(np.deg2rad(p_nom.theta_deg)) / g
        self.V = v0
        self.L = v0**2 / g
        self.net = make_mlp(1, 4, cfg["hidden"], cfg["layers"])
        # parâmetro de arrasto
        k0 = p_nom.k if k_init is None else k_init
        if physics == "none":
            self.register_buffer("log_k", torch.tensor(-30.0))
            self.learn_k = False
        elif learn_k:
            self.log_k = nn.Parameter(torch.tensor(float(np.log(k0))))
        else:
            self.register_buffer("log_k", torch.tensor(float(np.log(max(k0, 1e-300)))))
        # condições iniciais (v0, θ). v0 é parametrizado em unidades de V (adimensional, O(1)) e θ em rad:
        # em m/s o Adam (lr~2e-3) mal conseguia mover v0 (bug encontrado no debug).
        v0i, thi = (p_nom.v0, p_nom.theta_deg) if ic_init is None else ic_init
        if learn_ic:
            self.v0n = nn.Parameter(torch.tensor(float(v0i) / self.V))
            self.th_hat = nn.Parameter(torch.tensor(float(np.deg2rad(thi))))
        else:
            self.register_buffer("v0n", torch.tensor(float(v0i) / self.V))
            self.register_buffer("th_hat", torch.tensor(float(np.deg2rad(thi))))

    @property
    def v0_hat(self) -> torch.Tensor:
        return self.v0n * self.V

    # --- propriedades físicas -------------------------------------------------
    @property
    def k(self) -> torch.Tensor:
        return torch.exp(self.log_k) if self.physics != "none" else torch.zeros(())

    def z0(self) -> torch.Tensor:
        return torch.stack([torch.tensor(self.p.x0 / self.L), torch.tensor(self.p.y0 / self.L),
                            self.v0n * torch.cos(self.th_hat),
                            self.v0n * torch.sin(self.th_hat)])

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        n = self.net(tau)
        if self.cfg["hard_ic"]:
            return self.z0() + tau * n
        return n

    # --- resíduos das EDOs ------------------------------------------------------
    def residuals(self, tau: torch.Tensor) -> torch.Tensor:
        # Z(τ) e dZ/dτ numa só passagem (forward-mode JVP; cada saída depende só do seu τ_i)
        Z, dZ = torch.func.jvp(self.forward, (tau,), (torch.ones_like(tau),))
        U, W = Z[:, 2], Z[:, 3]
        a = self.Ts * self.V / self.L
        b = self.g * self.Ts / self.V
        if self.physics == "quad":
            kap = self.k * self.V * self.Ts
            s = torch.sqrt(U**2 + W**2 + 1e-14)
            fx, fy = -kap * s * U, -b - kap * s * W
        elif self.physics == "lin":
            kap = self.k * self.Ts
            fx, fy = -kap * U, -b - kap * W
        else:
            fx, fy = torch.zeros_like(U), -b * torch.ones_like(U)
        return torch.stack([dZ[:, 0] - a * U, dZ[:, 1] - a * W, dZ[:, 2] - fx, dZ[:, 3] - fy], dim=1)

    # --- predição --------------------------------------------------------------------
    def predict_full(self, t) -> np.ndarray:
        with torch.no_grad():
            tau = torch.as_tensor(np.asarray(t, float) / self.Ts).unsqueeze(1)
            Z = self.forward(tau)
            return (Z * torch.tensor([self.L, self.L, self.V, self.V])).numpy()


class PINNModel:
    """Wrapper de treino/predição com a mesma interface `__call__(t) -> (n, 2)` dos baselines."""

    def __init__(self, seed: int = 0, physics: str = "quad", learn_k: bool = False, learn_ic: bool = False,
                 lambda_phys: float | None = None, colloc: str = "full", cfg: dict | None = None,
                 k_init: float | None = None, ic_init: tuple | None = None, p_nom: Params | None = None,
                 log_every: int = 25):
        self.cfg = dict(cfg or pinn_cfg())
        if lambda_phys is not None:
            self.cfg["lambda_phys"] = lambda_phys
        self.seed, self.physics, self.learn_k, self.learn_ic = seed, physics, learn_k, learn_ic
        self.colloc, self.k_init, self.ic_init = colloc, k_init, ic_init
        self.p_nom = p_nom or params_from_cfg("quad")
        self.log_every = log_every
        self.name = "pinn"
        self.history: dict = {"epoch": [], "loss": [], "data": [], "ode": [], "k": [], "v0": [], "theta": []}

    @property
    def name_(self):
        return "pinn"

    def _loss(self, tau_o, xy_o, tau_c, parts: bool = False, lam_scale: float = 1.0):
        c, net = self.cfg, self.net
        Z = net(tau_o)
        w = c["data_scale"]
        l_data = torch.mean(((Z[:, :2] * net.L - xy_o) / w) ** 2)
        if c["lambda_phys"] > 0:
            l_ode = torch.mean(net.residuals(tau_c) ** 2) * (net.L / w) ** 2 * c.get('ode_scale', 1.0)
        else:
            l_ode = torch.zeros(())
        loss = l_data + lam_scale * c["lambda_phys"] * l_ode
        if not c["hard_ic"]:
            z0 = net.z0()
            l_ic = torch.mean((net(torch.zeros(1, 1))[0] - z0) ** 2)
            loss = loss + c["lambda_ic"] * l_ic
        return (loss, l_data, l_ode) if parts else loss

    def fit(self, obs: dict):
        c = self.cfg
        set_seed(self.seed)
        t0 = time.time()
        self.net = PINN(self.p_nom, c, self.physics, self.learn_k, self.learn_ic, self.k_init, self.ic_init)
        net = self.net
        tau_o = torch.as_tensor(obs["t"] / net.Ts).unsqueeze(1)
        xy_o = torch.as_tensor(np.stack([obs["x"], obs["y"]], 1))
        t_hi = (net.Ts * c["t_ext_factor"]) if self.colloc == "full" else float(obs["t"].max())
        self.t_colloc_max = t_hi
        tau_c = torch.linspace(0, t_hi / net.Ts, c["n_colloc"]).unsqueeze(1)
        params = [q for q in net.parameters() if q.requires_grad]
        k_params = [q for n_, q in net.named_parameters() if n_ in ("log_k", "v0n", "th_hat") and q.requires_grad]
        n_params = [q for n_, q in net.named_parameters() if n_ not in ("log_k", "v0n", "th_hat")]
        groups = [{"params": n_params, "lr": c["lr"]}]
        if k_params:
            groups.append({"params": k_params, "lr": c["lr"] * c.get("lr_param_mult", 1.0)})
        opt = torch.optim.Adam(groups)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=c["lr_final_factor"] ** (1 / c["epochs_adam"]))
        h = self.history

        def log(ep, loss, ld, lo):
            h["epoch"].append(ep); h["loss"].append(float(loss.detach())); h["data"].append(float(ld.detach())); h["ode"].append(float(lo.detach()))
            h["k"].append(float(net.k.detach())); h["v0"].append(float(net.v0_hat.detach())); h["theta"].append(float(np.rad2deg(float(net.th_hat.detach()))))

        for ep in range(c["epochs_adam"]):
            opt.zero_grad()
            # aquecimento da física (só se phys_warmup>0): λ sobe linearmente 0→λ_phys nas primeiras épocas
            w = c.get("phys_warmup", 0.0)
            ls = 1.0 if w <= 0 else min(1.0, ep / (w * c["epochs_adam"]))
            loss, ld, lo = self._loss(tau_o, xy_o, tau_c, parts=True, lam_scale=ls)
            loss.backward()
            opt.step()
            sched.step()
            if ep % self.log_every == 0:
                log(ep, loss, ld, lo)
        if c["lbfgs_iters"] > 0:
            lb = torch.optim.LBFGS(params, lr=1.0, max_iter=c["lbfgs_iters"], tolerance_grad=1e-12,
                                   tolerance_change=1e-15, history_size=50, line_search_fn="strong_wolfe")
            state0 = [q.detach().clone() for q in params]

            def closure():
                lb.zero_grad()
                l = self._loss(tau_o, xy_o, tau_c)
                l.backward()
                return l

            try:
                lb.step(closure)
            except Exception:  # pragma: no cover
                pass
            if not all(torch.isfinite(q).all() for q in params):  # LBFGS divergiu → reverte
                for q, s0 in zip(params, state0):
                    q.data.copy_(s0)
        loss, ld, lo = self._loss(tau_o, xy_o, tau_c, parts=True)
        log(c["epochs_adam"] + c["lbfgs_iters"], loss, ld, lo)
        self.final = {"loss": float(loss.detach()), "data": float(ld.detach()), "ode": float(lo.detach())}
        self.train_time = time.time() - t0
        self.k_hat = float(net.k.detach())
        self.v0_hat = float(net.v0_hat.detach())
        self.theta_hat = float(np.rad2deg(float(net.th_hat.detach())))
        return self

    def __call__(self, t):
        return self.net.predict_full(t)[:, :2]

    def predict_full(self, t):
        return self.net.predict_full(t)

    def kinematic_residual(self, t: np.ndarray, h: float = 5e-3) -> np.ndarray:
        """‖ẋ_net − vx_net‖, ‖ẏ_net − vy_net‖ (consistência interna da PINN) por dif. finitas [m/s]."""
        zp, zm_, zc = self.predict_full(t + h), self.predict_full(t - h), self.predict_full(t)
        d = (zp[:, :2] - zm_[:, :2]) / (2 * h)
        return d - zc[:, 2:]
