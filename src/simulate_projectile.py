"""Simulador de projétil com resistência do ar + geração de observações.

Modelo (estado z = [x, y, vx, vy]):
    drag="quad": ż = [vx, vy, -k|v|vx, -g - k|v|vy]     (k = c/m  [1/m])
    drag="lin" : ż = [vx, vy, -k vx,    -g - k vy]      (k [1/s])
    drag="none": ż = [vx, vy, 0, -g]
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp

from .utils import physics_cfg, regimes_cfg


@dataclass(frozen=True)
class Params:
    g: float = 9.81
    k: float = 0.005
    v0: float = 30.0
    theta_deg: float = 50.0
    x0: float = 0.0
    y0: float = 0.0
    drag: str = "quad"

    @property
    def z0(self) -> np.ndarray:
        th = np.deg2rad(self.theta_deg)
        return np.array([self.x0, self.y0, self.v0 * np.cos(th), self.v0 * np.sin(th)])

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)


def params_from_cfg(drag: str = "quad", cfg: dict | None = None) -> Params:
    cfg = cfg or physics_cfg()
    k = cfg["k"] if drag == "quad" else (cfg["k_lin"] if drag == "lin" else 0.0)
    return Params(g=cfg["g"], k=k, v0=cfg["v0"], theta_deg=cfg["theta_deg"],
                  x0=cfg["x0"], y0=cfg["y0"], drag=drag)


def rhs(t, z, p: Params):
    """Lado direito da EDO."""
    x, y, vx, vy = z
    if p.drag == "quad":
        s = np.sqrt(vx * vx + vy * vy)
        ax, ay = -p.k * s * vx, -p.g - p.k * s * vy
    elif p.drag == "lin":
        ax, ay = -p.k * vx, -p.g - p.k * vy
    elif p.drag == "none":
        ax, ay = 0.0, -p.g
    else:
        raise ValueError(f"drag inválido: {p.drag}")
    return [vx, vy, ax, ay]


def flight_time(p: Params) -> float:
    """Tempo de voo: primeira interseção y=0 (descendente) com t>0, via evento do solve_ivp."""
    if p.z0[3] <= 0 and p.y0 <= 0:
        return 0.0

    def ground(t, z, *_):
        return z[1]

    ground.terminal = True
    ground.direction = -1
    sol = solve_ivp(rhs, (0, 100.0), p.z0, args=(p,), events=ground,
                    rtol=1e-11, atol=1e-12, method="DOP853")
    if sol.t_events[0].size == 0:
        raise RuntimeError("projétil não aterra em 100 s")
    return float(sol.t_events[0][0])


def simulate(p: Params, t_eval: np.ndarray, rtol: float = 1e-10, atol: float = 1e-12) -> np.ndarray:
    """Integra com RK45 (rtol=1e-10). Devolve array (len(t), 4)."""
    t_eval = np.asarray(t_eval, float)
    sol = solve_ivp(rhs, (0.0, float(t_eval.max()) if t_eval.size else 1.0), p.z0, args=(p,),
                    t_eval=t_eval, rtol=rtol, atol=atol, method="RK45")
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T


def rk4(p: Params, t_end: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """RK4 clássico com passo fixo h (para validação de ordem de convergência)."""
    n = int(round(t_end / h))
    z = p.z0.copy()
    out = np.empty((n + 1, 4))
    out[0] = z
    f = lambda zz: np.array(rhs(0.0, zz, p))
    for i in range(n):
        k1 = f(z)
        k2 = f(z + 0.5 * h * k1)
        k3 = f(z + 0.5 * h * k2)
        k4 = f(z + h * k3)
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i + 1] = z
    return np.arange(n + 1) * h, out


def analytic_no_drag(p: Params, t: np.ndarray) -> np.ndarray:
    """Solução analítica sem arrasto."""
    t = np.asarray(t, float)
    x0, y0, vx0, vy0 = p.z0
    return np.stack([x0 + vx0 * t, y0 + vy0 * t - 0.5 * p.g * t**2,
                     np.full_like(t, vx0), vy0 - p.g * t], axis=1)


def energy(z: np.ndarray, g: float) -> np.ndarray:
    """Energia mecânica específica E = v²/2 + g y."""
    return 0.5 * (z[:, 2] ** 2 + z[:, 3] ** 2) + g * z[:, 1]


def truth_metrics(p: Params) -> dict:
    """Alcance, altura máxima e tempo de voo (verdade-terreno)."""
    T = flight_time(p)
    t = np.linspace(0, T, 20001)
    z = simulate(p, t)
    return {"T": T, "range": float(z[-1, 0]), "hmax": float(z[:, 1].max())}


def true_trajectory(p: Params, n: int = 400) -> dict:
    T = flight_time(p)
    t = np.linspace(0, T, n)
    z = simulate(p, t)
    return {"t": t, "z": z, "T": T}


def _map_to_allowed(s: np.ndarray, t_max: float, gap) -> np.ndarray:
    """Mapeia s∈[0,1] para o domínio permitido [0,t_max] \\ gap (equiespaçado no comprimento permitido)."""
    if gap is None:
        return s * t_max
    g0, g1 = gap
    g1 = min(g1, t_max)
    if g0 >= t_max:
        return s * t_max
    L = t_max - (g1 - g0)
    u = s * L
    return np.where(u <= g0, u, u + (g1 - g0))


def make_observations(regime: str, sigma: float | None, seed: int, p: Params | None = None,
                      n_pts: int | None = None, t_max: float | None = None,
                      rcfg: dict | None = None) -> dict:
    """Gera observações (x,y) ruidosas de um regime.

    Apenas as posições são observadas. O instante t=0 é sempre incluído.
    Os instantes são determinísticos (independentes da seed); a seed controla só o ruído.
    `n_pts`/`t_max` permitem sobrepor a configuração (usado nas experiências de janela).
    """
    rcfg = rcfg or regimes_cfg()
    p = p or params_from_cfg("quad")
    rc = rcfg[regime]
    sigma = rc["sigma"] if sigma is None else sigma
    n = n_pts if n_pts is not None else rc["n_pts"]
    T = flight_time(p)
    tmax = t_max if t_max is not None else (rc["t_max"] if rc["t_max"] is not None else T)
    tmax = min(tmax, T)
    gap = rc.get("gap")
    s = np.linspace(0.0, 1.0, n)
    t = _map_to_allowed(s, tmax, gap)
    z = simulate(p, t)
    rng = np.random.default_rng(10_000 + seed)
    noise = rng.normal(0.0, sigma, size=(n, 2)) if sigma > 0 else np.zeros((n, 2))
    xy = z[:, :2] + noise
    return {"t": t, "x": xy[:, 0], "y": xy[:, 1], "x_clean": z[:, 0], "y_clean": z[:, 1],
            "sigma": float(sigma), "seed": int(seed), "regime": regime, "t_max": float(tmax),
            "gap": list(gap) if gap else None, "T": T}


def save_dataset(obs: dict, path) -> None:
    import json
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = {k: np.asarray(v) for k, v in obs.items() if isinstance(v, (np.ndarray, list)) and k != "gap"}
    meta = {k: v for k, v in obs.items() if not isinstance(v, np.ndarray)}
    np.savez(path, **arr, meta=json.dumps(meta))
