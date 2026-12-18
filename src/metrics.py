"""Métricas: RMSE interp/extrap, alcance/h_max/T, resíduos das EDOs, trajetórias impossíveis.

Convenção: um *modelo* é um callable `predict(t) -> ndarray (n, 2)` com colunas (x, y), em float64.
Os resíduos das EDOs são calculados por diferenças finitas centrais (h=5e-3) sobre `predict`,
de modo idêntico para TODOS os modelos (data-only e PINN).
"""
from __future__ import annotations

import numpy as np

from .simulate_projectile import Params, flight_time, simulate

FD_H = 5e-3


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((a - b) ** 2)))


def eval_grid(p: Params, n: int = 400) -> dict:
    """Grelha de avaliação [0, T_true] e verdade-terreno (x, y, vx, vy)."""
    T = flight_time(p)
    t = np.linspace(0, T, n)
    return {"t": t, "z": simulate(p, t), "T": T}


def zone_masks(t: np.ndarray, obs: dict) -> dict:
    """Zonas: 'obs' (dentro da janela, fora da lacuna), 'gap' (lacuna), 'interp' (obs∪gap), 'extrap'."""
    t_last = float(np.max(obs["t"]))
    interp = t <= t_last + 1e-12
    gap = np.zeros_like(interp)
    if obs.get("gap"):
        g0, g1 = obs["gap"]
        gap = interp & (t > g0) & (t < g1)
    return {"interp": interp, "gap": gap, "obs": interp & ~gap, "extrap": ~interp}


def finite_diff(predict, t: np.ndarray, h: float = FD_H):
    """(x, y, ẋ, ẏ, ẍ, ÿ) por diferenças finitas centrais."""
    c = predict(t)
    p_, m_ = predict(t + h), predict(t - h)
    d1 = (p_ - m_) / (2 * h)
    d2 = (p_ - 2 * c + m_) / h**2
    return c, d1, d2


def ode_residuals(predict, t: np.ndarray, p: Params, h: float = FD_H) -> dict:
    """Resíduos das EDOs de 2.ª ordem da física verdadeira `p`.
    res_x = ẍ − a_x(v),  res_y = ÿ − a_y(v)  [m/s²]."""
    _, d1, d2 = finite_diff(predict, t, h)
    vx, vy = d1[:, 0], d1[:, 1]
    if p.drag == "quad":
        s = np.hypot(vx, vy)
        ax, ay = -p.k * s * vx, -p.g - p.k * s * vy
    elif p.drag == "lin":
        ax, ay = -p.k * vx, -p.g - p.k * vy
    else:
        ax, ay = np.zeros_like(vx), np.full_like(vx, -p.g)
    return {"res_x": d2[:, 0] - ax, "res_y": d2[:, 1] - ay, "vx": vx, "vy": vy,
            "ax_model": d2[:, 0], "ay_model": d2[:, 1]}


def landing(t: np.ndarray, y: np.ndarray, x: np.ndarray):
    """Primeira travessia descendente de y=0 após o modelo ter estado acima de 0.
    Devolve (T, range) por interpolação linear, ou (nan, nan) se não aterra."""
    pos = np.where(y > 0)[0]
    if pos.size == 0:
        return float("nan"), float("nan")
    i0 = pos[0]
    for i in range(i0, len(t) - 1):
        if y[i] > 0 >= y[i + 1]:
            f = y[i] / (y[i] - y[i + 1])
            return float(t[i] + f * (t[i + 1] - t[i])), float(x[i] + f * (x[i + 1] - x[i]))
    return float("nan"), float("nan")


def physical_metrics(predict, truth_T: float, truth_range: float, truth_hmax: float,
                     t_max_factor: float = 1.6, n: int = 6400) -> dict:
    """Alcance, h_max, T do modelo (mesmo critério y=0 para todos) e erros vs verdade."""
    t = np.linspace(0, t_max_factor * truth_T, n)
    xy = predict(t)
    Tm, Rm = landing(t, xy[:, 1], xy[:, 0])
    if np.isnan(Tm):
        # sem aterragem: h_max só na janela de voo verdadeira (senão um polinómio que diverge dá h_max ~1e10)
        hm = float(np.max(xy[t <= truth_T, 1]))
    else:
        hm = float(np.max(xy[t <= Tm, 1]))
    out = {"T_model": Tm, "range_model": Rm, "hmax_model": hm, "no_landing": bool(np.isnan(Tm))}
    out["err_T"] = abs(Tm - truth_T) if not np.isnan(Tm) else float("nan")
    out["err_range"] = abs(Rm - truth_range) if not np.isnan(Rm) else float("nan")
    out["err_hmax"] = abs(hm - truth_hmax)
    out["rel_err_range"] = out["err_range"] / truth_range
    out["rel_err_hmax"] = out["err_hmax"] / truth_hmax
    out["rel_err_T"] = out["err_T"] / truth_T
    return out


def impossible_flags(predict, grid: dict, p: Params) -> dict:
    """Deteta trajetórias fisicamente impossíveis na janela de voo verdadeira."""
    t = grid["t"]
    xy = predict(t)
    _, d1, _ = finite_diff(predict, t)
    E = 0.5 * (d1[:, 0] ** 2 + d1[:, 1] ** 2) + p.g * xy[:, 1]
    dE = np.gradient(E, t)
    y_min_before_end = float(np.min(xy[t < 0.97 * grid["T"], 1]))
    # premature ground: y < -0.5 m antes de 97% do voo (mas depois do arranque)
    return {
        "min_y": float(xy[:, 1].min()),
        "premature_ground": bool(y_min_before_end < -0.5),
        "max_dE_dt": float(np.max(dE[2:-2])),
        # com arrasto E tem de decrescer; sem arrasto E é constante
        "energy_gain": bool(np.max(dE[2:-2]) > 1.0) if p.drag != "none" else bool(np.max(np.abs(dE[2:-2])) > 1.0),
    }


def evaluate_model(predict, obs: dict, p: Params, grid: dict | None = None, truth: dict | None = None) -> dict:
    """Linha de métricas completa para um modelo."""
    from .simulate_projectile import truth_metrics

    grid = grid or eval_grid(p)
    truth = truth or truth_metrics(p)
    t, z = grid["t"], grid["z"]
    xy = predict(t)
    zm = zone_masks(t, obs)
    row = {}
    err = np.linalg.norm(xy - z[:, :2], axis=1)
    for name, m in zm.items():
        row[f"rmse_{name}"] = float(np.sqrt(np.mean(err[m] ** 2))) if m.any() else float("nan")
    row["rmse_all"] = float(np.sqrt(np.mean(err**2)))
    row["rmse_all_rel"] = row["rmse_all"] / truth["range"]
    # RMSE na janela observada vs nos pontos observados
    pred_obs = predict(obs["t"])
    row["rmse_fit_obs"] = float(np.sqrt(np.mean((pred_obs[:, 0] - obs["x"]) ** 2 + (pred_obs[:, 1] - obs["y"]) ** 2)))
    row.update(physical_metrics(predict, truth["T"], truth["range"], truth["hmax"]))
    res = ode_residuals(predict, t[1:-1], p)
    row["res_ode"] = float(np.sqrt(np.mean(res["res_x"] ** 2 + res["res_y"] ** 2)))
    row["res_x"] = float(np.sqrt(np.mean(res["res_x"] ** 2)))
    row["res_y"] = float(np.sqrt(np.mean(res["res_y"] ** 2)))
    row.update(impossible_flags(predict, grid, p))
    return row
