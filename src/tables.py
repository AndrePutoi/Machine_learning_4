"""Tabelas de resumo (formato da tabela do Plano §6): média ± desvio sobre as seeds."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ode_fit import ODEFitModel
from .metrics import eval_grid, evaluate_model
from .simulate_projectile import make_observations, params_from_cfg, truth_metrics
from .utils import pinn_cfg

ORDER = ["poly2", "poly5", "poly10", "spline", "mlp", "pinn", "odefit"]
NAMES = {"poly2": "Poly g2", "poly5": "Poly g5", "poly10": "Poly g10", "spline": "Spline", "mlp": "MLP (data-only)",
         "pinn": "PINN", "odefit": "ODE-fit"}


def _ms(x, fmt="{:.3g}"):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return "—"
    if len(x) == 1:
        return fmt.format(x.iloc[0])
    return f"{fmt.format(x.mean())} ± {fmt.format(x.std())}"


def odefit_rows(configs, seeds=range(5)) -> pd.DataFrame:
    """ODE-fit (k) nos mesmos dados (cheap): usado para completar a tabela principal."""
    p = params_from_cfg("quad"); grid, truth = eval_grid(p), truth_metrics(p)
    rows = []
    for reg, sig in configs:
        for s in seeds:
            obs = make_observations(reg, sig, s)
            m = ODEFitModel(p, ("k",), k_init=pinn_cfg()["k_init_factor"] * p.k).fit(obs)
            r = evaluate_model(m, obs, p, grid, truth)
            r.update(model="odefit", regime=reg, sigma=sig, seed=s, k_hat=m.k_hat, k_rel_err=abs(m.k_hat - p.k) / p.k)
            rows.append(r)
    return pd.DataFrame(rows)


def summary_table(d: dict, configs=(("R1", 0.0), ("R2", 0.2), ("R3", 0.2))) -> pd.DataFrame:
    main = d["main"]
    od = odefit_rows(configs)
    inv = d["inverse"]
    out = []
    for reg, sig in configs:
        for m in ORDER:
            if m == "odefit":
                sub = od[(od.regime == reg) & np.isclose(od.sigma, sig)]
            else:
                sub = main[(main.model == m) & (main.regime == reg) & np.isclose(main.sigma, sig)]
            if sub.empty:
                continue
            row = {"Modelo": NAMES[m], "Regime": reg, "σ": sig,
                   "RMSE interp [m]": _ms(sub.rmse_interp), "RMSE extrap [m]": _ms(sub.rmse_extrap),
                   "Erro alcance [m]": _ms(sub.err_range), "Erro h_max [m]": _ms(sub.err_hmax),
                   "Erro T [s]": _ms(sub.err_T), "‖res. EDO‖ [m/s²]": _ms(sub.res_ode)}
            nl = int(sub.no_landing.sum()) if "no_landing" in sub else 0
            row["sem aterragem"] = f"{nl}/{len(sub)}"
            if m == "odefit":
                row["k̂ (err. rel.)"] = _ms(sub.k_rel_err, "{:.2%}")
            elif m == "pinn":
                iv = inv[(inv.regime == reg) & (inv["mode"] == "k")]
                row["k̂ (err. rel.)"] = _ms(iv.k_rel_err, "{:.2%}") + " (inverso)" if len(iv) else "—"
            else:
                row["k̂ (err. rel.)"] = "—"
            out.append(row)
    return pd.DataFrame(out)
