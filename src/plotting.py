"""Figuras reutilizáveis (mesmo estilo para todo o projeto). Cada função devolve a Figure e, se `save`, grava em results/figures."""
from __future__ import annotations

import pickle


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .simulate_projectile import make_observations, params_from_cfg, true_trajectory
from .utils import FIG_DIR, METRICS_DIR, MODELS_DIR, load_json

# paleta Okabe-Ito (daltónico-segura)
COL = {"truth": "#000000", "obs": "#7f7f7f", "poly2": "#E69F00", "poly5": "#D55E00", "poly10": "#CC79A7",
       "spline": "#56B4E9", "mlp": "#009E73", "pinn": "#0072B2", "odefit": "#F0E442", "odefit_joint": "#8c6d1f",
       "pinn_inv": "#0072B2"}
LABEL = {"poly2": "Poly g2", "poly5": "Poly g5", "poly10": "Poly g10", "spline": "Spline", "mlp": "MLP (data-only)",
         "pinn": "PINN", "odefit": "ODE-fit (k)", "odefit_joint": "ODE-fit (k,v0,θ)"}
CLASSICAL = ["poly2", "poly5", "poly10", "spline", "mlp"]
ALL_MODELS = CLASSICAL + ["pinn"]
REG_TITLE = {"R1": "R1 — denso, limpo (σ=0)", "R2": "R2 — esparso, ruidoso, lacuna (σ=0.2)",
             "R3": "R3 — só janela inicial t≤1.5 s (σ=0.2)"}

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.fontsize": 8, "axes.titlesize": 10, "font.size": 9})


def _save(fig, name, save):
    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", dpi=130)
        fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    return fig


def load_all() -> dict:
    d = {}
    for n in ("baselines", "pinn", "ablation_lambda", "inverse", "extraAB_sweeps", "extraB_ensemble", "extraC"):
        f = METRICS_DIR / f"{n}.csv"
        d[n] = pd.read_csv(f) if f.exists() else None
    d["main"] = pd.concat([d["baselines"], d["pinn"]], ignore_index=True)
    d["curves"] = {}
    for n in ("baseline_curves_seed0", "pinn_curves_seed0"):
        f = MODELS_DIR / f"{n}.pkl"
        if f.exists():
            with open(f, "rb") as fh:
                for k, v in pickle.load(fh).items():
                    d["curves"].setdefault(k, {})
                    d["curves"][k].update(v if n.startswith("baseline") else {"pinn": v})
    return d


def agg(df, by, cols):
    g = df.groupby(by)[cols].agg(["mean", "std"])
    return g


def fig_regimes(save=True):
    p = params_from_cfg("quad")
    tr = true_trajectory(p, 500)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
    for a, (r, s) in zip(ax, (("R1", 0.0), ("R2", 0.2), ("R3", 0.2))):
        o = make_observations(r, s, 0)
        a.plot(tr["z"][:, 0], tr["z"][:, 1], color=COL["truth"], lw=1.5, label="verdade")
        a.scatter(o["x"], o["y"], s=10 if r != "R1" else 3, color="#D55E00", zorder=3, label=f"obs ({len(o['t'])} pts)")
        a.set_title(REG_TITLE[r]); a.set_xlabel("x [m]")
        a.set_ylim(-3, 28)
        a.legend(loc="upper right")
    ax[0].set_ylabel("y [m]")
    fig.tight_layout()
    return _save(fig, "regimes", save)


def fig_comparison(d, sigma=0.2, models=None, save=True, name="comparison_regimes"):
    models = models or ALL_MODELS
    p = params_from_cfg("quad")
    tr = true_trajectory(p, 500)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for a, r in zip(ax, ("R1", "R2", "R3")):
        s = 0.0 if r == "R1" else sigma
        o = make_observations(r, s, 0)
        a.plot(tr["z"][:, 0], tr["z"][:, 1], color=COL["truth"], lw=2.4, label="verdade", zorder=5)
        a.scatter(o["x"], o["y"], s=12 if r != "R1" else 3, color="#7f7f7f", zorder=6, label="observações")
        cur = d["curves"].get(f"{r}_s{s}", {})
        for m in models:
            if m in cur:
                c = cur[m]
                a.plot(c["x_ext"], c["y_ext"], color=COL[m], lw=1.4 if m != "pinn" else 2.0, label=LABEL[m],
                       ls="-" if m == "pinn" else "--", zorder=4 if m == "pinn" else 3)
        a.set_ylim(-8, 32); a.set_xlim(-3, 100)
        a.set_title(REG_TITLE[r] if r != "R1" else REG_TITLE[r]); a.set_xlabel("x [m]")
    ax[0].set_ylabel("y [m]"); ax[0].legend(loc="upper right", ncol=2)
    fig.tight_layout()
    return _save(fig, name, save)


def fig_interp_extrap(d, save=True):
    m = d["main"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for a, (r, s, col, ttl) in zip(ax, (("R1", 0.0, "rmse_interp", "R1: RMSE interp (σ=0)"),
                                        ("R2", 0.2, "rmse_interp", "R2: RMSE interp (σ=0.2)"),
                                        ("R3", 0.2, None, "R3: interp vs extrap (σ=0.2)"))):
        sub = m[(m.regime == r) & (np.isclose(m.sigma, s))]
        x = np.arange(len(ALL_MODELS))
        if col:
            mu = [sub[sub.model == k][col].mean() for k in ALL_MODELS]
            sd = [sub[sub.model == k][col].std() for k in ALL_MODELS]
            a.bar(x, mu, yerr=sd, color=[COL[k] for k in ALL_MODELS], capsize=3)
        else:
            w = 0.38
            for i, (c, hatch) in enumerate((("rmse_interp", ""), ("rmse_extrap", "//"))):
                mu = [sub[sub.model == k][c].mean() for k in ALL_MODELS]
                sd = [sub[sub.model == k][c].std() for k in ALL_MODELS]
                a.bar(x + (i - 0.5) * w, mu, w, yerr=sd, color=[COL[k] for k in ALL_MODELS], hatch=hatch,
                      edgecolor="white", capsize=2, label=["interp", "extrap"][i])
            a.legend(["interp (cheio)", "extrap (riscado)"], loc="upper left")
        a.set_yscale("log"); a.set_xticks(x); a.set_xticklabels([LABEL[k] for k in ALL_MODELS], rotation=30, ha="right")
        a.set_ylabel("RMSE [m]"); a.set_title(ttl)
    fig.tight_layout()
    return _save(fig, "interp_vs_extrap", save)


def fig_noise(d, save=True):
    m = d["main"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    spec = (("R2", "rmse_interp", "R2: RMSE interp (inclui lacuna)"), ("R3", "rmse_interp", "R3: RMSE interp"),
            ("R3", "rmse_extrap", "R3: RMSE extrap"))
    for a, (r, c, ttl) in zip(ax, spec):
        for k in ALL_MODELS:
            sub = m[(m.regime == r) & (m.model == k)]
            g = sub.groupby("sigma")[c].agg(["mean", "std"]).reset_index()
            g = g[g.sigma > 0] if False else g
            xs = np.where(g.sigma == 0, 0.01, g.sigma)
            a.errorbar(xs, g["mean"], g["std"], color=COL[k], marker="o", ms=3, lw=1.5, capsize=2,
                       label=LABEL[k], zorder=5 if k == "pinn" else 3)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("σ [m]  (σ=0 desenhado em 0.01)")
        a.set_ylabel("RMSE [m] (média ± desvio, 5 seeds)"); a.set_title(ttl)
    ax[0].legend(ncol=2)
    fig.tight_layout()
    return _save(fig, "noise_robustness", save)


def fig_residuals(d, regime="R3", sigma=0.2, save=True):
    cur = d["curves"][f"{regime}_s{sigma}"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharex=True)
    for k in ALL_MODELS:
        if k not in cur: continue
        c = cur[k]
        for a, key, lab in zip(ax, ("res_x", "res_y"), ("|ẍ + k|v|ẋ|  [m/s²]", "|ÿ + g + k|v|ẏ|  [m/s²]")):
            a.plot(c["t"], np.abs(c[key]) + 1e-12, color=COL[k], lw=1.6 if k == "pinn" else 1.1, label=LABEL[k])
            a.set_ylabel(lab)
    o = make_observations(regime, sigma, 0)
    for a in ax:
        a.set_yscale("log"); a.set_xlabel("t [s]"); a.set_ylim(1e-4, 1e6)
        a.axvline(o["t"].max(), color="k", ls=":", lw=1); a.text(o["t"].max(), 2e-4, " fim das obs", fontsize=7)
    ax[0].set_title(f"Resíduos das EDOs ao longo de t — {REG_TITLE[regime]}")
    ax[0].legend(ncol=2)
    fig.tight_layout()
    return _save(fig, f"residuals_{regime}", save)


def fig_impossible(d, save=True):
    """Trajetórias fisicamente impossíveis: y<0 precoce, energia a crescer, ax≠0."""
    p = params_from_cfg("quad"); tr = true_trajectory(p, 500)
    cur = d["curves"]["R3_s0.2"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    # (a) y<0 antes do fim do voo e/ou divergência
    for k in ("poly2", "poly5", "spline", "mlp", "pinn"):
        c = cur[k]
        ax[0].plot(c["t_ext"], c["y_ext"], color=COL[k], label=LABEL[k], lw=1.5 if k != "pinn" else 2.2)
    ax[0].plot(tr["t"], tr["z"][:, 1], "k", lw=2, label="verdade"); ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylim(-60, 40); ax[0].set_xlim(0, 6.4); ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("y [m]")
    ax[0].set_title("(a) y(t): data-only divergem / aterram tarde ou cedo"); ax[0].legend(ncol=2)
    # (b) energia mecânica específica
    for k in ("poly2", "poly5", "spline", "mlp", "pinn"):
        c = cur[k]
        E = 0.5 * (c["vx"] ** 2 + c["vy"] ** 2) + p.g * c["y"]
        ax[1].plot(c["t"], E, color=COL[k], label=LABEL[k], lw=1.5 if k != "pinn" else 2.2)
    E0 = 0.5 * (tr["z"][:, 2] ** 2 + tr["z"][:, 3] ** 2) + p.g * tr["z"][:, 1]
    ax[1].plot(tr["t"], E0, "k", lw=2, label="verdade (decresce)")
    ax[1].set_ylim(0, 1500); ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("E = v²/2 + g·y  [J/kg]")
    ax[1].set_title("(b) energia: não deve crescer com k>0")
    # (c) a_x: com k>0, a_x<0 sempre
    for k in ("poly2", "poly5", "spline", "mlp", "pinn"):
        c = cur[k]
        ax[2].plot(c["t"], c["res_x"], color=COL[k], label=LABEL[k], lw=1.5 if k != "pinn" else 2.2)
    ax[2].set_ylim(-30, 30); ax[2].axhline(0, color="k", lw=0.6)
    ax[2].set_xlabel("t [s]"); ax[2].set_ylabel("resíduo ẍ + k|v|ẋ [m/s²]"); ax[2].set_title("(c) violação da EDO em x (ax≠−k|v|vx)")
    fig.tight_layout()
    return _save(fig, "impossible_trajectories", save)


def fig_loss_curves(save=True):
    h = load_json(METRICS_DIR / "pinn_history.json")
    keys = [k for k in ("R1_s0.0", "R2_s0.2", "R3_s0.2") if k in h]
    fig, ax = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 3.4), sharey=True)
    for a, k in zip(np.atleast_1d(ax), keys):
        e = np.array(h[k]["epoch"])
        a.plot(e, h[k]["data"], label="L_data", color="#D55E00")
        a.plot(e, np.array(h[k]["ode"]), label="L_ode (escalada)", color="#0072B2")
        a.plot(e, h[k]["loss"], label="L total (λ=1)", color="k", lw=1)
        a.set_yscale("log"); a.set_xlabel("época (Adam → L-BFGS no fim)"); a.set_title(REG_TITLE[k[:2]])
    np.atleast_1d(ax)[0].set_ylabel("loss"); np.atleast_1d(ax)[0].legend()
    fig.tight_layout()
    return _save(fig, "pinn_loss_curves", save)


def fig_ablation(d, save=True):
    df = d["ablation_lambda"]
    full = df[df.colloc == "full"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    for r, col, ls in (("R2", "#009E73", "-"), ("R3", "#D55E00", "-")):
        for a, c, ttl in zip(ax, ("rmse_interp", "rmse_extrap", "res_ode"), ("RMSE interp [m]", "RMSE extrap [m]", "‖res. EDO‖ [m/s²]")):
            if r == "R2" and c == "rmse_extrap":
                continue
            g = full[full.regime == r].groupby("lam")[c].agg(["mean", "std"]).reset_index()
            a.errorbar(g.lam.replace(0.0, 1e-4), g["mean"], g["std"], marker="o", color=col, capsize=3, label=r)
            a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("λ_phys  (0 desenhado em 1e-4)"); a.set_title(ttl)
    ax[0].legend()
    fig.tight_layout()
    return _save(fig, "ablation_lambda", save)


def fig_inverse(d, save=True):
    df = d["inverse"]
    h = load_json(METRICS_DIR / "inverse_k_history.json")
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.7))
    p = params_from_cfg("quad")
    cols = {"R1": "#0072B2", "R2": "#009E73", "R3": "#D55E00"}
    for r in ("R1", "R2", "R3"):
        for sd in range(5):
            key = f"{r}_s{0.0 if r == 'R1' else 0.2}_k_seed{sd}"
            if key in h:
                ax[0].plot(h[key]["epoch"], h[key]["k"], color=cols[r], alpha=0.7, label=r if sd == 0 else None)
    ax[0].axhline(p.k, color="k", ls="--", label="k verdadeiro"); ax[0].set_yscale("log")
    ax[0].set_xlabel("época"); ax[0].set_ylabel("k̂"); ax[0].set_title("Convergência de k̂ (k0 = 10·k)"); ax[0].legend()
    for a, mode, ttl in ((ax[1], "k", "k̂ final (só k treinável)"), (ax[2], "k_v0_theta", "k̂ final (k, v0, θ treináveis)")):
        for i, r in enumerate(("R1", "R2", "R3")):
            v = df[(df.regime == r) & (df["mode"] == mode)].k_hat.values
            a.scatter(np.full_like(v, i) + np.linspace(-.1, .1, len(v)), v, color=cols[r], s=25)
            a.errorbar([i], [v.mean()], [v.std()], color="k", capsize=5, lw=1.5)
        a.axhline(p.k, color="k", ls="--"); a.set_xticks(range(3)); a.set_xticklabels(["R1", "R2", "R3"]); a.set_title(ttl)
    ax[1].set_ylabel("k̂")
    fig.tight_layout()
    return _save(fig, "inverse_k", save)


def fig_extraA(d, save=True):
    df = d["extraAB_sweeps"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    nz = df[df.sweep == "noise"]
    for a, r in zip(ax[:2], ("R2", "R3")):
        for m in ("pinn", "odefit", "odefit_joint"):
            g = nz[(nz.regime == r) & (nz.model == m)].groupby("sigma")["k_rel_err"].agg(["mean", "std"]).reset_index()
            a.errorbar(np.where(g.sigma == 0, 0.01, g.sigma), g["mean"], g["std"], marker="o", capsize=2, color=COL[m],
                       label=LABEL[m])
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("σ [m]"); a.set_ylabel("erro relativo de k̂")
        a.set_title(f"{r}: erro de k̂ vs ruído")
    ax[0].legend()
    t = nz.groupby("model")["train_time"].mean().reindex(["pinn", "odefit", "odefit_joint"])
    ax[2].bar([LABEL[m] for m in t.index], t.values, color=[COL[m] for m in t.index]); ax[2].set_yscale("log")
    ax[2].set_ylabel("tempo médio por ajuste [s]"); ax[2].set_title("Custo computacional")
    ax[2].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return _save(fig, "extraA_odefit_vs_pinn", save)


def fig_extraB(d, save=True):
    df = d["extraAB_sweeps"]
    boot = load_json(METRICS_DIR / "extraB_bootstrap.json")
    prof = load_json(METRICS_DIR / "extraB_profile.json")
    p = params_from_cfg("quad")
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    nz = df[df.sweep == "noise"]
    for m in ("pinn", "odefit"):
        for r, ls in (("R2", "-"), ("R3", "--")):
            g = nz[(nz.regime == r) & (nz.model == m)].groupby("sigma")["k_hat"].std().reset_index()
            ax[0, 0].plot(np.where(g.sigma == 0, 0.01, g.sigma), g.k_hat / p.k, ls=ls, marker="o", color=COL[m],
                          label=f"{LABEL[m]} {r}")
    ax[0, 0].set_xscale("log"); ax[0, 0].set_yscale("log"); ax[0, 0].set_xlabel("σ [m]")
    ax[0, 0].set_ylabel("σ(k̂)/k  (5 seeds)"); ax[0, 0].set_title("Incerteza de k̂ vs ruído"); ax[0, 0].legend()
    w = df[df.sweep == "window"]
    for m in ("pinn", "odefit"):
        g = w[w.model == m].groupby("t_max")["k_hat"].agg(["mean", "std"]).reset_index()
        ax[0, 1].errorbar(g.t_max, g["mean"], g["std"], marker="o", capsize=3, color=COL[m], label=LABEL[m])
    ax[0, 1].axhline(p.k, color="k", ls="--"); ax[0, 1].set_xlabel("janela de treino t_max [s]"); ax[0, 1].set_ylabel("k̂")
    ax[0, 1].set_title("k̂ vs comprimento da janela (R3, σ=0.2)"); ax[0, 1].legend()
    for r, c in (("R2", "#009E73"), ("R3", "#D55E00")):
        ax[1, 0].hist(boot[r], bins=25, alpha=0.6, color=c, label=f"{r}: {np.mean(boot[r]):.5f} ± {np.std(boot[r]):.5f}")
    ax[1, 0].axvline(p.k, color="k", ls="--"); ax[1, 0].set_xlabel("k̂ (bootstrap do ODE-fit)"); ax[1, 0].legend()
    ax[1, 0].set_title("Bootstrap do ODE-fit (200 reamostragens)")
    for r, c in (("R2", "#009E73"), ("R3", "#D55E00")):
        k = np.array(prof[r]["k"]); s2 = prof[r]["sigma"] ** 2
        for key, ls in (("rss_fixed_ic", "-"), ("rss_free_ic", "--")):
            chi = np.array(prof[r][key]) / s2
            ax[1, 1].plot(k, chi - chi.min(), color=c, ls=ls, label=f"{r} {'IC fixas' if ls=='-' else 'v0,θ livres'}")
    ax[1, 1].axhline(1, color="gray", ls=":"); ax[1, 1].set_ylim(0, 25)
    ax[1, 1].axvline(p.k, color="k", ls="--"); ax[1, 1].set_xlabel("k"); ax[1, 1].set_ylabel("Δχ² = ΔRSS/σ²")
    ax[1, 1].set_title("Perfil de verosimilhança de k (Δχ²=1 ↔ 1σ)"); ax[1, 1].legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, "extraB_uncertainty", save)


def fig_extraC(d, save=True):
    df = d["extraC"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    phys = ["none", "lin", "quad"]
    pc = {"none": "#7f7f7f", "lin": "#E69F00", "quad": "#0072B2"}
    for a, c, ttl in zip(ax, ("rmse_fit_obs", "rmse_extrap", "res_ode"),
                         ("RMSE nos pontos observados (critério de seleção)", "RMSE extrapolação [m]", "‖res. EDO verdadeira‖ [m/s²]")):
        cats, xs = [], []
        i = 0
        for dd in ("quad", "lin"):
            for r in ("R2", "R3"):
                if c == "rmse_extrap" and r == "R2":
                    continue
                for j, ph in enumerate(phys):
                    sub = df[(df.data_drag == dd) & (df.regime == r) & (np.isclose(df.sigma, 0.2)) & (df.physics == ph)][c]
                    a.bar(i + j * 0.27, sub.mean(), 0.25, yerr=sub.std(), color=pc[ph], capsize=2,
                          label=f"PINN {ph}" if i == 0 else None)
                cats.append(f"dados {dd}\n{r}"); xs.append(i + 0.27); i += 1
        a.set_xticks(xs); a.set_xticklabels(cats, fontsize=7); a.set_yscale("log"); a.set_title(ttl, fontsize=9)
    ax[0].legend()
    fig.tight_layout()
    return _save(fig, "extraC_misspecification", save)
