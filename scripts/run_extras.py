"""Extras A (ODE-fit vs PINN), B (incerteza/identificabilidade de k), C (física mal especificada).

Uso: python scripts/run_extras.py [A|B|C ...]   (por defeito: todos)
 A+B partilham a varredura (σ e janela) → results/metrics/extraAB_*.csv
 B   ensemble/bootstrap/perfil          → extraB_ensemble.csv, extraB_bootstrap.json, extraB_profile.json
 C   misspecification                   → extraC.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from src.experiments import NOISE_LEVELS, metrics_row, run_jobs, save_rows, seeds
from src.metrics import eval_grid
from src.ode_fit import ODEFitModel, bootstrap_k, profile_k
from src.pinn_projectile import PINNModel
from src.simulate_projectile import make_observations, params_from_cfg, truth_metrics
from src.utils import METRICS_DIR, inverse_cfg, pinn_cfg, save_json

P = params_from_cfg("quad")
GRID, TRUTH = eval_grid(P), truth_metrics(P)
IC_INIT = (1.1 * P.v0, P.theta_deg + 5.0)
K0 = pinn_cfg()["k_init_factor"] * P.k
WINDOWS = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


# ------------------------------------------------------------------ A + B (varreduras)
def job_sweep(j):
    kind, reg, sigma, t_max, seed = j
    kw = {"t_max": t_max} if t_max is not None else {}
    obs = make_observations(reg, sigma, seed, **kw)
    rows = []
    pm = PINNModel(seed, cfg=inverse_cfg(), learn_k=True, k_init=K0).fit(obs)
    rows.append(metrics_row(pm, obs, P, GRID, TRUTH, model="pinn", sweep=kind, t_max=obs["t_max"],
                            train_time=pm.train_time))
    om = ODEFitModel(P, ("k",), k_init=K0).fit(obs)
    rows.append(metrics_row(om, obs, P, GRID, TRUTH, model="odefit", sweep=kind, t_max=obs["t_max"],
                            train_time=om.fit_time, k_std_lin=om.k_std_lin))
    oj = ODEFitModel(P, ("k", "v0", "theta"), k_init=K0, ic_init=IC_INIT).fit(obs)
    rows.append(metrics_row(oj, obs, P, GRID, TRUTH, model="odefit_joint", sweep=kind, t_max=obs["t_max"],
                            train_time=oj.fit_time, k_std_lin=oj.k_std_lin, v0_hat=oj.v0_hat, theta_hat=oj.theta_hat))
    return rows


def run_AB():
    jobs = [("noise", r, s, None, sd) for r in ("R2", "R3") for s in NOISE_LEVELS for sd in seeds()]
    jobs += [("window", "R3", 0.2, w, sd) for w in WINDOWS for sd in seeds()]
    out = run_jobs(job_sweep, jobs, desc="extraAB")
    rows = [r for o in out if isinstance(o, list) for r in o]
    df = save_rows(rows, "extraAB_sweeps")
    print(df.groupby(["sweep", "regime", "model", "sigma", "t_max"])["k_hat"].agg(["mean", "std"]).round(5).to_string())


# ------------------------------------------------------------------ B (ensemble, bootstrap, perfil)
def job_ens(j):
    reg, seed_init = j
    obs = make_observations(reg, 0.2, 0)  # mesmos dados, inicializações diferentes
    pm = PINNModel(seed_init, cfg=inverse_cfg(), learn_k=True, k_init=K0).fit(obs)
    return metrics_row(pm, obs, P, GRID, TRUTH, model="pinn", ens_seed=seed_init)


def run_B():
    out = run_jobs(job_ens, [(r, s) for r in ("R2", "R3") for s in seeds()], desc="extraB-ens")
    df = save_rows([r for r in out if "error" not in r], "extraB_ensemble")
    print(df.groupby("regime")["k_hat"].agg(["mean", "std"]))
    boot, prof = {}, {}
    kgrid = np.linspace(0.001, 0.012, 56)
    for reg in ("R2", "R3"):
        obs = make_observations(reg, 0.2, 0)
        b = bootstrap_k(obs, B=200, seed=0, p_nom=P, k_init=K0)
        boot[reg] = b.tolist()
        prof[reg] = {"k": kgrid.tolist(),
                     "rss_fixed_ic": profile_k(obs, kgrid, (), P).tolist(),
                     "rss_free_ic": profile_k(obs, kgrid, ("v0", "theta"), P).tolist(),
                     "n": len(obs["t"]), "sigma": 0.2}
        print(reg, "bootstrap k: %.5f ± %.5f (n=%d)" % (b.mean(), b.std(), len(b)))
    save_json(boot, METRICS_DIR / "extraB_bootstrap.json")
    save_json(prof, METRICS_DIR / "extraB_profile.json")


# ------------------------------------------------------------------ C (misspecification)
K_INIT_PHYS = {"quad": K0, "lin": 0.1, "none": 0.0}


def job_C(j):
    data_drag, reg, sigma, physics, seed = j
    pt = params_from_cfg(data_drag)              # física verdadeira dos dados
    grid, truth = eval_grid(pt), truth_metrics(pt)
    obs = make_observations(reg, sigma, seed, p=pt)
    pm = PINNModel(seed, cfg=inverse_cfg(), physics=physics, learn_k=physics != "none", k_init=K_INIT_PHYS[physics] or None,
                   p_nom=pt).fit(obs)
    row = metrics_row(pm, obs, pt, grid, truth, model=f"pinn_{physics}", data_drag=data_drag, physics=physics,
                      k_hat_eff=float(pm.k_hat) if physics != "none" else 0.0,
                      final_data=pm.final["data"], final_ode=pm.final["ode"], train_time=pm.train_time)
    return row


def run_C():
    jobs = [(dd, r, s, ph, sd) for dd in ("quad", "lin") for r in ("R2", "R3") for s in (0.05, 0.2)
            for ph in ("none", "lin", "quad") for sd in seeds()[:3]]
    rows = [r for r in run_jobs(job_C, jobs, desc="extraC") if "error" not in r]
    df = save_rows(rows, "extraC")
    print(df.groupby(["data_drag", "regime", "sigma", "physics"])[["rmse_fit_obs", "rmse_extrap", "k_hat_eff"]].mean().round(4).to_string())


if __name__ == "__main__":
    which = set(a.upper() for a in sys.argv[1:]) or {"A", "B", "C"}
    if which & {"A", "AB"}:
        run_AB()
    if "B" in which:
        run_B()
    if "C" in which:
        run_C()
