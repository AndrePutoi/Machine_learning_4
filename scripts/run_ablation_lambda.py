"""Ablação do peso da física λ_phys ∈ {0,1e-3,1e-2,1e-1,1,10} (R2 e R3, σ=0.2) + ablação da colocação."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments import metrics_row, run_jobs, save_rows, seeds
from src.metrics import eval_grid
from src.pinn_projectile import PINNModel
from src.simulate_projectile import make_observations, params_from_cfg, truth_metrics

LAMBDAS = [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
P = params_from_cfg("quad")
GRID, TRUTH = eval_grid(P), truth_metrics(P)


def job(j):
    reg, lam, colloc, seed = j
    obs = make_observations(reg, 0.2, seed)
    m = PINNModel(seed, lambda_phys=lam, colloc=colloc).fit(obs)
    return metrics_row(m, obs, P, GRID, TRUTH, model="pinn", lam=lam, colloc=colloc, train_time=m.train_time,
                       final_data=m.final["data"], final_ode=m.final["ode"])


if __name__ == "__main__":
    jobs = [(r, l, "full", s) for r in ("R2", "R3") for l in LAMBDAS for s in seeds()]
    # bónus: colocação só dentro da janela observada (λ=1)
    jobs += [(r, 1.0, "inside", s) for r in ("R2", "R3") for s in seeds()]
    rows = [r for r in run_jobs(job, jobs, desc="ablation") if "error" not in r]
    df = save_rows(rows, "ablation_lambda")
    print(df.groupby(["regime", "colloc", "lam"])[["rmse_interp", "rmse_extrap", "res_ode"]].mean().round(4).to_string())
