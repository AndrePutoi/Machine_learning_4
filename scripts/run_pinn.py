"""PINN (problema direto, k conhecido) em R1/R2/R3 × σ × 5 seeds."""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from src.experiments import curves_for, main_configs, metrics_row, run_jobs, save_rows, seeds
from src.metrics import eval_grid
from src.pinn_projectile import PINNModel
from src.simulate_projectile import make_observations, params_from_cfg, truth_metrics
from src.utils import METRICS_DIR, MODELS_DIR, ensure_dirs, save_json

P = params_from_cfg("quad")
GRID, TRUTH = eval_grid(P), truth_metrics(P)


def job(j):
    reg, sig, seed = j
    obs = make_observations(reg, sig, seed)
    m = PINNModel(seed).fit(obs)
    kin = m.kinematic_residual(GRID["t"][1:-1])
    row = metrics_row(m, obs, P, GRID, TRUTH, model="pinn", train_time=m.train_time,
                      res_kin=float(np.sqrt(np.mean(kin**2))), final_data=m.final["data"], final_ode=m.final["ode"])
    out = {"row": row, "key": f"{reg}_s{sig}", "seed": seed}
    if seed == 0:
        out["curves"] = curves_for(m, obs, P, GRID)
        out["history"] = m.history
        torch.save(m.net.state_dict(), MODELS_DIR / f"pinn_{reg}_s{sig}_seed0.pt")
    return out


if __name__ == "__main__":
    ensure_dirs()
    jobs = [(r, s, sd) for r, s in main_configs() for sd in seeds()]
    out = run_jobs(job, jobs, desc="pinn")
    ok = [o for o in out if "row" in o]
    df = save_rows([o["row"] for o in ok], "pinn")
    curves = {o["key"]: o["curves"] for o in ok if "curves" in o}
    with open(MODELS_DIR / "pinn_curves_seed0.pkl", "wb") as f:
        pickle.dump(curves, f)
    save_json({o["key"]: o["history"] for o in ok if "history" in o}, METRICS_DIR / "pinn_history.json")
    print(df.groupby(["regime", "sigma"])[["rmse_interp", "rmse_extrap", "res_ode", "train_time"]].mean().round(3).to_string())
