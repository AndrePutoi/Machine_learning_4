"""Baselines data-only (poly 2/5/10, spline, MLP) em R1/R2/R3 × σ × 5 seeds."""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classical_models import fit_classical
from src.experiments import curves_for, main_configs, metrics_row, run_jobs, save_rows, seeds
from src.metrics import eval_grid
from src.simulate_projectile import make_observations, params_from_cfg, truth_metrics
from src.utils import MODELS_DIR, ensure_dirs

P = params_from_cfg("quad")
GRID, TRUTH = eval_grid(P), truth_metrics(P)


def job(j):
    reg, sig, seed = j
    obs = make_observations(reg, sig, seed)
    models = fit_classical(obs, seed=seed)
    rows, curves = [], {}
    for name, m in models.items():
        rows.append(metrics_row(m, obs, P, GRID, TRUTH, model=name))
        if seed == 0:
            curves[name] = curves_for(m, obs, P, GRID)
    return {"rows": rows, "curves": curves, "key": f"{reg}_s{sig}"}


if __name__ == "__main__":
    ensure_dirs()
    jobs = [(r, s, sd) for r, s in main_configs() for sd in seeds()]
    out = run_jobs(job, jobs, desc="baselines")
    rows = [r for o in out if "rows" in o for r in o["rows"]]
    df = save_rows(rows, "baselines")
    curves = {o["key"]: o["curves"] for o in out if "curves" in o and o["curves"]}
    with open(MODELS_DIR / "baseline_curves_seed0.pkl", "wb") as f:
        pickle.dump(curves, f)
    print(df.groupby(["regime", "sigma", "model"])[["rmse_interp", "rmse_extrap", "res_ode"]].mean().round(3).to_string())
