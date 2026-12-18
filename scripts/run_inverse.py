"""Problema inverso: estimar k (e opcionalmente v0, θ) com PINN; inicialização errada k0 = 10 k_real."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments import metrics_row, run_jobs, save_rows, seeds
from src.metrics import eval_grid
from src.pinn_projectile import PINNModel
from src.simulate_projectile import make_observations, params_from_cfg, truth_metrics
from src.utils import METRICS_DIR, inverse_cfg, pinn_cfg, save_json

P = params_from_cfg("quad")
GRID, TRUTH = eval_grid(P), truth_metrics(P)
IC_INIT = (1.1 * P.v0, P.theta_deg + 5.0)  # v0 +10 %, θ +5°


def job(j):
    reg, sigma, mode, seed = j
    obs = make_observations(reg, sigma, seed)
    cfg = pinn_cfg()
    k0 = cfg["k_init_factor"] * P.k
    joint = mode == "k_v0_theta"
    m = PINNModel(seed, cfg=inverse_cfg(), learn_k=True, learn_ic=joint, k_init=k0, ic_init=IC_INIT if joint else None).fit(obs)
    row = metrics_row(m, obs, P, GRID, TRUTH, model="pinn_inv", mode=mode, train_time=m.train_time,
                      v0_hat=m.v0_hat, theta_hat=m.theta_hat, final_data=m.final["data"], final_ode=m.final["ode"])
    row["v0_rel_err"] = abs(m.v0_hat - P.v0) / P.v0
    row["theta_rel_err"] = abs(m.theta_hat - P.theta_deg) / P.theta_deg
    return {"row": row, "hist": {"epoch": m.history["epoch"], "k": m.history["k"]},
            "key": f"{reg}_s{sigma}_{mode}_seed{seed}"}


if __name__ == "__main__":
    jobs = [(r, s, mode, sd) for (r, s) in (("R1", 0.0), ("R2", 0.2), ("R3", 0.2))
            for mode in ("k", "k_v0_theta") for sd in seeds()]
    out = [o for o in run_jobs(job, jobs, desc="inverse") if "row" in o]
    df = save_rows([o["row"] for o in out], "inverse")
    save_json({o["key"]: o["hist"] for o in out}, METRICS_DIR / "inverse_k_history.json")
    print(df.groupby(["regime", "mode"])[["k_hat", "k_rel_err", "v0_hat", "theta_hat", "rmse_extrap"]].agg(["mean", "std"]).round(5).to_string())
