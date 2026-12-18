"""Utilitários partilhados pelos scripts de experiências: linhas de métricas, curvas, execução paralela."""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

from .metrics import eval_grid, evaluate_model, ode_residuals
from .simulate_projectile import make_observations, truth_metrics
from .utils import METRICS_DIR, ensure_dirs, physics_cfg, regimes_cfg

NOISE_LEVELS = [0.0, 0.05, 0.2, 0.5, 1.0]


def main_configs() -> list[tuple[str, float]]:
    """(regime, sigma) usados na experiência principal + robustez ao ruído."""
    rc = regimes_cfg()
    cfgs = [("R1", 0.0)]
    for r in ("R2", "R3"):
        for s in rc["noise_levels"]:
            cfgs.append((r, float(s)))
    return cfgs


def seeds() -> list[int]:
    return list(physics_cfg()["seeds"])


def metrics_row(mdl, obs: dict, p, grid=None, truth=None, **meta) -> dict:
    grid = grid or eval_grid(p)
    truth = truth or truth_metrics(p)
    row = evaluate_model(mdl, obs, p, grid, truth)
    row.update(meta)
    row["regime"] = obs["regime"]
    row["sigma"] = obs["sigma"]
    row["seed"] = obs["seed"]
    if hasattr(mdl, "k_hat"):
        row["k_hat"] = float(mdl.k_hat)
        row["k_rel_err"] = abs(mdl.k_hat - p.k) / p.k if p.k > 0 else float("nan")
    return row


def curves_for(model, obs: dict, p, grid: dict) -> dict:
    """Curvas para figuras: predição e resíduos ao longo de t (grelha de avaliação)."""
    t = grid["t"]
    xy = model(t)
    res = ode_residuals(model, t, p)
    out = {"t": t, "x": xy[:, 0], "y": xy[:, 1], "res_x": res["res_x"], "res_y": res["res_y"],
           "vx": res["vx"], "vy": res["vy"]}
    # trajetória estendida (para mostrar divergência / y<0 / aterragem)
    te = np.linspace(0, 1.6 * grid["T"], 700)
    xe = model(te)
    out.update({"t_ext": te, "x_ext": xe[:, 0], "y_ext": xe[:, 1]})
    return out


def _init_worker():
    import torch
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"


def _safe(fn, job):
    try:
        return fn(job)
    except Exception as e:  # pragma: no cover
        traceback.print_exc()
        return {"error": f"{type(e).__name__}: {e}", "job": job}


def run_jobs(fn, jobs: list, n_proc: int | None = None, desc: str = "") -> list:
    """Executa `fn(job)` em paralelo (fork) com barra de progresso; devolve lista de resultados."""
    from tqdm import tqdm

    n_proc = n_proc or int(os.environ.get("N_PROC", 6))
    n_proc = max(1, min(n_proc, len(jobs)))
    t0 = time.time()
    if n_proc == 1:
        res = [_safe(fn, j) for j in tqdm(jobs, desc=desc, file=sys.stderr)]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(n_proc, initializer=_init_worker) as pool:
            res = list(tqdm(pool.imap(_Call(fn), jobs, chunksize=1), total=len(jobs), desc=desc, file=sys.stderr))
    print(f"[{desc}] {len(jobs)} jobs em {time.time()-t0:.0f}s", file=sys.stderr)
    errs = [r for r in res if isinstance(r, dict) and "error" in r]
    if errs:
        print(f"[{desc}] ATENÇÃO: {len(errs)} jobs falharam, p.ex. {errs[0]['error']}", file=sys.stderr)
    return res


class _Call:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, job):
        return _safe(self.fn, job)


def save_rows(rows: list[dict], name: str) -> pd.DataFrame:
    ensure_dirs()
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / f"{name}.csv", index=False)
    return df


def build_obs(regime, sigma, seed, **kw):
    return make_observations(regime, sigma, seed, **kw)
