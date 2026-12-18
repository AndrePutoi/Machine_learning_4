"""Gera verdade-terreno (data/raw) e observações por regime/σ/seed (data/processed)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from src.experiments import main_configs, seeds
from src.simulate_projectile import make_observations, params_from_cfg, save_dataset, true_trajectory, truth_metrics
from src.utils import DATA_PROC, DATA_RAW, ensure_dirs, save_json

ensure_dirs()
summ = {}
for drag in ("quad", "lin", "none"):
    p = params_from_cfg(drag)
    tr = true_trajectory(p, 1000)
    np.savez(DATA_RAW / f"truth_{drag}.npz", t=tr["t"], z=tr["z"], T=tr["T"])
    summ[drag] = truth_metrics(p)
save_json(summ, DATA_RAW / "truth_metrics.json")
print("Verdade-terreno:", json.dumps(summ, indent=1))

n = 0
for reg, sig in main_configs():
    for s in seeds():
        obs = make_observations(reg, sig, s)
        save_dataset(obs, DATA_PROC / f"{reg}_sigma{sig}_seed{s}.npz")
        if s == 0:
            pd.DataFrame({k: obs[k] for k in ("t", "x", "y", "x_clean", "y_clean")}).to_csv(
                DATA_PROC / f"{reg}_sigma{sig}_seed0.csv", index=False)
        n += 1
print(f"{n} datasets guardados em {DATA_PROC}")
