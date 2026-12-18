"""Utilitários: seeds, device, I/O, configs, logging."""
from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
METRICS_DIR = RESULTS / "metrics"
MODELS_DIR = RESULTS / "models"
FIG_DIR = RESULTS / "figures"
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"


def load_yaml(name: str) -> dict:
    with open(CONFIGS / name) as f:
        return yaml.safe_load(f)


def physics_cfg() -> dict:
    return load_yaml("physics.yaml")


def regimes_cfg() -> dict:
    return load_yaml("regimes.yaml")


def pinn_cfg() -> dict:
    return load_yaml("pinn.yaml")


def inverse_cfg() -> dict:
    """Config da PINN para o modo inverso: aquecimento da física + lr maior nos parâmetros físicos."""
    c = pinn_cfg()
    c["phys_warmup"] = c["inv_phys_warmup"]
    c["lr_param_mult"] = c["inv_lr_param_mult"]
    return c


def set_seed(seed: int) -> None:
    """Fixa todas as sementes (python, numpy, torch)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def get_device():
    """CPU por defeito: as redes são minúsculas e float64 em CPU é mais rápido/determinístico."""
    import torch

    return torch.device("cpu")


def ensure_dirs() -> None:
    for d in (METRICS_DIR, MODELS_DIR, FIG_DIR, DATA_RAW, DATA_PROC):
        d.mkdir(parents=True, exist_ok=True)


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def load_json(path):
    with open(path) as f:
        return json.load(f)


def get_logger(name: str = "pinn") -> logging.Logger:
    log = logging.getLogger(name)
    if not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        log.addHandler(h)
        log.setLevel(os.environ.get("LOGLEVEL", "INFO"))
    return log
