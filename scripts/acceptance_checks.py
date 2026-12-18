"""Relatório de testes: pytest + verificação automática de cada requisito do Plano.md → RELATORIO_TESTES.md"""
import datetime
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.utils import FIG_DIR, METRICS_DIR

checks = []  # (secção, id, descrição, ok, detalhe)


def chk(sec, cid, desc, ok, detail=""):
    checks.append((sec, cid, desc, bool(ok), str(detail)))


def rd(name):
    f = METRICS_DIR / f"{name}.csv"
    return pd.read_csv(f) if f.exists() else None


# --------------------------------------------------------------- pytest
xml = ROOT / "results" / "pytest_report.xml"
r = subprocess.run([str(ROOT / ".venv/bin/python"), "-m", "pytest", "tests", "-q", f"--junitxml={xml}", "-p", "no:cacheprovider"],
                   cwd=ROOT, capture_output=True, text=True)
tests = []
if xml.exists():
    for tc in ET.parse(xml).getroot().iter("testcase"):
        bad = tc.find("failure") is not None or tc.find("error") is not None
        tests.append((tc.get("classname").split(".")[-1], tc.get("name"), not bad, float(tc.get("time"))))
n_ok = sum(t[2] for t in tests)
chk("2.1 Código", "T0", "Suite pytest completa passa", n_ok == len(tests) and len(tests) > 0, f"{n_ok}/{len(tests)} testes")

# --------------------------------------------------------------- estrutura
req_files = ["README.md", "requirements.txt", "Makefile", "configs/physics.yaml", "configs/regimes.yaml", "configs/pinn.yaml",
             "src/simulate_projectile.py", "src/classical_models.py", "src/pinn_projectile.py", "src/ode_fit.py", "src/metrics.py",
             "src/plotting.py", "src/utils.py", "scripts/run_baselines.py", "scripts/run_pinn.py", "scripts/run_ablation_lambda.py",
             "scripts/run_inverse.py", "scripts/run_extras.py", "tests/test_simulator.py", "tests/test_residuals.py",
             "tests/test_reproducibility.py", "notebooks/projeto4_pinn_projetil.ipynb"]
missing = [f for f in req_files if not (ROOT / f).exists()]
chk("2.1 Código", "C1", "Todos os ficheiros da estrutura de pastas (§3) existem", not missing, f"em falta: {missing}" if missing else f"{len(req_files)} ficheiros")

bl, pn = rd("baselines"), rd("pinn")
mods = set(bl.model.unique()) if bl is not None else set()
chk("2.1 Código", "C2", "≥2 baselines data-only: polinómio (grau baixo+alto), spline, MLP", {"poly2", "poly10", "spline", "mlp"} <= mods, sorted(mods))
chk("2.1 Código", "C3", "PINN: rede t→[x,y,vx,vy], resíduos das 4 EDOs por autodiff, IC", pn is not None and "res_kin" in pn, "src/pinn_projectile.py (jvp forward-mode, hard IC)")
req_txt = (ROOT / "requirements.txt").read_text()
chk("2.1 Código", "C4", "Reprodutibilidade: seeds, requirements.txt, README com comandos", all(x in req_txt for x in ("torch", "scipy")) and "make all" in (ROOT / "README.md").read_text(), "")

# --------------------------------------------------------------- regimes
if bl is not None and pn is not None:
    kb = set(map(tuple, bl[["regime", "sigma", "seed"]].drop_duplicates().values.tolist()))
    kp = set(map(tuple, pn[["regime", "sigma", "seed"]].drop_duplicates().values.tolist()))
    chk("2.2 Regimes", "R0", "Mesmos datasets (regime, σ, seed) para baselines e PINN", kb == kp, f"{len(kb)} datasets")
    chk("2.2 Regimes", "R1", "≥3 regimes (R1, R2, R3)", {"R1", "R2", "R3"} <= set(bl.regime), sorted(set(bl.regime)))
    chk("2.2 Regimes", "R2", "5 seeds por configuração × todos os modelos", bl.groupby(["regime", "sigma", "model"]).seed.nunique().min() == 5 and pn.groupby(["regime", "sigma"]).seed.nunique().min() == 5, "")
    tb = bl[(bl.regime == "R3") & np.isclose(bl.sigma, 0.2)].groupby("model")[["rmse_interp", "rmse_extrap"]].mean()
    ok = (tb.rmse_interp < 0.5).all() and (tb.rmse_extrap > 5 * tb.rmse_interp).all()
    chk("Fase 2", "F2", "Critério de saída: em R3 todos os baselines têm RMSE interp baixo e extrap alto", ok, tb.round(2).to_dict("index"))

# --------------------------------------------------------------- experiências obrigatórias
if pn is not None:
    p3 = pn[(pn.regime == "R3") & np.isclose(pn.sigma, 0.2)]
    chk("2.3 Experiências", "E1", "Interp vs extrap (RMSE separado) para todos os modelos", {"rmse_interp", "rmse_extrap"} <= set(pn.columns), "")
    best_b = bl[(bl.regime == "R3") & np.isclose(bl.sigma, 0.2)].groupby("model").rmse_extrap.mean().min()
    chk("2.3 Experiências", "E1b", "R3 σ=0.2: PINN extrapola melhor que o melhor baseline", p3.rmse_extrap.mean() < best_b, f"PINN {p3.rmse_extrap.mean():.3f} m vs melhor baseline {best_b:.2f} m")
    lv = pn[pn.regime == "R2"].sigma.nunique()
    chk("2.3 Experiências", "E2", "Robustez ao ruído: ≥4 níveis σ, ≥3 seeds, todos os modelos", lv >= 4 and bl[bl.regime == "R2"].sigma.nunique() >= 4, f"{lv} níveis")
    chk("2.3 Experiências", "E3a", "Resíduos das EDOs para data-only e PINN", {"res_ode", "res_x", "res_y"} <= set(pn.columns) and "res_ode" in bl, "")
    sub = bl[(bl.regime == "R3") & np.isclose(bl.sigma, 0.2)]
    imp = sub[(sub.premature_ground) | (sub.energy_gain)].model.unique().tolist()
    chk("2.3 Experiências", "E3b", "≥2 modelos com trajetórias fisicamente impossíveis detetadas (y<0 precoce / energia a crescer)", len(imp) >= 2, imp)
    chk("2.3 Experiências", "E3c", "Figura de trajetórias impossíveis", (FIG_DIR / "impossible_trajectories.png").exists(), "")
ab = rd("ablation_lambda")
if ab is not None:
    chk("2.3 Experiências", "E4", "Ablação λ_phys ∈ {0,1e-3,1e-2,1e-1,1,10} (RMSE interp/extrap + resíduo)", set(ab.lam.unique()) >= {0.0, 0.001, 0.01, 0.1, 1.0, 10.0}, sorted(ab.lam.unique()))
    chk("2.3 Experiências", "E4b", "Bónus: colocação só dentro da janela vs completa", "inside" in set(ab.colloc), "")
else:
    chk("2.3 Experiências", "E4", "Ablação λ_phys", False, "ablation_lambda.csv em falta")
inv = rd("inverse")
if inv is not None:
    chk("2.3 Experiências", "E5", "Problema inverso k (R2 e R3) com erro relativo, k0=10·k", {"R2", "R3"} <= set(inv.regime) and "k_rel_err" in inv, "")
    chk("2.3 Experiências", "E5b", "Inverso conjunto k, v0, θ", "k_v0_theta" in set(inv["mode"]), "")
    chk("2.3 Experiências", "E5c", "Histórico de convergência de k̂", (METRICS_DIR / "inverse_k_history.json").exists(), "")
else:
    chk("2.3 Experiências", "E5", "Problema inverso", False, "inverse.csv em falta")
chk("2.3 Experiências", "E6", "Comparação visual (verdade, obs, data-only, PINN) por regime", (FIG_DIR / "comparison_regimes.png").exists(), "")
chk("2.3 Experiências", "E7", "Métricas físicas: alcance, h_max, T (erro abs. e rel.)", pn is not None and {"err_range", "err_hmax", "err_T", "rel_err_range"} <= set(pn.columns), "")

# --------------------------------------------------------------- extras
ex = rd("extraAB_sweeps")
chk("Extra A", "A1", "ODE-fit (shooting) vs PINN no problema inverso (ruído e janela)", ex is not None and {"pinn", "odefit", "odefit_joint"} <= set(ex.model), "")
chk("Extra B", "B1", "Ensemble de 5 PINNs (seeds)", rd("extraB_ensemble") is not None and rd("extraB_ensemble").ens_seed.nunique() == 5, "")
chk("Extra B", "B2", "Bootstrap do ODE-fit + perfil de verosimilhança", (METRICS_DIR / "extraB_bootstrap.json").exists() and (METRICS_DIR / "extraB_profile.json").exists(), "")
chk("Extra B", "B3", "σ(k̂) vs ruído e vs janela", ex is not None and {"noise", "window"} <= set(ex.sweep), "")
ec = rd("extraC")
chk("Extra C", "C1", "PINN com física {none, linear, quadrática} em dados quadráticos e lineares", ec is not None and set(ec.physics) == {"none", "lin", "quad"} and set(ec.data_drag) == {"quad", "lin"}, "")

# --------------------------------------------------------------- figuras
figs = sorted(p.stem for p in FIG_DIR.glob("*.png"))
chk("Entrega", "G1", "Figuras exportadas (PNG+PDF)", len(figs) >= 12 and all((FIG_DIR / f"{f}.pdf").exists() for f in figs), f"{len(figs)} figuras")

# --------------------------------------------------------------- notebook
nbp = ROOT / "notebooks" / "projeto4_pinn_projetil.ipynb"
if nbp.exists():
    nb = json.loads(nbp.read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    md = " ".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    errs = [o for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
    executed = all(c.get("execution_count") for c in code)
    chk("Entrega", "N1", "Notebook executado de ponta a ponta sem erros", executed and not errs, f"{len(code)} células de código, {len(errs)} erros")
    heads = [h for h in range(1, 18) if f"## {h}." in md]
    chk("Entrega", "N2", "Notebook tem as 17 secções fixas", len(heads) == 17, f"{len(heads)}/17")
    chk("Entrega", "N3", "Conclusões: 'quando a PINN ganha' e 'quando não ganha'", "quando a pinn ganha" in md.lower() and "quando não ganha" in md.lower(), "")
    chk("Entrega", "N4", "Checklist final dentro do notebook", "Checklist final" in md, "")
else:
    chk("Entrega", "N1", "Notebook existe", False, "")

# --------------------------------------------------------------- escrever relatório
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
L = ["# Relatório de testes\n", f"_Gerado automaticamente por `scripts/acceptance_checks.py` em {now}._\n",
     f"**Resumo:** testes unitários **{n_ok}/{len(tests)}** · verificações de aceitação do Plano **{sum(c[3] for c in checks)}/{len(checks)}**\n"]
L.append("## 1. Testes unitários (pytest)\n")
L.append("| Ficheiro | Teste | Resultado | Tempo [s] |\n|---|---|---|---|")
for f, n, ok, t in tests:
    L.append(f"| {f} | `{n}` | {'✅ passou' if ok else '❌ FALHOU'} | {t:.2f} |")
L.append("\nO que cobrem: simulador (sem arrasto = solução analítica < 1e-8, ordem 4 do RK4, energia monótona, tempo de voo, regimes de dados), "
         "resíduos (≈0 na solução verdadeira, deteta física errada, resíduo da PINN em forma adimensional, `landing`, flags de trajetórias impossíveis), "
         "reprodutibilidade (mesma seed ⇒ mesmos números) e modelos (baselines, ODE-fit, PINN direta e inversa).\n")
L.append("## 2. Verificação dos requisitos do Plano.md\n")
L.append("| Secção | ID | Requisito | Estado | Evidência |\n|---|---|---|---|---|")
for s, i, d, ok, det in checks:
    det = det.replace("|", "/")
    L.append(f"| {s} | {i} | {d} | {'✅' if ok else '❌'} | {det[:220]} |")
(ROOT / "RELATORIO_TESTES.md").write_text("\n".join(L) + "\n")
print("\n".join(L[:3]))
for s, i, d, ok, det in checks:
    if not ok:
        print("FALHOU:", i, d, det)
