# Projeto 4 — PINN vs modelos clássicos (projétil com resistência do ar)

Machine Learning 2026/27. Pergunta: com dados escassos/ruidosos, impor a física melhora a extrapolação e a
estimação de parâmetros? Plano completo em [`Plano.md`](Plano.md); resultados, justificações e conclusões em
[`notebooks/projeto4_pinn_projetil.ipynb`](notebooks/projeto4_pinn_projetil.ipynb).

## Instalação

```bash
python3 -m venv .venv            # (se faltar python3-venv: python3 -m venv --without-pip .venv && get-pip.py)
.venv/bin/pip install -r requirements.txt
```

## Reproduzir (tudo)

```bash
make all          # data → baselines → pinn → ablation → inverse → extras → notebook   (~1 h em CPU)
make test         # 26+ testes unitários (pytest)
make report       # relatório de aceitação  → RELATORIO_TESTES.md
```

Passos individuais: `make data | baselines | pinn | ablation | inverse | extras | notebook`.
`N_PROC=6` (variável de ambiente) controla o nº de processos paralelos (defeito 6).

## Parâmetros (fixos, `configs/*.yaml`)

| | |
|---|---|
| Física | `g=9.81`, `k=0.005 m⁻¹` (arrasto quadrático), `v0=30 m/s`, `θ=50°`, `x0=y0=0`, voo até `y=0` (T≈4.29 s) |
| Linear (Extra C) | `k_lin=0.12 s⁻¹` |
| Seeds | `{0,1,2,3,4}` (controlam ruído **e** inicialização das redes) |
| R1 | 200 pts, σ=0, voo completo |
| R2 | 15 pts, σ∈{0.05,0.2,0.5} (+0, 1.0 na varredura), lacuna `[1.5, 2.5]` s |
| R3 | 20 pts, σ=0.2, só `t ≤ 1.5 s` |
| PINN | MLP tanh 4×64, float64, Adam 3000 (lr 2e-3 → ×0.02) + L-BFGS 150, 200 pts de colocação em `[0, T_s]`, IC "hard", `λ_phys=1` |

Só as posições `(x, y)` são observadas. As velocidades nunca são dadas ao modelo.

## Estrutura

```
src/        simulate_projectile · classical_models · pinn_projectile · ode_fit · metrics · plotting · tables · experiments · utils
scripts/    make_data · run_baselines · run_pinn · run_ablation_lambda · run_inverse · run_extras · build_notebook · acceptance_checks
configs/    physics.yaml · regimes.yaml · pinn.yaml
tests/      test_simulator · test_residuals · test_reproducibility · test_models
data/       raw (verdade-terreno) · processed (observações por regime/σ/seed)
results/    metrics (CSV/JSON) · models (.pt/.pkl) · figures (PNG/PDF)
notebooks/  projeto4_pinn_projetil.ipynb   (único local de resultados + conclusões)
```

## Ficheiros de saída esperados

`results/metrics/`: `baselines.csv`, `pinn.csv`, `ablation_lambda.csv`, `inverse.csv`, `extraAB_sweeps.csv`,
`extraB_ensemble.csv`, `extraB_bootstrap.json`, `extraB_profile.json`, `extraC.csv`, `pinn_history.json`,
`inverse_k_history.json`, `summary_table.csv`. `results/figures/`: 1 PNG+PDF por figura do notebook.

## Notas de método

* Resíduos das EDOs: diferenças finitas centrais (h=5e-3) sobre a trajetória prevista, idênticas para todos os modelos.
* Zonas de avaliação: `obs` (dentro da janela, fora da lacuna), `gap`, `interp` (=obs∪gap), `extrap` (t > último ponto observado).
  Em R1/R2 não há extrapolação (observa-se o voo todo), logo `rmse_extrap = NaN` — a extrapolação testa-se em R3 e na varredura de janela.
* Aterragem/alcance/T: primeira travessia descendente de `y=0` do modelo (mesmo critério em todos); se nunca aterra → `NaN` (contado em "sem aterragem").

Referência: Raissi, Perdikaris, Karniadakis (2019), *Physics-informed neural networks*, J. Comput. Phys. 378.
