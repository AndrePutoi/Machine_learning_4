"""Células do notebook (texto + código). Importado por build_notebook.py."""

CELLS = []


def md(s):
    CELLS.append(("md", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md(r"""
# Projeto 4 — PINN vs modelos clássicos: projétil com resistência do ar

*Machine Learning 2026/27.* Este notebook é o **único local de resultados, justificações e conclusões**. Os cálculos pesados são feitos por `scripts/` e guardados em `results/`; aqui carregamos, apresentamos, discutimos e concluímos (e re-executamos as partes leves).

Estrutura: 1 Introdução · 2 Modelo físico · 3 Simulador · 4 Regimes · 5 Baselines · 6 PINN · 7 Interp vs extrap · 8 Ruído · 9 Consistência física · 10 Ablação λ · 11 Inverso · 12 ODE-fit vs PINN · 13 Incerteza de k · 14 Física mal especificada · 15 Quando ganha/não ganha · 16 Limitações · 17 Checklist.
""")

code(r"""
import sys, warnings, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 60)

from src import plotting as P
from src.plotting import load_all
from src.tables import summary_table
from src.simulate_projectile import *
from src.metrics import *
from src.utils import METRICS_DIR, FIG_DIR, physics_cfg, pinn_cfg, regimes_cfg
D = load_all()
ph, pc = physics_cfg(), pinn_cfg()
p_true = params_from_cfg("quad"); truth = truth_metrics(p_true)
print("Parâmetros físicos:", {k: ph[k] for k in ("g","k","v0","theta_deg")})
print("Verdade-terreno (arrasto quadrático):", {k: round(v, 3) for k, v in truth.items()})
print("Seeds:", ph["seeds"])
""")

md(r"""
## 1. Introdução, pergunta e hipóteses

**Pergunta central.** Com dados escassos e ruidosos, impor a física (as EDOs do movimento) melhora a **extrapolação** e a **estimação de parâmetros** (`k = c/m`) face a modelos puramente guiados por dados?

**Hipóteses (formuladas antes dos resultados).**

* **H1.** Modelos *data-only* (polinómios, spline, MLP) ajustam bem os pontos observados mas falham fora da janela de treino (alcance, tempo de voo) e violam as EDOs.
* **H2.** A PINN, com resíduos das EDOs em pontos de colocação que cobrem a zona de extrapolação, mantém consistência física e extrapola bem mesmo com poucos dados ruidosos.
* **H3.** A PINN **não** ganha sempre: com dados densos e limpos não traz vantagem; com a física errada fica enviesada; e, como estimador de `k` num modelo conhecido, o ajuste clássico da EDO (*shooting*) é um adversário muito forte.
* **H4.** Com a janela *early* (R3) o parâmetro `k` é fracamente identificável — o arrasto só se nota quando `v` varia.

Cada resultado abaixo tem: (i) pergunta, (ii) método, (iii) figura/tabela, (iv) conclusão em 1–2 frases.
""")

md(r"""
## 2. Modelo físico e justificação (arrasto quadrático vs linear)

Estado `z = [x, y, vx, vy]`, `|v| = √(vx²+vy²)`, `k = c/m`:

$$\dot z = \big[v_x,\; v_y,\; -k|v|v_x,\; -g - k|v|v_y\big].$$

**Porquê quadrático?** Para uma bola/projétil a dezenas de m/s o número de Reynolds é elevado (`Re = vD/ν ~ 10⁵`) e o arrasto é dominado pela pressão: `F ∝ ρ A C_d v²`, logo `a = −(c/m)|v|v`. O arrasto linear (Stokes, `F ∝ v`) só vale para `Re ≲ 1` (partículas minúsculas, fluidos viscosos). O arrasto linear entra apenas como alternativa mal especificada em §14, onde se verifica empiricamente (§14) que os dados escolhem o modelo certo.

Valores fixos: `g = 9.81`, `k = 0.005 m⁻¹`, `v0 = 30 m/s`, `θ = 50°`. Com estes, a velocidade típica é ~25 m/s e `k|v| ≈ 0.12 s⁻¹`: o arrasto é uma correcção moderada (alcance 66.9 m com arrasto vs 90.3 m sem arrasto), suficiente para ser um efeito claro mas pequeno o bastante para ser difícil de estimar a partir de uma janela curta.
""")

md("## 3. Simulador e validação")
code(r"""
# (a) k=0 vs solução analítica
pn_ = params_from_cfg("none"); t = np.linspace(0, 4.6, 200)
err = np.max(np.abs(simulate(pn_, t) - analytic_no_drag(pn_, t)))
print(f"(a) sem arrasto vs analítica: erro máx = {err:.2e}   (critério < 1e-8)  ->", "OK" if err < 1e-8 else "FALHA")

# (b) ordem de convergência do RK4
ref = simulate(p_true, np.array([2.0]), rtol=1e-13, atol=1e-14)[0]
hs = [0.2, 0.1, 0.05, 0.025, 0.0125]
errs = [np.linalg.norm(rk4(p_true, 2.0, h)[1][-1] - ref) for h in hs]
orders = [np.log2(errs[i]/errs[i+1]) for i in range(len(hs)-1)]
print("(b) RK4: erros =", [f"{e:.1e}" for e in errs], "| ordens observadas =", np.round(orders, 2))

# (c) energia decresce monotonicamente com k>0
tt = np.linspace(0, truth["T"], 2000); E = energy(simulate(p_true, tt), p_true.g)
print("(c) energia monótona decrescente com k>0:", bool(np.all(np.diff(E) < 0)), f"| E(0)={E[0]:.1f}  E(T)={E[-1]:.1f} J/kg")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].loglog(hs, errs, "o-", label="RK4"); ax[0].loglog(hs, [errs[0]*(h/hs[0])**4 for h in hs], "k--", label="∝ h⁴")
ax[0].set_xlabel("h [s]"); ax[0].set_ylabel("erro em t=2 s"); ax[0].legend(); ax[0].set_title("Convergência do RK4")
for dr, c in (("none", "gray"), ("lin", "#E69F00"), ("quad", "#0072B2")):
    tr = true_trajectory(params_from_cfg(dr), 300); ax[1].plot(tr["z"][:,0], tr["z"][:,1], color=c, label=f"arrasto {dr}")
ax[1].set_xlabel("x [m]"); ax[1].set_ylabel("y [m]"); ax[1].legend(); ax[1].set_title("Trajetórias verdadeiras")
plt.tight_layout(); plt.show()
""")
md(r"""
**Conclusão §3.** O simulador reproduz a solução analítica sem arrasto a precisão de máquina, o RK4 próprio tem ordem 4 e a energia decresce monotonicamente com `k>0`. O simulador é a verdade-terreno fiável para tudo o que se segue (os testes automáticos `tests/test_simulator.py` repetem estas verificações).
""")

md("## 4. Regimes de dados")
code(r"""
P.fig_regimes(save=True); plt.show()
rows = []
for r in ("R1","R2","R3"):
    o = make_observations(r, None, 0)
    rows.append({"regime": r, "n_pts": len(o["t"]), "σ [m]": o["sigma"], "janela observada [s]": f"[0, {o['t'].max():.2f}]",
                 "lacuna": o["gap"], "T_voo [s]": round(o["T"], 3)})
display(pd.DataFrame(rows))
""")
md(r"""
Só as posições `(x,y)` são observadas (velocidades nunca). Os instantes de amostragem são determinísticos e a *seed* controla só o ruído (e a inicialização das redes). **Todos os modelos veem exatamente os mesmos dados** (verificado em `RELATORIO_TESTES.md`, item R0). R1 e R2 observam o voo todo (R2 com uma lacuna de 1 s a meio, onde se testa a interpolação difícil); só R3 e a varredura de janela (§13) testam a extrapolação verdadeira.
""")

md("## 5. Baselines clássicos (resultados + falhas)")
code(r"""
bl = D["baselines"]
tab = (bl[np.isclose(bl.sigma, [0.0 if r=="R1" else 0.2 for r in bl.regime])]
       .groupby(["regime","model"])[["rmse_interp","rmse_gap","rmse_extrap","err_range","res_ode"]].agg(["mean","std"]).round(3))
display(tab)
nl = bl[np.isclose(bl.sigma, [0.0 if r=="R1" else 0.2 for r in bl.regime])].groupby(["regime","model"]).no_landing.sum()
print("Nº de seeds (em 5) em que o modelo NUNCA aterra (y não volta a 0):"); display(nl[nl>0])
""")
code(r"""
P.fig_comparison(D, models=["poly2","poly5","poly10","spline","mlp"], name="comparison_baselines_only"); plt.show()
""")
md(r"""
**Conclusão §5 (H1 confirmada).** Em R3 todos os baselines têm RMSE de interpolação ≲ 0.2 m (parecem excelentes nos pontos observados) mas RMSE de extrapolação de metros a *milhões* de metros: o polinómio de grau 10 explode, o de grau 5 também, a spline extrapola uma cúbica e o MLP "achata" e em 3 de 5 seeds nunca aterra. Em R2 o polinómio de grau 10 sobreajusta o ruído e oscila na lacuna. Em R1 (denso, limpo) spline e polinómio de grau alto são praticamente exatos — aqui não há nada para a física acrescentar.
""")

md("## 6. PINN (arquitetura, loss, treino, curvas de loss)")
md(r"""
**Arquitetura.** MLP `tanh` 4×64 (float64), entrada `τ = t/T_s`, saída `[X, Y, U, W] = [x/L, y/L, vx/V, vy/V]` com `T_s = 2 v0 sinθ/g`, `V = v0`, `L = v0²/g` (adimensionalização: sem ela `L_ode` domina ou desaparece).

**Condições iniciais "hard".** `Z(τ) = Z₀ + τ·N(τ)` ⇒ `x(0)=y(0)=0`, `v(0)=v0(cosθ, sinθ)` exatamente (reduz o espaço de soluções). (Alternativa *soft* implementada: `hard_ic=false`.)

**Loss.** `L = L_data + λ_phys · L_ode` com
`L_data = mean(((x̂−x_obs)/0.1 m)²)` (escala de medição fixa, independente de σ) e
`L_ode = mean(r₁²+r₂²+r₃²+r₄²)·(L/0.1 m)²`, onde os resíduos das 4 EDOs são
`r₁ = dX/dτ − aU, r₂ = dY/dτ − aW, r₃ = dU/dτ + κ|u|U, r₄ = dW/dτ + b + κ|u|W` (`a = T_sV/L`, `b = gT_s/V`, `κ = kVT_s`), avaliados em **200 pontos de colocação uniformes em `[0, T_s]`** (cobrem a zona de extrapolação). Derivadas por autodiff *forward-mode* (`torch.func.jvp`): uma passagem dá as 4 derivadas.

**Treino.** Adam (3000 épocas, `lr` 2e-3 com decaimento exponencial até ×0.02) + L-BFGS (150 iterações, *strong Wolfe*). `λ_phys = 1`.
""")
code(r"""
P.fig_loss_curves(); plt.show()
pn = D["pinn"]
display(pn[np.isclose(pn.sigma, [0.0 if r=="R1" else 0.2 for r in pn.regime])]
        .groupby("regime")[["final_data","final_ode","res_ode","res_kin","train_time"]].mean().round(4))
""")
md(r"""
**Conclusão §6.** O treino converge de forma estável nos 3 regimes. Em R1 a loss de dados desce a ~10⁻² (erro de posição ≈ 1 cm); em R2/R3 a loss de dados estabiliza no nível do ruído (`(σ/0.1 m)² ≈ 4`), como esperado — a PINN **não sobreajusta o ruído** porque a loss de física a impede. `res_kin` (consistência interna entre `ẋ` e a saída `vx`) é também pequeno.
""")


md("## 7. Comparação: interpolação vs extrapolação")
md(r"""
*Pergunta:* os modelos mantêm o erro fora da janela observada? *Método:* RMSE da trajetória `(x,y)` contra a verdade numa grelha de 400 pontos em `[0, T_voo]`, separado em **interp** (dentro da janela observada, incluindo a lacuna), **gap** (só a lacuna) e **extrap** (`t >` último ponto observado). Média ± desvio sobre 5 seeds. Métricas físicas com o mesmo critério para todos (primeira travessia descendente de `y=0`).
""")
code(r"""
tabS = summary_table(D)
tabS.to_csv(METRICS_DIR / "summary_table.csv", index=False)
display(Markdown("**Tabela principal (Plano §6)** — média ± desvio, 5 seeds; `sem aterragem` = nº de seeds em que o modelo nunca volta a y=0 (alcance/T indefinidos, excluídos da média)."))
display(tabS.style.hide(axis="index").set_properties(**{"font-size": "9pt"}))
display(Markdown("> **Atenção à leitura:** a linha *PINN* é o problema **direto** (k conhecido), as linhas data-only não usam física, e a linha *ODE-fit* **estima k** (e usa a EDO). A coluna `k̂` da PINN vem da PINN **inversa**. A comparação justa PINN-inversa vs ODE-fit está no §12 (R3, σ=0.2: RMSE extrap 0.27 m vs 0.22 m)."))
""")
code(r"""
P.fig_comparison(D, sigma=0.2); plt.show()
P.fig_interp_extrap(D); plt.show()
""")
md(r"""
**Conclusão §7 (H1 e H2).** Em R3 (σ=0.2, treino em `t ≤ 1.5 s`) todos os baselines interpolam com RMSE ≈ 0.1–0.2 m mas extrapolam com 5 m (grau 2, o "menos mau"), 23 m (spline), ~10 m (MLP), centenas de m (grau 5) e 10⁷ m (grau 10), e falham o alcance em 12–72 %; a PINN extrapola com **0.024 m** (≈ 200× melhor que o melhor baseline) e acerta alcance, `h_max` e `T` a < 0.2 %. Em R2 a PINN também interpola melhor (0.036 m vs 0.17–0.37 m, incluindo a lacuna). Em R1 (denso e limpo) **a PINN não ganha**: spline e polinómios de grau ≥ 5 chegam a ≲ 1 mm enquanto a PINN fica em 1.5 cm (o ajuste dos pesos da loss e o otimizador limitam a precisão), ver §15. O ODE-fit (que usa a EDO) também é muito bom em R1/R2 (res. EDO ≈ 0.01–0.05 m/s², extrap em R3 0.22 m): a vantagem da PINN é sobre os modelos **sem** física, não sobre o ajuste clássico da EDO (§12).
""")

md("## 8. Robustez ao ruído")
md(r"""
*Pergunta:* como degrada cada modelo com σ ∈ {0, 0.05, 0.2, 0.5, 1.0} m? *Método:* R2 (interp, inclui lacuna) e R3 (interp e extrap), 5 seeds por ponto (média ± desvio), os mesmos dados para todos.
""")
code(r"""
P.fig_noise(D); plt.show()
m = D["main"]
t8 = m[(m.regime=="R3")].pivot_table(index="sigma", columns="model", values="rmse_extrap", aggfunc="median").round(3)
display(Markdown("**R3 — RMSE de extrapolação (mediana de 5 seeds) vs σ [m]**")); display(t8[["poly2","poly5","poly10","spline","mlp","pinn"]])
t8b = m[(m.regime=="R2")].pivot_table(index="sigma", columns="model", values="rmse_interp", aggfunc="mean").round(3)
display(Markdown("**R2 — RMSE de interpolação (média) vs σ [m]**")); display(t8b[["poly2","poly5","poly10","spline","mlp","pinn"]])
""")
md(r"""
**Conclusão §8.** A PINN é o único modelo cujo erro de extrapolação em R3 cresce suavemente com σ (mediana 0.018 → 0.078 m de σ=0 a 1 m), enquanto com ruído (σ ≥ 0.05) todos os baselines extrapolam com erros de metros ou mais (ver tabela) e os polinómios de grau alto pioram ordens de grandeza. Só com σ=0 (20 pontos limpos) alguns baselines (grau 5, grau 10, spline) extrapolam com 0.3–0.6 m, ainda ≥ 15× pior que a PINN. Em R2 a PINN reduz o ruído (RMSE ≈ 0.17 m para σ=1 contra 0.84–1.82 m nos baselines: filtra porque a física limita o espaço de soluções). **Exceção honesta:** com σ=0 em R2 (15 pontos limpos) a spline e os polinómios interpolam quase exatamente (RMSE < 3 mm) e a PINN (1.6 cm) perde.
""")

md("## 9. Consistência física (resíduos das EDOs, trajetórias impossíveis)")
md(r"""
*Pergunta:* as trajetórias previstas respeitam `ẍ = −k|v|ẋ`, `ÿ = −g − k|v|ẏ`? *Método:* resíduos por diferenças finitas centrais (h=5·10⁻³ s, float64) sobre `(x(t), y(t))` de **cada** modelo (mesmo cálculo para todos), com a física verdadeira; norma RMS ao longo de `[0,T]`. Trajetórias "impossíveis": `y < −0.5 m` antes de 97 % do voo verdadeiro (aterra/atravessa o solo cedo), energia mecânica `E = v²/2 + g y` a crescer (`dE/dt > 1`, impossível com `k>0`) e `a_x` incompatível com `−k|v|v_x`.
""")
code(r"""
P.fig_residuals(D, "R3"); plt.show()
P.fig_residuals(D, "R2"); plt.show()
P.fig_impossible(D); plt.show()
sub = D["main"][(D["main"].regime=="R3") & np.isclose(D["main"].sigma, 0.2)]
t9 = sub.groupby("model").agg(res_ode_mediana=("res_ode","median"), aterra_cedo=("premature_ground","sum"),
                              energia_cresce=("energy_gain","sum"), nunca_aterra=("no_landing","sum"))
display(Markdown("**R3, σ=0.2 — nº de seeds (em 5) com cada violação física**")); display(t9)
""")
md(r"""
**Conclusão §9.** Os resíduos das EDOs dos modelos data-only são de O(1) m/s² (grau 2, MLP) a O(10¹⁴) (grau 10 fora da janela) e crescem exatamente onde não há dados; o da PINN fica em ≈ 0.13 m/s², **plano em t** (incluindo a zona de extrapolação) — o piso é o erro das diferenças finitas sobre uma rede treinada, não violação física. Exemplos concretos de trajetórias impossíveis em R3 (figura): (a) polinómio de grau 5 e spline sobem sem limite e **nunca aterram**; polinómio de grau 2 cruza `y=0` ~0.4 s cedo (alcance 12 % errado); (b) com `k>0` a energia tem de decrescer, mas spline e grau 5 aumentam-na (> 1000 J/kg); (c) `ẍ + k|v|ẋ ≠ 0`: grau 2 impõe `a_x` constante e spline/grau 5 têm resíduos de dezenas de m/s² em x. A tabela conta as seeds com cada violação.
""")

md("## 10. Ablação de `λ_phys`")
md(r"""
*Pergunta:* quanto "peso de física" é necessário? *Método:* PINN direta com `λ_phys ∈ {0, 10⁻³, 10⁻², 10⁻¹, 1, 10}` em R2 e R3 (σ=0.2), 5 seeds; `λ=0` é a mesma rede com condições iniciais "hard" mas **sem resíduos** (data-only com IC). Bónus: pontos de colocação só **dentro** da janela observada (`colloc=inside`) em vez de em todo `[0, T_s]`.
""")
code(r"""
P.fig_ablation(D); plt.show()
ab = D["ablation_lambda"]
display(ab.groupby(["regime","colloc","lam"])[["rmse_interp","rmse_extrap","res_ode"]].agg(["mean","std"]).round(4))
""")
md(r"""
**Conclusão §10.** Em R3 a extrapolação melhora **monotonicamente** com `λ_phys`: 13.5 m (λ=0) → 0.51 → 0.22 → 0.07 → 0.024 (λ=1) → 0.018 m (λ=10), e o resíduo cai de 8.5 para ≈ 0.13 m/s²; a física é o que governa a extrapolação (λ=0 com IC hard continua a falhar por 13 m). Em R2 também melhora a interpolação (0.17 → 0.013 m). Dentro da grelha não aparece um ótimo interior: λ ≥ 1 satura (o piso é o otimizador/FD). A **colocação** é decisiva: com colocação só na janela observada a interpolação é ótima (0.005 m) mas a extrapolação é **76× pior** (1.84 m vs 0.024 m) — a física só ajuda onde é imposta. Não foram testados pesos adaptativos (bónus do plano), ver §16.
""")

md("## 11. Problema inverso")
md(r"""
*Pergunta:* a PINN recupera `k` (e `v0`, `θ`) a partir de posições ruidosas, com inicialização errada? *Método:* `log k` (e, no modo conjunto, `v0/V` e `θ`) treináveis; `k₀ = 10·k_real`; no modo conjunto `v0₀ = 1.1·v0`, `θ₀ = θ+5°`. R1 (σ=0), R2 e R3 (σ=0.2), 5 seeds. Treino inverso com aquecimento da física (λ sobe 0→1 em 30 % das épocas) e lr ×10 nos parâmetros físicos — necessário para sair de um mínimo local (ver `RELATORIO_DEBUG.md`).
""")
code(r"""
P.fig_inverse(D); plt.show()
iv = D["inverse"]
t11 = iv.groupby(["regime","mode"]).agg(k_hat=("k_hat","mean"), k_hat_std=("k_hat","std"), k_err_rel_pct=("k_rel_err", lambda x: 100*x.mean()),
                                         v0_hat=("v0_hat","mean"), theta_hat=("theta_hat","mean"), v0_err_pct=("v0_rel_err", lambda x: 100*x.mean()),
                                         theta_err_pct=("theta_rel_err", lambda x: 100*x.mean())).round(5)
display(t11)
""")


md("## 12. Baseline *grey-box*: ajuste da EDO por *shooting* vs PINN (inverso)")
md(r"""
Neste capítulo compara-se a PINN com o adversário clássico mais forte, o ajuste direto da EDO.

*Pergunta:* se o modelo físico é conhecido, a PINN é melhor que o ajuste clássico da EDO para estimar `k`? *Método:* `ode_fit.py` — `scipy.solve_ivp` (RK45, rtol 1e-8) + `least_squares` (TRF) sobre `log k` (variante `odefit`) e sobre `(log k, v0, θ)` (`odefit_joint`), mesmos dados e a mesma inicialização errada (`k₀ = 10 k`; `v0`+10 %, `θ`+5°) que a PINN; R2 e R3, σ ∈ {0, 0.05, 0.2, 0.5, 1}, 5 seeds.
""")
code(r"""
P.fig_extraA(D); plt.show()
ex = D["extraAB_sweeps"]; nz = ex[ex.sweep == "noise"]
t12 = nz[np.isclose(nz.sigma, 0.2)].groupby(["regime","model"]).agg(
    k_hat=("k_hat","mean"), k_std=("k_hat","std"), err_rel_pct=("k_rel_err", lambda x: 100*x.mean()),
    rmse_extrap=("rmse_extrap","mean"), tempo_s=("train_time","mean")).round(5)
display(Markdown("**σ = 0.2 m (5 seeds)**")); display(t12)
""")

md("## 13. Incerteza e identificabilidade de `k`")
md(r"""
Neste capítulo atribui-se uma barra de erro a `k̂` e analisa-se quando é que `k` é mal determinado.

*Pergunta:* qual é a barra de erro de `k̂` e quando é que `k` é (mal) identificável? *Métodos:* (i) **ensemble de 5 PINNs** (mesmos dados, 5 inicializações) e desvio sobre 5 realizações de ruído (§12); (ii) **bootstrap de pares** do ODE-fit (200 reamostragens); (iii) **perfil de verosimilhança** `Δχ²(k) = [RSS(k) − RSS_min]/σ²` com IC fixas e com `v0, θ` livres; (iv) `σ(k̂)` vs ruído e vs comprimento da janela de treino (R3, σ=0.2, `t_max` ∈ {0.5…3} s).
""")
code(r"""
P.fig_extraB(D); plt.show()
ens = D["extraB_ensemble"]
display(Markdown("**Ensemble de 5 PINNs (inicializações), mesmos dados (σ=0.2, seed 0)**"))
display(ens.groupby("regime").k_hat.agg(["mean","std","min","max"]).round(5))
boot = json.load(open(METRICS_DIR/"extraB_bootstrap.json")); prof = json.load(open(METRICS_DIR/"extraB_profile.json"))
rows = []
for r in ("R2","R3"):
    k = np.array(prof[r]["k"]); s2 = prof[r]["sigma"]**2
    for key, lab in (("rss_fixed_ic","IC fixas"),("rss_free_ic","v0,θ livres")):
        chi = np.array(prof[r][key])/s2; chi -= chi.min(); ok = k[chi <= 1]
        rows.append({"regime": r, "perfil": lab, "k_min": k[chi.argmin()], "IC 1σ (Δχ²≤1)": f"[{ok.min():.5f}, {ok.max():.5f}]", "largura rel. [%]": round(100*(ok.max()-ok.min())/(2*0.005), 1)})
    rows.append({"regime": r, "perfil": "bootstrap ODE-fit", "k_min": np.mean(boot[r]), "IC 1σ (Δχ²≤1)": f"± {np.std(boot[r]):.5f}", "largura rel. [%]": round(100*np.std(boot[r])/0.005, 1)})
display(Markdown("**Intervalos de `k` (verdadeiro = 0.005)**")); display(pd.DataFrame(rows))
w = ex[ex.sweep == "window"].groupby(["model","t_max"]).k_hat.agg(["mean","std"]).round(5).unstack(0)
display(Markdown("**`k̂` vs janela de treino (R3, σ=0.2)**")); display(w)
""")

md("## 14. Física mal especificada e seleção de modelo")
md(r"""
Neste capítulo testa-se o que acontece quando a PINN usa uma física diferente da que gerou os dados.

*Pergunta:* o que acontece se a PINN usar a física errada, e conseguimos escolher o modelo pelos dados? *Método:* PINN inversa (com `k` treinável quando existe) com 3 físicas — `none` (`k=0`), `lin` (`a = −k v`), `quad` (`a = −k|v|v`) — treinada em dados gerados com arrasto **quadrático** e, no sentido inverso, **linear** (`k_lin = 0.12 s⁻¹`, alcance semelhante). R2 e R3, σ ∈ {0.05, 0.2}, 3 seeds. Resíduos e erros medidos contra a física **verdadeira** dos dados. Critério de seleção: RMSE nos pontos observados (`rmse_fit_obs`, deve ≈ σ√2 se o modelo for adequado).
""")
code(r"""
P.fig_extraC(D); plt.show()
ec = D["extraC"]
t14 = ec[np.isclose(ec.sigma, 0.2)].groupby(["data_drag","regime","physics"]).agg(
    rmse_fit_obs=("rmse_fit_obs","mean"), rmse_interp=("rmse_interp","mean"), rmse_extrap=("rmse_extrap","mean"),
    res_ode_verdadeira=("res_ode","mean"), k_efetivo=("k_hat_eff","mean")).round(4)
display(Markdown("**σ = 0.2 m**")); display(t14)
t14b = ec[np.isclose(ec.sigma, 0.05)].groupby(["data_drag","regime","physics"]).agg(
    rmse_fit_obs=("rmse_fit_obs","mean"), rmse_extrap=("rmse_extrap","mean"), k_efetivo=("k_hat_eff","mean")).round(4)
display(Markdown("**σ = 0.05 m**")); display(t14b)
sel = ec.groupby(["data_drag","regime","sigma","seed"]).apply(lambda g: g.loc[g.rmse_fit_obs.idxmin(), "physics"]).reset_index(name="escolhido")
acc = sel.assign(certo=lambda d: d.escolhido == d.data_drag).groupby(["data_drag","regime","sigma"]).certo.mean().unstack()
display(Markdown("**Seleção de modelo pelo menor `rmse_fit_obs`: fração de seeds em que escolhe a física certa**")); display(acc.round(2))
""")


md(r"""
**Conclusão §11 (H3/H4).** Com `k0 = 10·k`, a PINN recupera `k` com erro relativo de **0.15 % (R1), 0.6 % (R2) e 3.1 % (R3)** (média de 5 seeds); a convergência de `k̂` é rápida e estável (figura, esquerda). No modo conjunto `(k, v0, θ)` o erro de `k` sobe para 2.4 % (R1), 4.2 % (R2) e **15 % (R3)** — `k` torna-se pior identificável quando as condições iniciais também são desconhecidas e só há a janela inicial (H4), embora `v0` e `θ` sejam recuperados com erros < 1 %.
""")

md(r"""
**Conclusão §12 (quando a PINN não ganha).** Com o modelo físico conhecido e poucos parâmetros, o ajuste clássico da EDO é **tão bom como a PINN e ~1000× mais barato**: com σ=0.2, `k̂` = 0.00498 ± 0.00004 (ODE-fit) vs 0.00497 ± 0.00004 (PINN) em R2, e 0.00505 ± 0.00014 vs 0.00499 ± 0.00019 em R3 (diferenças dentro de 1 desvio-padrão); o ODE-fit demora ≈ 0.05 s contra ≈ 45 s. Nas varreduras de janela não há vantagem consistente da PINN: com 0.5 s tem metade da dispersão, com 0.75 s o ODE-fit é que tem menos. No problema conjunto `(k,v0,θ)` ODE-fit e PINN são equivalentes (R3: 0.0053 ± 0.0006 vs 0.0054 ± 0.0008). A PINN só se justifica quando a EDO é desconhecida/parcial, há termos extra ou dados de campo, que um *shooting* não consegue absorver.
""")

md(r"""
**Conclusão §13 (incerteza e identificabilidade).** (i) A dispersão de `k̂` devida à **inicialização** da rede é pequena (ensemble: 0.0050 ± 0.000005 em R2, 0.0051 ± 0.00005 em R3) comparada com a devida ao **ruído nos dados** (0.00004 e 0.0002): o ensemble sozinho subestimaria a incerteza. (ii) `σ(k̂)/k` cresce ≈ linearmente com σ (R2, PINN: 0.2 % a σ=0.05 → 4.4 % a σ=1) e é 3–5× maior em R3 que em R2 (σ=0.2). (iii) Com a janela de treino a encolher de 3 s para 0.5 s o desvio de `k̂` passa de ≈ 1 % para ≈ 10–20 %. (iv) O perfil de verosimilhança mostra que, com IC conhecidas, `k` é bem determinado mesmo em R3 (bootstrap 0.00515 ± 0.00016), mas com `v0, θ` livres o intervalo a 1σ alarga-se várias vezes (tabela; resolução da grelha de k = 2·10⁻⁴): é a correlação `k–v0–θ` que torna `k` fracamente identificável na janela *early*, como previsto em H4.
""")

md(r"""
**Conclusão §14 (física mal especificada e seleção de modelo).** (i) A física **errada dá viés**: com dados quadráticos em R3 (σ=0.05), a PINN quadrática extrapola com 0.03 m, a linear com 1.9 m e a sem arrasto com 10.5 m (a linear compensa com um `k_lin` efetivo de 0.13 s⁻¹, sem significado físico); no sentido inverso (dados lineares) a PINN quadrática erra 1.6 m e a sem arrasto 11.5 m. (ii) Com **dados em todo o voo (R2)** o critério `rmse_fit_obs` escolhe sempre a física certa (a certa fica em ≈ σ√2 enquanto as erradas ficam 6× (linear) a 70× (sem arrasto) acima; tabela de seleção). (iii) Com **só a janela inicial (R3)** a seleção pelo ajuste é ambígua para σ=0.2 (0.268 vs 0.272 entre quadrática e linear em dados quadráticos; a física certa só é escolhida em 33–67 % das seeds, contra 100 % com σ=0.05), mas o erro de extrapolação difere ~10× (0.21 vs 2.1 m): modelos que se ajustam igualmente bem aos dados observados extrapolam de forma muito diferente — daí a importância de validar fora da janela ou usar o resíduo de física. (iv) `k̂` da quadrática em dados lineares (≈ 0.0055 ou 0.0047) é um parâmetro "efetivo" sem significado físico.
""")

md("## 15. Quando a PINN ganha / quando não ganha")
md(r"""
### Quando a PINN ganha
| Afirmação | Evidência |
|---|---|
| Extrapola ordens de grandeza melhor com dados só da fase inicial (R3, σ=0.2: 0.024 m vs ≥ 5 m) | §7, tabela principal, figura de comparação |
| Mantém o erro baixo quando σ cresce, ao contrário dos data-only | §8, figura de ruído |
| Respeita as EDOs também fora da janela (resíduo ≈ 0.13 m/s², plano em t); sem trajetórias impossíveis | §9, figuras de resíduos e de trajetórias impossíveis |
| O ganho vem da física: monotónico em `λ_phys`, e só onde há pontos de colocação | §10, ablação (13.5 m → 0.018 m; colocação só na janela → 76× pior) |
| Estima `k` (3 % em R3, 0.6 % em R2) e, com IC desconhecidas, `v0` e `θ` (< 1 %) | §11 |
| Filtra o ruído em R2 (interp 0.17 m vs 0.84–1.82 m a σ=1) | §8 |

### Quando a PINN não ganha
| Afirmação | Evidência |
|---|---|
| Dados densos e limpos (R1) ou poucos pontos sem ruído (R2, σ=0): spline/polinómios são mais precisos (< 3 mm vs 1.5 cm) e instantâneos | §7, §8 |
| Estimar `k` com modelo conhecido: o ajuste da EDO iguala-a e é ~1000× mais rápido | §12 |
| Física errada ⇒ viés grande (1.9 m com arrasto linear, 10 m sem arrasto em dados quadráticos) | §14 |
| Com `λ_phys` baixo ou colocação só na janela, perde quase toda a vantagem | §10 |
| Sensível à otimização: sem aquecimento da física e com `k0` 10× errado, o inverso ficou preso num mínimo local (k̂ com 22 % de erro em R3) | `RELATORIO_DEBUG.md` |
| Com a janela *early* e IC desconhecidas, `k` é fracamente identificável (15 % de erro, intervalos largos) — a PINN não cria informação que os dados não têm | §11, §13 |
""")

md("## 16. Limitações e trabalho futuro")
md(r"""
* **Ruído:** gaussiano, homocedástico, só em posição; ruído nas condições iniciais/velocidades e *outliers* não foram testados. A escala de dados da loss (0.1 m) é fixa e independente de σ (não foi tuned por regime).
* **Tempo de treino:** ≈ 40 s por PINN (CPU, float64, 3000 Adam + 150 L-BFGS) contra < 0.2 s do ODE-fit (≈ 0.05 s) e < 1 s dos clássicos; o MLP data-only é ≈ 10 s.
* **Hiperparâmetros:** arquitetura (4×64 tanh), `lr`, nº de épocas, `n_colloc=200` e `λ_phys=1` foram fixados sem busca sistemática; a ablação só varre `λ_phys`. A PINN direta não atinge a precisão do mm de R1; o piso de ≈ 0.13 m/s² nos resíduos mede o erro de diferenças finitas sobre a rede, não só a física. Pesos adaptativos (bónus do plano) não foram implementados.
* **Inverso:** precisa de aquecimento da física e `lr` maior nos parâmetros físicos; sem isso converge para mínimos locais. Só se testou `k0 = 10·k`.
* **Estatística:** 5 seeds (3 em §14); desvios-padrão de 5 amostras são aproximados e o bootstrap usa pares (não resíduos). Em R1/R2 não há extrapolação (observa-se o voo todo); a extrapolação testa-se em R3 e na varredura de janela.
* **Física:** arrasto quadrático puro, sem vento, sem Magnus nem `ρ(y)`; os modelos alternativos de §14 são só linear e nulo.
* **Trabalho futuro:** descobrir o termo de arrasto (PINN + SINDy/rede para `f(v)`), PINN com incerteza (Bayesiana/ensembles) e pesos adaptativos.
""")

md("## 17. Checklist final de requisitos + como reproduzir")
md(r"""
**Checklist final** (verificado automaticamente em `RELATORIO_TESTES.md`, `make report`):

- [x] `simulate_projectile.py`, `classical_models.py` (poly 2/5/10, spline, MLP), `pinn_projectile.py`, `ode_fit.py`, `metrics.py`, `plotting.py`, `utils.py`
- [x] Regimes R1/R2/R3 idênticos para todos os modelos; 5 seeds
- [x] Interp vs extrap (§7) · Robustez ao ruído com 5 níveis (§8) · Resíduos + trajetórias impossíveis (§9)
- [x] Ablação `λ_phys` com 6 valores (§10) · Problema inverso `k` e `(k, v0, θ)` (§11) · Comparação visual (§7) · Métricas físicas (tabela §7)
- [x] Comparação com o ajuste da EDO, incerteza de `k` e física mal especificada, cada uma com conclusão própria (§12–14)
- [x] Conclusões "quando ganha / não ganha", limitações, modelo físico (§2, §15, §16)
- [x] Testes (`make test`), README, `requirements.txt`, Makefile; notebook executado de ponta a ponta
- [x] Referência: Raissi, Perdikaris & Karniadakis (2019), *Physics-informed neural networks*, J. Comput. Phys. 378, 686–707.

**Reproduzir:** `make all` (≈ 1 h em CPU), depois `make test` e `make report`. Seeds `{0,1,2,3,4}`; parâmetros em `configs/`.
""")
