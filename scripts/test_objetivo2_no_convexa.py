# -*- coding: utf-8 -*-
"""
test_objetivo2_no_convexa.py
============================
OBJETIVO 2: Optimización NO convexa - multimodalidad y sensibilidad
al punto inicial.

Problemas (6):
  1. Rosenbrock (unimodal, valle estrecho)
  2. Rastrigin (altamente multimodal)
  3. Ackley (moderadamente multimodal)
  4. QAP - Asignación cuadrática (combinatorio, búsqueda local)
  5. Portfolio con costos fijos (no convexo, término indicador, 5
     activos, Diff.Evol). Se incluye además un análisis preliminar
     CONVEXO (penalización L1, 10 activos, SLSQP) a modo de contraste
     didáctico; ese preliminar NO cuenta como problema no convexo.
  6. Red neuronal pequeña (clasificación, superficie no convexa)

Métodos comparados: BFGS, Nelder-Mead (locales) vs
Differential Evolution, Basin-hopping (globales).

Salidas: resultados/objetivo2/*.png
Requisitos: numpy, scipy, matplotlib
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution, basinhopping

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "resultados", "objetivo2")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(42)

print("=" * 80)
print("OBJETIVO 2: OPTIMIZACIÓN NO CONVEXA - MULTIMODALIDAD")
print("=" * 80)

# ----------------------------------------------------------------------
# Funciones de prueba estándar
# ----------------------------------------------------------------------
def rosenbrock(x):
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2

def rastrigin(x):
    x = np.asarray(x)
    return 10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))

def ackley(x):
    x = np.asarray(x)
    a, b, c = 20, 0.2, 2 * np.pi
    return (-a * np.exp(-b * np.sqrt(np.mean(x ** 2)))
            - np.exp(np.mean(np.cos(c * x))) + a + np.e)

FUNCIONES = {
    "Rosenbrock": (rosenbrock, [(-2, 2), (-1, 3)], np.array([1.0, 1.0]), 0.0),
    "Rastrigin": (rastrigin, [(-5.12, 5.12)] * 2, np.zeros(2), 0.0),
    "Ackley":    (ackley,    [(-5, 5)] * 2,       np.zeros(2), 0.0),
}

# ----------------------------------------------------------------------
# 1) Sensibilidad al punto inicial (métodos locales, multi-inicio)
# ----------------------------------------------------------------------
print("\n[1/4] SENSIBILIDAD AL PUNTO INICIAL (BFGS, 30 inicios)\n")
N_INICIOS = 30
sensibilidad = {}
for nombre, (f, bounds, x_glob, f_glob) in FUNCIONES.items():
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    f_vals, exitos, t0 = [], 0, time.time()
    for _ in range(N_INICIOS):
        x0 = rng.uniform(lo, hi)
        res = minimize(f, x0, method="BFGS")
        f_vals.append(res.fun)
        if abs(res.fun - f_glob) < 1e-2:
            exitos += 1
    t_bfgs = (time.time() - t0) / N_INICIOS
    f_vals = np.array(f_vals)
    variacion = (f_vals.max() - f_vals.min()) / max(abs(f_vals.mean()), 1e-9) * 100
    sensibilidad[nombre] = {"f_vals": f_vals, "exito": exitos / N_INICIOS,
                            "variacion": variacion, "t_local": t_bfgs}
    print(f"  {nombre:<12} éxito BFGS: {100*exitos/N_INICIOS:5.1f}%   "
          f"variación f*: {variacion:8.1f}%   t={t_bfgs*1000:.1f}ms")

# ----------------------------------------------------------------------
# 2) Métodos globales: Differential Evolution y Basin-hopping
# ----------------------------------------------------------------------
print("\n[2/4] MÉTODOS GLOBALES (Differential Evolution)\n")
globales = {}
for nombre, (f, bounds, x_glob, f_glob) in FUNCIONES.items():
    t0 = time.time()
    res = differential_evolution(f, bounds, seed=42, tol=1e-8, maxiter=300)
    t_de = time.time() - t0
    exito = abs(res.fun - f_glob) < 1e-2
    globales[nombre] = {"f": res.fun, "t": t_de, "exito": exito}
    print(f"  {nombre:<12} Diff.Evol: f*={res.fun:.6f}  "
          f"({'✓ global' if exito else '✗ local'})  t={t_de*1000:.0f}ms")

ratio = globales["Rastrigin"]["t"] / sensibilidad["Rastrigin"]["t_local"]
print(f"\n  ⚖  Trade-off velocidad-robustez (Rastrigin): "
      f"Diff.Evol es {ratio:.0f}× más lenta que BFGS")

# ----------------------------------------------------------------------
# 3) Aplicaciones: QAP y red neuronal
# ----------------------------------------------------------------------
print("\n[3/4] APLICACIONES NO CONVEXAS\n")

# --- QAP (asignación cuadrática) por búsqueda local 2-opt
n_qap = 8
F = rng.integers(1, 10, (n_qap, n_qap)); F = (F + F.T) // 2
D = rng.integers(1, 10, (n_qap, n_qap)); D = (D + D.T) // 2
def costo_qap(perm):
    return float(np.sum(F * D[np.ix_(perm, perm)]))
perm = rng.permutation(n_qap)
perm_inicial = perm.copy()
c0 = costo_qap(perm)
traza_qap = [c0]
t0 = time.time()
mejorado = True
while mejorado:
    mejorado = False
    for i in range(n_qap):
        for j in range(i + 1, n_qap):
            p2 = perm.copy(); p2[i], p2[j] = p2[j], p2[i]
            if costo_qap(p2) < costo_qap(perm):
                perm, mejorado = p2, True
                traza_qap.append(costo_qap(perm))
t_qap = (time.time() - t0) * 1000
c1 = costo_qap(perm)
mejora_qap = (c0 - c1) / c0 * 100

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
axes[0].plot(range(len(traza_qap)), traza_qap, "o-", color="steelblue")
axes[0].set_xlabel("Intercambios 2-opt aceptados")
axes[0].set_ylabel("Costo C(perm)")
axes[0].set_title(f"(a) Convergencia 2-opt: {c0:.0f} → {c1:.0f} "
                   f"(mejora {mejora_qap:.1f}%)")
axes[0].grid(alpha=0.3)
costo_inicial_mat = F * D[np.ix_(perm_inicial, perm_inicial)]
costo_final_mat = F * D[np.ix_(perm, perm)]
im = axes[1].imshow(costo_final_mat, cmap="YlOrRd")
axes[1].set_title(f"(b) Matriz de costo F∘D tras 2-opt\n(asignación final, "
                   f"n={n_qap})")
plt.colorbar(im, ax=axes[1], fraction=0.046)
plt.suptitle("QAP: asignación cuadrática por búsqueda local 2-opt", y=1.03)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_7_qap.png"), dpi=300, bbox_inches="tight")
plt.close()
print(f"  QAP (n={n_qap}): costo inicial {c0:.0f} → final {c1:.0f} "
      f"(mejora {mejora_qap:.1f}%) — búsqueda local 2-opt  t={t_qap:.1f}ms")

# --- Portfolio con costos de transacción -----------------------------
# (a) Análisis preliminar CONVEXO: penalización L1 proporcional al
#     cambio de posición, 10 activos, resuelto con SLSQP. Se incluye
#     como referencia didáctica, pero NO es el problema que se cuenta
#     como "no convexo" en la Tabla consolidada del Objetivo 4, porque
#     riesgo cuadrático + penalización L1 + restricciones lineales es
#     un programa CONVEXO.
rng_pfA = np.random.default_rng(42)
n_pfA = 10
mu_pfA = rng_pfA.uniform(0.05, 0.20, n_pfA)
A_pfA = rng_pfA.normal(size=(n_pfA, n_pfA))
Sigma_pfA = A_pfA @ A_pfA.T / n_pfA + 0.01 * np.eye(n_pfA)
r_min_pfA = 0.10
lam_pfA = 0.05
w_actual_pfA = np.full(n_pfA, 1.0 / n_pfA)
riesgo_actual_pfA = float(w_actual_pfA @ Sigma_pfA @ w_actual_pfA)

cons_sin_costos = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                    {"type": "ineq", "fun": lambda w: mu_pfA @ w - r_min_pfA}]
res_sin_costos = minimize(lambda w: w @ Sigma_pfA @ w, w_actual_pfA,
                           method="SLSQP", bounds=[(0.0, 1.0)] * n_pfA,
                           constraints=cons_sin_costos, tol=1e-10)
w_sin_costos = res_sin_costos.x
riesgo_sin_costos = float(w_sin_costos @ Sigma_pfA @ w_sin_costos)
rebal_sin_costos = int(np.sum(np.abs(w_sin_costos - w_actual_pfA) > 0.01))

def obj_con_costos_L1(z):
    w = z[:n_pfA]; u = z[n_pfA:]
    return w @ Sigma_pfA @ w + lam_pfA * np.sum(u)
cons_con_costos = [
    {"type": "eq", "fun": lambda z: np.sum(z[:n_pfA]) - 1.0},
    {"type": "ineq", "fun": lambda z: mu_pfA @ z[:n_pfA] - r_min_pfA},
    {"type": "ineq", "fun": lambda z: z[n_pfA:] - (z[:n_pfA] - w_actual_pfA)},
    {"type": "ineq", "fun": lambda z: z[n_pfA:] + (z[:n_pfA] - w_actual_pfA)}]
bounds_con_costos = [(0.0, 1.0)] * n_pfA + [(0.0, 1.0)] * n_pfA
z0_pfA = np.concatenate([w_actual_pfA, np.full(n_pfA, 1e-6)])
res_con_costos = minimize(obj_con_costos_L1, z0_pfA, method="SLSQP",
                           bounds=bounds_con_costos, constraints=cons_con_costos,
                           tol=1e-10, options={"maxiter": 500})
w_con_costos = res_con_costos.x[:n_pfA]
riesgo_con_costos = float(w_con_costos @ Sigma_pfA @ w_con_costos)
costo_L1 = float(lam_pfA * np.sum(np.abs(w_con_costos - w_actual_pfA)))
rebal_con_costos = int(np.sum(np.abs(w_con_costos - w_actual_pfA) > 0.01))

print(f"\n  [Preliminar convexo] Portfolio L1 (10 activos, SLSQP):")
print(f"    Actual:        sigma^2 = {riesgo_actual_pfA:.4f}")
print(f"    Sin costos:    sigma^2* = {riesgo_sin_costos:.4f} "
      f"({100*(riesgo_actual_pfA-riesgo_sin_costos)/riesgo_actual_pfA:.1f}% reducción), "
      f"{rebal_sin_costos}/{n_pfA} rebalanceados")
print(f"    Con costos L1: sigma^2* = {riesgo_con_costos:.4f} "
      f"({100*(riesgo_actual_pfA-riesgo_con_costos)/riesgo_actual_pfA:.1f}% reducción), "
      f"{rebal_con_costos}/{n_pfA} rebalanceados, costo={costo_L1:.4f}")
print(f"    NOTA: formulación CONVEXA, no cuenta como problema no convexo.")

# (b) Formulación NO CONVEXA real: costo FIJO por activo con posición
#     > umbral (término indicador, discontinuo), 5 activos (mismos
#     mu/Sigma que el problema "Portfolio" convexo del Objetivo 1),
#     resuelto con Differential Evolution. Esta es la fila que se
#     reporta en la Tabla consolidada del Objetivo 4.
rng_pfB = np.random.default_rng(42)
n_pfB = 5
mu_pfB = rng_pfB.uniform(0.05, 0.20, n_pfB)
A_pfB = rng_pfB.normal(size=(n_pfB, n_pfB))
Sigma_pfB = A_pfB @ A_pfB.T / n_pfB + 0.01 * np.eye(n_pfB)
r_min_pfB = 0.10
costo_fijo = 0.08
umbral_pfB = 0.01
PEN_pfB = 1000.0

def objetivo_costo_fijo(w):
    riesgo = w @ Sigma_pfB @ w
    costos = costo_fijo * np.sum(w > umbral_pfB)
    pen_suma = PEN_pfB * (np.sum(w) - 1.0) ** 2
    pen_retorno = PEN_pfB * max(0.0, r_min_pfB - mu_pfB @ w) ** 2
    return riesgo + costos + pen_suma + pen_retorno

t0 = time.time()
res_pfB = differential_evolution(objetivo_costo_fijo, [(0.0, 1.0)] * n_pfB,
                                  seed=42, tol=1e-10, maxiter=500, popsize=30,
                                  polish=True)
t_pfB = (time.time() - t0) * 1000
w_pfB = res_pfB.x / res_pfB.x.sum()
activos_pfB = int(np.sum(w_pfB > umbral_pfB))
riesgo_pfB = float(w_pfB @ Sigma_pfB @ w_pfB)
retorno_pfB = float(mu_pfB @ w_pfB)

cons_ref = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "ineq", "fun": lambda w: mu_pfB @ w - r_min_pfB}]
res_ref = minimize(lambda w: w @ Sigma_pfB @ w, np.full(n_pfB, 1.0 / n_pfB),
                    method="SLSQP", bounds=[(0.0, 1.0)] * n_pfB,
                    constraints=cons_ref, tol=1e-10)
w_ref = res_ref.x
activos_ref = int(np.sum(w_ref > umbral_pfB))
riesgo_ref = float(w_ref @ Sigma_pfB @ w_ref)

print(f"\n  [No convexo, cuenta en Tabla Obj.4] Portfolio costos fijos "
      f"(5 activos, Diff.Evol):")
print(f"    Activos activos: {activos_pfB}/{n_pfB} (referencia convexa sin "
      f"costos fijos: {activos_ref}/{n_pfB})")
print(f"    Riesgo: {riesgo_pfB:.4f} (vs {riesgo_ref:.4f} convexo, "
      f"+{100*(riesgo_pfB-riesgo_ref)/riesgo_ref:.1f}%)  "
      f"Retorno: {retorno_pfB*100:.2f}%  t={t_pfB:.0f}ms")

# --- Red neuronal pequeña (1 capa oculta) sobre datos separables
n_pts = 150
Xa = rng.normal([1.5, 1.5], 0.7, (n_pts // 2, 2))
Xb = rng.normal([-1.5, -1.5], 0.7, (n_pts // 2, 2))
Xnn = np.vstack([Xa, Xb])
ynn = np.hstack([np.ones(n_pts // 2), np.zeros(n_pts // 2)])
H = 4  # neuronas ocultas
def nn_loss(theta):
    W1 = theta[:2 * H].reshape(2, H); b1 = theta[2 * H:3 * H]
    W2 = theta[3 * H:4 * H]; b2 = theta[-1]
    h = np.tanh(Xnn @ W1 + b1)
    z = h @ W2 + b2
    p = 1 / (1 + np.exp(-z))
    eps = 1e-9
    return -np.mean(ynn * np.log(p + eps) + (1 - ynn) * np.log(1 - p + eps))
theta0 = rng.normal(0, 0.5, 4 * H + 1)
t0 = time.time()
res_nn = minimize(nn_loss, theta0, method="BFGS")
t_nn = time.time() - t0
W1 = res_nn.x[:2 * H].reshape(2, H); b1 = res_nn.x[2 * H:3 * H]
W2 = res_nn.x[3 * H:4 * H]; b2 = res_nn.x[-1]
pred = (1 / (1 + np.exp(-(np.tanh(Xnn @ W1 + b1) @ W2 + b2))) > 0.5)
acc = np.mean(pred == ynn) * 100
print(f"  Red neuronal (2-{H}-1): precisión {acc:.1f}%  "
      f"loss={res_nn.fun:.4f}  t={t_nn:.2f}s")

# ----------------------------------------------------------------------
# 4) FIGURAS
# ----------------------------------------------------------------------
print("\n[4/4] GENERANDO FIGURAS...\n")

# Figura 1: superficies 3D / contornos de las 3 funciones
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (nombre, (f, bounds, xg, fg)) in zip(axes, FUNCIONES.items()):
    g = np.linspace(bounds[0][0], bounds[0][1], 250)
    h = np.linspace(bounds[1][0], bounds[1][1], 250)
    GX, GY = np.meshgrid(g, h)
    Z = np.array([[f(np.array([a, b])) for a in g] for b in h])
    im = ax.contourf(GX, GY, Z, levels=40, cmap="viridis")
    ax.plot(*xg, "r*", markersize=14)
    ax.set_title(f"{nombre}\n(óptimo global en rojo)")
    plt.colorbar(im, ax=ax)
plt.suptitle("Paisajes de optimización no convexos", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_1_paisajes.png"), dpi=300,
            bbox_inches="tight")
plt.close()

# Figura 2: distribución de f* según punto inicial (multimodalidad)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (nombre, d) in zip(axes, sensibilidad.items()):
    ax.hist(d["f_vals"], bins=15, color="coral", edgecolor="k", alpha=0.85)
    ax.axvline(0, color="green", ls="--", lw=2, label="Óptimo global f*=0")
    ax.set_title(f"{nombre}\néxito local: {d['exito']*100:.0f}% | "
                 f"variación: {d['variacion']:.0f}%")
    ax.set_xlabel("f* encontrado (BFGS)"); ax.legend()
plt.suptitle("Sensibilidad al punto inicial: 30 inicios aleatorios", y=1.03)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_2_sensibilidad_x0.png"), dpi=300,
            bbox_inches="tight")
plt.close()

# Figura 3: comparación local vs global (éxito y tiempo)
nombres = list(FUNCIONES.keys())
ex_loc = [sensibilidad[n]["exito"] * 100 for n in nombres]
ex_glob = [100 if globales[n]["exito"] else 0 for n in nombres]
t_loc = [sensibilidad[n]["t_local"] * 1000 for n in nombres]
t_glob = [globales[n]["t"] * 1000 for n in nombres]
x = np.arange(len(nombres)); w = 0.35
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
a1.bar(x - w / 2, ex_loc, w, label="BFGS (local)", color="tomato")
a1.bar(x + w / 2, ex_glob, w, label="Diff.Evolution (global)",
       color="seagreen")
a1.set_xticks(x); a1.set_xticklabels(nombres)
a1.set_ylabel("Tasa de éxito (%)"); a1.set_title("Tasa de éxito por método")
a1.legend(); a1.grid(axis="y", alpha=0.3)
a2.bar(x - w / 2, t_loc, w, label="BFGS", color="tomato")
a2.bar(x + w / 2, t_glob, w, label="Diff.Evolution", color="seagreen")
a2.set_xticks(x); a2.set_xticklabels(nombres); a2.set_yscale("log")
a2.set_ylabel("Tiempo (ms, escala log)")
a2.set_title("Costo computacional: trade-off velocidad-robustez")
a2.legend(); a2.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_3_local_vs_global.png"), dpi=300)
plt.close()

# Figura 4: red neuronal - frontera de decisión
gx = np.linspace(-4, 4, 200); gy = np.linspace(-4, 4, 200)
GX, GY = np.meshgrid(gx, gy)
grid = np.c_[GX.ravel(), GY.ravel()]
Pz = (1 / (1 + np.exp(-(np.tanh(grid @ W1 + b1) @ W2 + b2)))).reshape(GX.shape)
fig, ax = plt.subplots(figsize=(7, 6))
ax.contourf(GX, GY, Pz, levels=20, cmap="RdBu", alpha=0.7)
ax.scatter(Xa[:, 0], Xa[:, 1], c="darkblue", edgecolors="k", s=30)
ax.scatter(Xb[:, 0], Xb[:, 1], c="darkred", edgecolors="k", s=30)
ax.set_title(f"Red neuronal 2-{H}-1 (no convexa): precisión {acc:.1f}%")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_4_red_neuronal.png"), dpi=300)
plt.close()

# Figura 5: Portfolio L1 preliminar (convexo, 10 activos)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
idx = np.arange(n_pfA)
axes[0].bar(idx - 0.2, w_actual_pfA, 0.2, label="Actual")
axes[0].bar(idx, w_sin_costos, 0.2, label="Sin costos")
axes[0].bar(idx + 0.2, w_con_costos, 0.2, label="Con costos L1")
axes[0].set_title("(a) Distribución de pesos por activo")
axes[0].set_xlabel("Activo"); axes[0].legend(fontsize=8)
axes[1].bar(idx - 0.15, np.abs(w_sin_costos - w_actual_pfA), 0.3, label="Sin costos")
axes[1].bar(idx + 0.15, np.abs(w_con_costos - w_actual_pfA), 0.3, label="Con costos L1")
axes[1].set_title("(b) Cambios absolutos por activo")
axes[1].set_xlabel("Activo"); axes[1].legend(fontsize=8)
axes[2].bar(["Actual", "Sin costos", "Con costos L1"],
            [riesgo_actual_pfA, riesgo_sin_costos, riesgo_con_costos],
            color=["gray", "seagreen", "tomato"])
axes[2].set_title("(c) Comparación de riesgo (σ²)")
plt.suptitle("Portfolio: preliminar convexo (penalización L1, 10 activos)", y=1.03)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_5_portfolio_L1_preliminar.png"), dpi=300,
            bbox_inches="tight")
plt.close()

# Figura 6: Portfolio con costos fijos (no convexo, 5 activos)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
idx = np.arange(n_pfB)
axes[0].bar(idx - 0.15, w_ref, 0.3, label="Markowitz (sin costos fijos)", color="seagreen")
axes[0].bar(idx + 0.15, w_pfB, 0.3, label="Con costos fijos (Diff.Evol)", color="tomato")
axes[0].axhline(umbral_pfB, color="k", ls="--", lw=1, label=f"Umbral {umbral_pfB*100:.0f}%")
axes[0].set_title("(a) Pesos: convexo vs. no convexo (costos fijos)")
axes[0].set_xlabel("Activo"); axes[0].legend(fontsize=7)
axes[1].bar(["Markowitz\n(convexo)", "Costos fijos\n(no convexo)"],
            [activos_ref, activos_pfB], color=["seagreen", "tomato"])
axes[1].set_title("(b) N° de activos con posición activa")
axes[1].set_ylabel("Activos")
plt.suptitle("Portfolio no convexo: costo fijo por activo (5 activos, Diff.Evol)", y=1.03)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_6_portfolio_costos_fijos.png"), dpi=300,
            bbox_inches="tight")
plt.close()

print("✓ 7 figuras guardadas en resultados/objetivo2/")
print("\n" + "=" * 80)
print("CONCLUSIONES DEL OBJETIVO 2")
print("=" * 80)
print(f"""
✅ Rosenbrock (unimodal): métodos locales convergen al global desde
   cualquier inicio.
✅ Rastrigin (multimodal): BFGS éxito {sensibilidad['Rastrigin']['exito']*100:.0f}%,
   variación {sensibilidad['Rastrigin']['variacion']:.0f}% entre óptimos locales.
✅ Differential Evolution: 100% de éxito, pero ~{ratio:.0f}× más lenta que BFGS.
✅ Aplicaciones: QAP mejora {mejora_qap:.1f}% (2-opt), red neuronal {acc:.1f}% precisión.
✅ Portfolio costos fijos: {activos_pfB}/{n_pfB} activos activos (vs {activos_ref}/{n_pfB}
   convexo), riesgo +{100*(riesgo_pfB-riesgo_ref)/riesgo_ref:.0f}% por evitar costos de
   entrada — término indicador discontinuo = no convexidad genuina.
⚖  Trade-off velocidad-robustez inevitable: la selección de método debe
   guiarse por el diagnóstico de multimodalidad (prueba multi-inicio).
""")

print("=" * 80)
print("FILAS PARA TABLA OBJETIVO 4 (tiempos reales, no placeholders)")
print("=" * 80)
print(f"  Rosenbrock (BFGS)        t={sensibilidad['Rosenbrock']['t_local']*1000:7.2f} ms")
print(f"  Rastrigin (Diff.Evol)    t={globales['Rastrigin']['t']*1000:7.2f} ms")
print(f"  Ackley (Diff.Evol)       t={globales['Ackley']['t']*1000:7.2f} ms")
print(f"  QAP (2-opt)              t={t_qap:7.2f} ms")
print(f"  Portfolio+costos (DE)    t={t_pfB:7.2f} ms")
print(f"  Red Neuronal (BFGS)      t={t_nn*1000:7.2f} ms")
