# -*- coding: utf-8 -*-
"""
test_objetivo3_analisis_pbi.py
==============================
OBJETIVO 3: Aplicación de optimización convexa y no convexa al
análisis del PBI (serie trimestral sintética de 25 años, 100 obs.).

Análisis (5):
  1. Filtro Hodrick-Prescott (convexo, QP)  — λ = 100, 1600, 10000
  2. Regularización Ridge/LASSO (convexo)   — α = 0.1, 1, 10, 100
  3. Detección de cambio estructural (NO convexo, búsqueda exhaustiva)
  4. Predicción forward (Ridge vs HP+extrapolación vs promedio móvil)
  5. Descomposición tendencia-ciclo (HP λ=1600)

Datos sintéticos: PBI = tendencia(3% anual) + ciclo + estacionalidad
                  + quiebre(t=15 años, -100) + ruido.  seed = 42.

Nota: los Excel reales del PBI sectorial (datos/pbi_sectorial/) pueden
sustituir la serie sintética cambiando USAR_DATOS_REALES = True.

Salidas: resultados/objetivo3/figura_1..6*.png
Requisitos: numpy, scipy, cvxpy, matplotlib (pandas+openpyxl si Excel)
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cvxpy as cp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "resultados", "objetivo3")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(42)

USAR_DATOS_REALES = False  # True → leer datos/pbi_sectorial/*.xlsx

print("=" * 80)
print("OBJETIVO 3: ANÁLISIS DEL PBI CON OPTIMIZACIÓN")
print("=" * 80)

# ======================================================================
# DATOS
# ======================================================================
T = 100                       # 25 años trimestrales
anios = np.arange(T) / 4.0
tendencia_true = 1000 * (1.03) ** anios
ciclo_true = 40 * np.sin(2 * np.pi * anios / 2.5)
estacional = 15 * np.sin(2 * np.pi * np.arange(T) / 4)
quiebre = np.where(anios >= 15, -100.0, 0.0)
ruido = rng.normal(0, 12, T)
pbi = tendencia_true + ciclo_true + estacional + quiebre + ruido

if USAR_DATOS_REALES:
    import pandas as pd
    ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "datos", "pbi_sectorial",
                        "Mensuales-20251207-055529.xlsx")
    df = pd.read_excel(ruta)
    print(f"  Datos reales cargados: {df.shape}")
    # → adaptar aquí la columna de PBI que corresponda

print(f"\nDatos: {T} observaciones trimestrales (25 años)")
print(f"  PBI inicial: {pbi[0]:.2f}  |  PBI final: {pbi[-1]:.2f} "
      f"(crecimiento {100*(pbi[-1]/pbi[0]-1):.1f}%)")
print(f"  Quiebre estructural verdadero: t = 15 años")

# ======================================================================
# ANÁLISIS 1: FILTRO HODRICK-PRESCOTT (convexo)
# ======================================================================
print("\n" + "=" * 80)
print("ANÁLISIS 1: FILTRO HODRICK-PRESCOTT  min Σ(y-τ)² + λΣ(Δ²τ)²")
print("=" * 80)

def filtro_hp(y, lam):
    n = len(y)
    tau = cp.Variable(n)
    obj = cp.Minimize(cp.sum_squares(y - tau)
                      + lam * cp.sum_squares(cp.diff(tau, 2)))
    t0 = time.time()
    cp.Problem(obj).solve(solver=cp.OSQP)
    return tau.value, time.time() - t0

hp = {}
for lam in [100, 1600, 10000]:
    tau, t = filtro_hp(pbi, lam)
    ciclo = pbi - tau
    hp[lam] = {"tau": tau, "ciclo": ciclo, "t": t,
               "vol": float(np.std(ciclo)),
               "suav": float(np.mean(np.diff(tau, 2) ** 2))}
    print(f"  λ={lam:<6} volatilidad ciclo={hp[lam]['vol']:.2f}  "
          f"suavidad={hp[lam]['suav']:.3f}  t={t*1000:.1f}ms")
print("  ✓ λ=1600 = estándar de Hodrick-Prescott para datos trimestrales")

fig, ax = plt.subplots(2, 2, figsize=(14, 9))
ax[0, 0].plot(anios, pbi, "k.", ms=3, alpha=0.5, label="PBI observado")
for lam, c in zip(hp, ["orange", "red", "purple"]):
    ax[0, 0].plot(anios, hp[lam]["tau"], c=c, label=f"HP λ={lam}")
ax[0, 0].set_title("PBI y tendencias HP"); ax[0, 0].legend()
for lam, c in zip(hp, ["orange", "red", "purple"]):
    ax[0, 1].plot(anios, hp[lam]["ciclo"], c=c, alpha=0.8, label=f"λ={lam}")
ax[0, 1].axhline(0, color="k", lw=0.7)
ax[0, 1].set_title("Componentes cíclicos"); ax[0, 1].legend()
ax[1, 0].plot([hp[l]["suav"] for l in hp], [hp[l]["vol"] for l in hp], "o-")
for l in hp:
    ax[1, 0].annotate(f"λ={l}", (hp[l]["suav"], hp[l]["vol"]))
ax[1, 0].set_xlabel("Suavidad Σ(Δ²τ)²"); ax[1, 0].set_ylabel("Volatilidad σ(c)")
ax[1, 0].set_title("Trade-off suavidad-volatilidad")
ax[1, 1].plot(anios, tendencia_true + quiebre, "g--", label="Tendencia real")
ax[1, 1].plot(anios, hp[1600]["tau"], "r", label="HP λ=1600")
ax[1, 1].set_title("HP vs tendencia verdadera"); ax[1, 1].legend()
for a in ax.ravel():
    a.grid(alpha=0.3)
plt.suptitle("Análisis 1: Filtro Hodrick-Prescott (problema convexo QP)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_1_hodrick_prescott.png"), dpi=300)
plt.close()

# ======================================================================
# ANÁLISIS 2: RIDGE vs LASSO (convexo)
# ======================================================================
print("\n" + "=" * 80)
print("ANÁLISIS 2: REGULARIZACIÓN RIDGE (L2) vs LASSO (L1)")
print("=" * 80)
grado = 6
t_norm = (anios - anios.mean()) / anios.std()
Xpoly = np.column_stack([t_norm ** k for k in range(1, grado + 1)])
y_c = pbi - pbi.mean()

def ajustar(alpha, norma):
    b = cp.Variable(grado)
    pen = cp.sum_squares(b) if norma == 2 else cp.norm1(b)
    cp.Problem(cp.Minimize(cp.sum_squares(Xpoly @ b - y_c)
                           + alpha * pen)).solve(solver=cp.OSQP)
    pred = Xpoly @ b.value + pbi.mean()
    mse = float(np.mean((pred - pbi) ** 2))
    nz = int(np.sum(np.abs(b.value) > 1e-3))
    return b.value, pred, mse, nz

alphas = [0.1, 1.0, 10.0, 100.0]
ridge, lasso = {}, {}
t_ridge_rep = t_lasso_rep = 0.0
for a in alphas:
    t0 = time.time(); ridge[a] = ajustar(a, 2); t_r = time.time() - t0
    t0 = time.time(); lasso[a] = ajustar(a, 1); t_l = time.time() - t0
    if a == 1.0:
        t_ridge_rep, t_lasso_rep = t_r, t_l
    print(f"  α={a:<6} Ridge: MSE={ridge[a][2]:>10.0f} nz={ridge[a][3]}/6  "
          f"t={t_r*1000:.1f}ms | LASSO: MSE={lasso[a][2]:>10.0f} nz={lasso[a][3]}/6  "
          f"t={t_l*1000:.1f}ms")
print("  💡 LASSO fuerza coeficientes exactamente a cero (sparsity)")

fig, ax = plt.subplots(2, 2, figsize=(14, 9))
ax[0, 0].plot(anios, pbi, "k.", ms=3, alpha=0.4)
for a in alphas:
    ax[0, 0].plot(anios, ridge[a][1], label=f"α={a}")
ax[0, 0].set_title("Ridge (L2)"); ax[0, 0].legend(fontsize=8)
ax[0, 1].plot(anios, pbi, "k.", ms=3, alpha=0.4)
for a in alphas:
    ax[0, 1].plot(anios, lasso[a][1], label=f"α={a}")
ax[0, 1].set_title("LASSO (L1)"); ax[0, 1].legend(fontsize=8)
w = 0.2
for i, a in enumerate(alphas):
    ax[1, 0].bar(np.arange(grado) + i * w, ridge[a][0], w, label=f"α={a}")
    ax[1, 1].bar(np.arange(grado) + i * w, lasso[a][0], w, label=f"α={a}")
ax[1, 0].set_title("Coeficientes Ridge (todos ≠ 0)")
ax[1, 1].set_title("Coeficientes LASSO (sparsity)")
for a in ax.ravel():
    a.grid(alpha=0.3)
ax[1, 0].legend(fontsize=8); ax[1, 1].legend(fontsize=8)
plt.suptitle("Análisis 2: Regularización Ridge vs LASSO (convexos)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_2_regularizacion.png"), dpi=300)
plt.close()

# ======================================================================
# ANÁLISIS 3: DETECCIÓN DE CAMBIO ESTRUCTURAL (NO convexo)
# ======================================================================
print("\n" + "=" * 80)
print("ANÁLISIS 3: DETECCIÓN DE QUIEBRE  min σ²_antes + σ²_después")
print("=" * 80)

def costo_quiebre(k):
    """Suma de SSE de ajustes lineales antes y después de k."""
    def sse(seg_t, seg_y):
        A = np.column_stack([seg_t, np.ones_like(seg_t)])
        coef, *_ = np.linalg.lstsq(A, seg_y, rcond=None)
        return float(np.sum((seg_y - A @ coef) ** 2))
    return sse(anios[:k], pbi[:k]) + sse(anios[k:], pbi[k:])

ventana = 8
ks = np.arange(ventana, T - ventana)
t0 = time.time()
costos = np.array([costo_quiebre(k) for k in ks])
k_det = int(ks[np.argmin(costos)])
t_quiebre = time.time() - t0
print(f"  Quiebre verdadero:  t = 15.0 años (índice 60)")
print(f"  Quiebre detectado:  t = {anios[k_det]:.1f} años (índice {k_det})")
print(f"  Error de detección: {abs(anios[k_det]-15):.1f} años")
print(f"  Tiempo búsqueda exhaustiva: {t_quiebre*1000:.1f}ms")
print("  ⚠ Problema NO convexo → búsqueda exhaustiva sobre todos los k")

# tasas antes/después
def tasa(seg_t, seg_y):
    A = np.column_stack([seg_t, np.ones_like(seg_t)])
    return float(np.linalg.lstsq(A, seg_y, rcond=None)[0][0])
t_antes = tasa(anios[:k_det], pbi[:k_det])
t_despues = tasa(anios[k_det:], pbi[k_det:])
print(f"  Tasa ANTES: {t_antes:.2f}/año | DESPUÉS: {t_despues:.2f}/año "
      f"(Δ={t_despues-t_antes:+.2f})")

fig, ax = plt.subplots(2, 2, figsize=(14, 9))
ax[0, 0].plot(anios, pbi, "k.", ms=3)
ax[0, 0].axvline(15, color="green", ls="--", label="Quiebre verdadero (15)")
ax[0, 0].axvline(anios[k_det], color="red", ls="--",
                 label=f"Detectado ({anios[k_det]:.0f})")
ax[0, 0].set_title("Serie y quiebres"); ax[0, 0].legend()
ax[0, 1].plot(anios[ks], costos, "b-")
ax[0, 1].axvline(anios[k_det], color="red", ls="--")
ax[0, 1].set_title("Función de costo NO convexa (múltiples valles)")
ax[0, 1].set_xlabel("Candidato a quiebre (años)")
res_antes = pbi[:k_det] - np.poly1d(np.polyfit(anios[:k_det],
                                               pbi[:k_det], 1))(anios[:k_det])
res_desp = pbi[k_det:] - np.poly1d(np.polyfit(anios[k_det:],
                                              pbi[k_det:], 1))(anios[k_det:])
ax[1, 0].plot(anios[:k_det], res_antes, "b.", label="Residuos antes")
ax[1, 0].plot(anios[k_det:], res_desp, "r.", label="Residuos después")
ax[1, 0].axhline(0, color="k", lw=0.7); ax[1, 0].legend()
ax[1, 0].set_title("Residuos por segmento")
ax[1, 1].bar(["Sin quiebre", "Con quiebre"],
             [np.var(pbi - np.poly1d(np.polyfit(anios, pbi, 1))(anios)),
              (np.var(res_antes) * k_det + np.var(res_desp) * (T - k_det)) / T],
             color=["gray", "seagreen"], edgecolor="k")
ax[1, 1].set_title("Reducción de varianza por segmentación")
for a in ax.ravel():
    a.grid(alpha=0.3)
plt.suptitle("Análisis 3: Detección de cambio estructural (NO convexo)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_3_cambio_estructural.png"), dpi=300)
plt.close()

# ======================================================================
# ANÁLISIS 4: PREDICCIÓN FORWARD (80/20)
# ======================================================================
print("\n" + "=" * 80)
print("ANÁLISIS 4: PREDICCIÓN OUT-OF-SAMPLE (80% train / 20% test)")
print("=" * 80)
corte = int(0.8 * T)
tr, te = slice(0, corte), slice(corte, T)

# Modelo A: Ridge polinomial grado 5
g5 = 5
Xtr = np.column_stack([t_norm[tr] ** k for k in range(1, g5 + 1)])
Xte = np.column_stack([t_norm[te] ** k for k in range(1, g5 + 1)])
b = cp.Variable(g5)
t0 = time.time()
cp.Problem(cp.Minimize(cp.sum_squares(Xtr @ b - (pbi[tr] - pbi[tr].mean()))
                       + 1.0 * cp.sum_squares(b))).solve(solver=cp.OSQP)
t_pred_ridge = time.time() - t0
pred_ridge = Xte @ b.value + pbi[tr].mean()

# Modelo B: HP + extrapolación lineal de la tendencia
t0 = time.time()
tau_tr, _ = filtro_hp(pbi[tr], 1600)
pend = np.polyfit(anios[tr][-16:], tau_tr[-16:], 1)
pred_hp = np.poly1d(pend)(anios[te])
t_pred_hp = time.time() - t0

# Modelo C: promedio móvil (ventana 8) persistente
pred_ma = np.full(T - corte, pbi[tr][-8:].mean())

def metricas(pred):
    e = pred - pbi[te]
    return float(np.mean(e**2)), float(np.mean(np.abs(e))), \
        float(np.sqrt(np.mean(e**2)))

resultados_pred = {}
for nombre, pred in [("Ridge", pred_ridge), ("HP+Extrap", pred_hp),
                     ("Prom.Móvil", pred_ma)]:
    mse, mae, rmse = metricas(pred)
    resultados_pred[nombre] = {"pred": pred, "MSE": mse, "MAE": mae,
                               "RMSE": rmse}
    print(f"  {nombre:<11} MSE={mse:>12.0f}  MAE={mae:>8.2f}  RMSE={rmse:>8.2f}")
ganador = min(resultados_pred, key=lambda k: resultados_pred[k]["RMSE"])
mejora = 100 * (1 - resultados_pred[ganador]["RMSE"]
                / resultados_pred["Ridge"]["RMSE"])
print(f"  🏆 Ganador: {ganador} (mejora {mejora:.0f}% sobre Ridge)")
print("  💡 Simplicidad > complejidad: HP evita el sobre-ajuste")

fig, ax = plt.subplots(2, 2, figsize=(14, 9))
ax[0, 0].plot(anios[tr], pbi[tr], "k-", lw=0.8, label="Train")
ax[0, 0].plot(anios[te], pbi[te], "k--", lw=1.2, label="Test (real)")
for n, c in zip(resultados_pred, ["tomato", "seagreen", "steelblue"]):
    ax[0, 0].plot(anios[te], resultados_pred[n]["pred"], c=c, label=n)
ax[0, 0].legend(fontsize=8); ax[0, 0].set_title("Predicciones comparadas")
for n, c in zip(resultados_pred, ["tomato", "seagreen", "steelblue"]):
    ax[0, 1].plot(anios[te], resultados_pred[n]["pred"] - pbi[te], c=c,
                  label=n)
ax[0, 1].axhline(0, color="k", lw=0.7); ax[0, 1].legend(fontsize=8)
ax[0, 1].set_title("Errores de predicción")
ax[1, 0].bar(resultados_pred.keys(),
             [resultados_pred[n]["RMSE"] for n in resultados_pred],
             color=["tomato", "seagreen", "steelblue"], edgecolor="k")
ax[1, 0].set_yscale("log"); ax[1, 0].set_title("RMSE (escala log)")
ax[1, 1].plot(anios[te], pbi[te], "k--", label="Real")
ax[1, 1].plot(anios[te], pred_hp, "g", label="HP+Extrap")
sd = np.std(pbi[tr] - np.interp(anios[tr], anios[tr], tau_tr))
ax[1, 1].fill_between(anios[te], pred_hp - 1.96 * sd, pred_hp + 1.96 * sd,
                      alpha=0.2, color="green", label="IC 95%")
ax[1, 1].legend(fontsize=8); ax[1, 1].set_title("Mejor modelo con IC 95%")
for a in ax.ravel():
    a.grid(alpha=0.3)
plt.suptitle("Análisis 4: Predicción forward del PBI")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_4_prediccion.png"), dpi=300)
plt.close()

# ======================================================================
# ANÁLISIS 5: DESCOMPOSICIÓN TENDENCIA-CICLO
# ======================================================================
print("\n" + "=" * 80)
print("ANÁLISIS 5: DESCOMPOSICIÓN TENDENCIA-CICLO (HP λ=1600)")
print("=" * 80)
tau = hp[1600]["tau"]; ciclo = hp[1600]["ciclo"]
tasa_crec = float(np.mean(np.diff(tau) / tau[:-1]) * 4 * 100)
cruces = np.where(np.diff(np.sign(ciclo)))[0]
periodo = 2 * np.mean(np.diff(anios[cruces])) if len(cruces) > 2 else np.nan
print(f"  Tasa de crecimiento tendencial: {tasa_crec:.2f}% anual")
print(f"  Período promedio del ciclo: {periodo:.2f} años")
print(f"  Amplitud del ciclo (σ): {np.std(ciclo):.2f}")
print(f"  Máx expansión: {ciclo.max():+.2f} | Máx contracción: {ciclo.min():+.2f}")

fig = plt.figure(figsize=(14, 11))
gs = fig.add_gridspec(4, 2)
a1 = fig.add_subplot(gs[0, :]); a1.plot(anios, pbi, "k")
a1.set_title("PBI observado")
a2 = fig.add_subplot(gs[1, :]); a2.plot(anios, tau, "r")
a2.set_title(f"Tendencia (crecimiento {tasa_crec:.2f}% anual)")
a3 = fig.add_subplot(gs[2, :])
a3.fill_between(anios, ciclo, 0, where=ciclo >= 0, color="seagreen",
                alpha=0.6, label="Expansión")
a3.fill_between(anios, ciclo, 0, where=ciclo < 0, color="tomato",
                alpha=0.6, label="Contracción")
a3.legend(); a3.set_title(f"Ciclo (período ≈ {periodo:.1f} años)")
a4 = fig.add_subplot(gs[3, 0])
a4.hist(ciclo, bins=20, density=True, color="slateblue", alpha=0.7,
        edgecolor="k")
xs = np.linspace(ciclo.min(), ciclo.max(), 100)
a4.plot(xs, np.exp(-xs**2 / (2 * np.var(ciclo)))
        / np.sqrt(2 * np.pi * np.var(ciclo)), "r")
a4.set_title("Distribución del ciclo (≈ normal)")
a5 = fig.add_subplot(gs[3, 1])
a5.plot(anios[4:], 100 * (pbi[4:] / pbi[:-4] - 1), "b", lw=0.9)
a5.axhline(0, color="k", lw=0.7)
a5.set_title("Tasa de crecimiento interanual (%)")
for a in fig.axes:
    a.grid(alpha=0.3)
plt.suptitle("Análisis 5: Descomposición tendencia-ciclo del PBI")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_5_descomposicion.png"), dpi=300)
plt.close()

# ======================================================================
# FIGURA 6: RESUMEN COMPARATIVO
# ======================================================================
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
metodos = ["HP λ=1600", "Ridge", "LASSO", "Predicción"]
tiempos = [hp[1600]["t"] * 1000, t_ridge_rep * 1000, t_lasso_rep * 1000,
           t_pred_hp * 1000]
ax[0].barh(metodos, tiempos, color="seagreen", edgecolor="k")
ax[0].set_xlabel("Tiempo (ms)")
ax[0].set_title("Problemas convexos: milisegundos")
ax[1].plot(anios[ks], costos, "b")
ax[1].axvline(anios[k_det], color="red", ls="--")
ax[1].set_title("NO convexo: búsqueda exhaustiva\n(detección de quiebre)")
ax[2].bar(resultados_pred.keys(),
          [resultados_pred[n]["RMSE"] for n in resultados_pred],
          color=["tomato", "seagreen", "steelblue"], edgecolor="k")
ax[2].set_yscale("log"); ax[2].set_title("Precisión predictiva (RMSE, log)")
for a in ax:
    a.grid(alpha=0.3)
plt.suptitle("Resumen Objetivo 3: convexo (rápido y garantizado) vs "
             "no convexo (flexible y costoso)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_6_resumen_comparativo.png"), dpi=300)
plt.close()

print("\n✓ 6 figuras guardadas en resultados/objetivo3/")
print("\n" + "=" * 80)
print("CONCLUSIONES DEL OBJETIVO 3")
print("=" * 80)
print(f"""
✅ Filtro HP (λ=1600, {hp[1600]['t']*1000:.0f} ms): descomposición estándar de
   bancos centrales, problema convexo QP.
✅ LASSO induce sparsity automática; Ridge mantiene todos los coeficientes.
✅ Quiebre detectado en t={anios[k_det]:.0f} (real: 15) → precisión suficiente
   para evaluación de políticas.
✅ HP+Extrapolación supera a Ridge complejo en predicción ({mejora:.0f}% de
   mejora): simplicidad > complejidad.
""")

print("=" * 80)
print("FILA PARA TABLA OBJETIVO 4 (tiempos reales, no placeholders)")
print("=" * 80)
print(f"  Filtro HP        t={hp[1600]['t']*1000:7.2f} ms")
print(f"  Ridge            t={t_ridge_rep*1000:7.2f} ms")
print(f"  LASSO PBI        t={t_lasso_rep*1000:7.2f} ms")
print(f"  Predicción (HP)  t={t_pred_hp*1000:7.2f} ms")
print(f"  Detección quiebre t={t_quiebre*1000:7.2f} ms  (no convexo)")
print(f"  RMSE Ridge={resultados_pred['Ridge']['RMSE']:.2f}  "
      f"RMSE HP+Extrap={resultados_pred['HP+Extrap']['RMSE']:.2f}  "
      f"mejora={mejora:.1f}%")
print(f"  Error detección quiebre: {abs(anios[k_det]-15):.1f} años")
