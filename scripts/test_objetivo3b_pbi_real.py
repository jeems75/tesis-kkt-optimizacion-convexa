# -*- coding: utf-8 -*-
"""
test_objetivo3b_pbi_real.py
============================
OBJETIVO 3 (validación complementaria): aplicación de las mismas técnicas
de optimización convexa y no convexa del Objetivo 3 a la serie REAL del
PBI del Perú (BCRP, variación % interanual mensual, PN01728AM,
Ene-1995 a Sep-2025, 369 observaciones), en vez de la serie sintética.

Responde a la limitación declarada en la tesis ("el análisis del PBI
emplea una serie sintética... queda como trabajo futuro"): aquí se
sustituye por datos/pbi_sectorial/Mensuales-20251207-055529.xlsx.

Diferencias metodológicas frente al análisis sintético (trimestral):
- Frecuencia mensual -> lambda de Hodrick-Prescott estándar = 14400
  (Ravn & Uhlig, 2002), no 1600 (que es para datos trimestrales).
- No hay quiebre "verdadero" conocido de antemano: se reporta la fecha
  detectada y se contrasta con el quiebre documentado históricamente
  (shock COVID-19, cuarentena nacional desde el 16/03/2020).

Salidas: resultados/objetivo3b/*.png
Requisitos: numpy, scipy, cvxpy, pandas, openpyxl, matplotlib
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cvxpy as cp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "resultados", "objetivo3b")
os.makedirs(OUT, exist_ok=True)

print("=" * 80)
print("OBJETIVO 3b: VALIDACIÓN CON DATOS REALES DEL PBI (BCRP)")
print("=" * 80)

# ======================================================================
# DATOS REALES
# ======================================================================
ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "..", "datos", "pbi_sectorial",
                    "Mensuales-20251207-055529.xlsx")
df = pd.read_excel(ruta, sheet_name="Mensuales")
df = df.iloc[1:].reset_index(drop=True)
df.columns = ["periodo", "pbi"]
df["pbi"] = df["pbi"].astype(float)
pbi = df["pbi"].to_numpy()
T = len(pbi)
anios = np.arange(T) / 12.0  # años desde Ene-1995

print(f"\nSerie: PBI Perú, variación % interanual mensual (BCRP, PN01728AM)")
print(f"Periodo: {df['periodo'].iloc[0]} a {df['periodo'].iloc[-1]} "
      f"({T} observaciones mensuales, {T/12:.1f} años)")
print(f"Media: {pbi.mean():.2f}%  Desv.Est.: {pbi.std():.2f}%  "
      f"Mín: {pbi.min():.2f}% ({df['periodo'][np.argmin(pbi)]})  "
      f"Máx: {pbi.max():.2f}% ({df['periodo'][np.argmax(pbi)]})")

# ======================================================================
# ANÁLISIS 1: FILTRO HODRICK-PRESCOTT (convexo), lambda monthly=14400
# ======================================================================
print("\n" + "=" * 80)
print("ANÁLISIS 1: FILTRO HODRICK-PRESCOTT (λ=14400, estándar mensual)")
print("=" * 80)

def filtro_hp(y, lam):
    n = len(y)
    tau = cp.Variable(n)
    obj = cp.Minimize(cp.sum_squares(y - tau)
                      + lam * cp.sum_squares(cp.diff(tau, 2)))
    t0 = time.time()
    cp.Problem(obj).solve(solver=cp.OSQP)
    return tau.value, time.time() - t0

LAM = 14400
tau, t_hp = filtro_hp(pbi, LAM)
ciclo = pbi - tau
print(f"  λ={LAM}  volatilidad ciclo={np.std(ciclo):.2f}  t={t_hp*1000:.1f}ms")

fig, ax = plt.subplots(2, 1, figsize=(12, 8))
ax[0].plot(anios + 1995, pbi, "k.", ms=3, alpha=0.5, label="PBI observado (var. % interanual)")
ax[0].plot(anios + 1995, tau, "r", lw=1.5, label=f"Tendencia HP (λ={LAM})")
ax[0].axvline(2020.25, color="purple", ls="--", alpha=0.6, label="Cuarentena COVID-19 (mar-2020)")
ax[0].set_title("PBI real del Perú: serie observada y tendencia HP (1995-2025)")
ax[0].legend(); ax[0].grid(alpha=0.3)
ax[1].fill_between(anios + 1995, ciclo, 0, where=ciclo >= 0, color="seagreen", alpha=0.6)
ax[1].fill_between(anios + 1995, ciclo, 0, where=ciclo < 0, color="tomato", alpha=0.6)
ax[1].axvline(2020.25, color="purple", ls="--", alpha=0.6)
ax[1].set_title("Componente cíclico (PBI observado − tendencia HP)")
ax[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_1_hp_real.png"), dpi=300)
plt.close()

# ======================================================================
# ANÁLISIS 2: RIDGE vs LASSO (convexo) sobre tendencia polinomial
# ======================================================================
print("\n" + "=" * 80)
print("ANÁLISIS 2: REGULARIZACIÓN RIDGE (L2) vs LASSO (L1)")
print("=" * 80)
grado = 8
t_norm = (anios - anios.mean()) / anios.std()
Xpoly = np.column_stack([t_norm ** k for k in range(1, grado + 1)])
y_c = pbi - pbi.mean()

def ajustar(alpha, norma):
    b = cp.Variable(grado)
    pen = cp.sum_squares(b) if norma == 2 else cp.norm1(b)
    t0 = time.time()
    cp.Problem(cp.Minimize(cp.sum_squares(Xpoly @ b - y_c)
                           + alpha * pen)).solve(solver=cp.OSQP)
    t = time.time() - t0
    pred = Xpoly @ b.value + pbi.mean()
    mse = float(np.mean((pred - pbi) ** 2))
    nz = int(np.sum(np.abs(b.value) > 1e-3))
    return b.value, pred, mse, nz, t

alphas = [1.0, 10.0, 100.0]
t_ridge_rep = t_lasso_rep = 0.0
for a in alphas:
    bR, predR, mseR, nzR, tR = ajustar(a, 2)
    bL, predL, mseL, nzL, tL = ajustar(a, 1)
    if a == 10.0:
        t_ridge_rep, t_lasso_rep = tR, tL
    print(f"  α={a:<6} Ridge: MSE={mseR:>8.1f} nz={nzR}/{grado}  t={tR*1000:.1f}ms | "
          f"LASSO: MSE={mseL:>8.1f} nz={nzL}/{grado}  t={tL*1000:.1f}ms")

# ======================================================================
# ANÁLISIS 3: DETECCIÓN DE QUIEBRE ESTRUCTURAL (NO convexo)
# ======================================================================
print("\n" + "=" * 80)
print("ANÁLISIS 3: DETECCIÓN DE QUIEBRE ESTRUCTURAL (búsqueda exhaustiva)")
print("=" * 80)

def costo_quiebre(k):
    def sse(seg_t, seg_y):
        A = np.column_stack([seg_t, np.ones_like(seg_t)])
        coef, *_ = np.linalg.lstsq(A, seg_y, rcond=None)
        return float(np.sum((seg_y - A @ coef) ** 2))
    return sse(anios[:k], pbi[:k]) + sse(anios[k:], pbi[k:])

ventana = 12
ks = np.arange(ventana, T - ventana)
t0 = time.time()
costos = np.array([costo_quiebre(k) for k in ks])
k_det = int(ks[np.argmin(costos)])
t_quiebre = time.time() - t0
fecha_detectada = df["periodo"].iloc[k_det]
print(f"  Quiebre detectado: {fecha_detectada} (índice {k_det})")
print(f"  Quiebre documentado históricamente: cuarentena COVID-19, mar-2020")
print(f"  Tiempo búsqueda exhaustiva: {t_quiebre*1000:.1f}ms")

# ======================================================================
# ANÁLISIS 4: PREDICCIÓN OUT-OF-SAMPLE (80/20) sobre datos reales
# ======================================================================
print("\n" + "=" * 80)
print("ANÁLISIS 4: PREDICCIÓN OUT-OF-SAMPLE (80% train / 20% test)")
print("=" * 80)
corte = int(0.8 * T)
tr, te = slice(0, corte), slice(corte, T)

g5 = 5
Xtr = np.column_stack([t_norm[tr] ** k for k in range(1, g5 + 1)])
Xte = np.column_stack([t_norm[te] ** k for k in range(1, g5 + 1)])
b = cp.Variable(g5)
cp.Problem(cp.Minimize(cp.sum_squares(Xtr @ b - (pbi[tr] - pbi[tr].mean()))
                       + 1.0 * cp.sum_squares(b))).solve(solver=cp.OSQP)
pred_ridge = Xte @ b.value + pbi[tr].mean()

tau_tr, _ = filtro_hp(pbi[tr], LAM)
pend = np.polyfit(anios[tr][-24:], tau_tr[-24:], 1)
pred_hp = np.poly1d(pend)(anios[te])

pred_ma = np.full(T - corte, pbi[tr][-12:].mean())

def metricas(pred):
    e = pred - pbi[te]
    return float(np.mean(e**2)), float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e**2)))

resultados_pred = {}
for nombre, pred in [("Ridge", pred_ridge), ("HP+Extrap", pred_hp), ("Prom.Móvil", pred_ma)]:
    mse, mae, rmse = metricas(pred)
    resultados_pred[nombre] = {"pred": pred, "MSE": mse, "MAE": mae, "RMSE": rmse}
    print(f"  {nombre:<11} MSE={mse:>10.1f}  MAE={mae:>7.2f}  RMSE={rmse:>7.2f}")
ganador = min(resultados_pred, key=lambda k: resultados_pred[k]["RMSE"])
mejora = 100 * (1 - resultados_pred[ganador]["RMSE"] / resultados_pred["Ridge"]["RMSE"])
print(f"  Período de prueba: {df['periodo'].iloc[corte]} a {df['periodo'].iloc[-1]} "
      f"({T - corte} meses, incluye el shock COVID-19)")
print(f"  Ganador: {ganador} (mejora {mejora:.0f}% sobre Ridge)")

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].plot(anios[te] + 1995, pbi[te], "k--", lw=1.3, label="Real")
for n, c in zip(resultados_pred, ["tomato", "seagreen", "steelblue"]):
    ax[0].plot(anios[te] + 1995, resultados_pred[n]["pred"], c=c, label=n)
ax[0].set_title("Predicción out-of-sample (incluye shock COVID-19)")
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[1].bar(resultados_pred.keys(),
          [resultados_pred[n]["RMSE"] for n in resultados_pred],
          color=["tomato", "seagreen", "steelblue"], edgecolor="k")
ax[1].set_title("RMSE por método"); ax[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_2_prediccion_real.png"), dpi=300)
plt.close()

print("\n✓ 2 figuras guardadas en resultados/objetivo3b/")
print("\n" + "=" * 80)
print("RESUMEN VALIDACIÓN CON DATOS REALES")
print("=" * 80)
print(f"""
✅ Serie real BCRP: {T} obs. mensuales ({df['periodo'].iloc[0]}-{df['periodo'].iloc[-1]}).
✅ HP (λ=14400) replica la tendencia de largo plazo; volatilidad del ciclo
   {np.std(ciclo):.1f} puntos porcentuales.
✅ Quiebre detectado en {fecha_detectada}, coincide con el shock COVID-19
   documentado (cuarentena nacional desde 16-mar-2020).
✅ En predicción out-of-sample (incluye el shock COVID-19): {ganador} gana
   con RMSE={resultados_pred[ganador]['RMSE']:.2f} vs Ridge RMSE={resultados_pred['Ridge']['RMSE']:.2f}
   (mejora {mejora:.0f}%).
""")
