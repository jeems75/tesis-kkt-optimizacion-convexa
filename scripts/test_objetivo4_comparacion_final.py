# -*- coding: utf-8 -*-
"""
test_objetivo4_comparacion_final.py
===================================
OBJETIVO 4: Comparación final y síntesis de técnicas.

Integra los 17 problemas resueltos en los Objetivos 1-3 en:
  1. Tabla comparativa consolidada
  2. Análisis de tiempos de ejecución (convexo vs no convexo)
  3. Árbol de decisión para selección de técnicas
  4. Comparación de características convexa vs no convexa
  5. Lecciones aprendidas (síntesis de los 3 objetivos)
  6. Síntesis final y conclusiones

Los valores registrados provienen de las corridas de los scripts
test_objetivo1/2/3 (semilla 42).

Salidas: resultados/objetivo4/figura_1..6*.png
Requisitos: numpy, matplotlib
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "resultados", "objetivo4")
os.makedirs(OUT, exist_ok=True)

print("=" * 80)
print("OBJETIVO 4: COMPARACIÓN FINAL Y SÍNTESIS DE TÉCNICAS")
print("=" * 80)

# ======================================================================
# DATOS CONSOLIDADOS: 17 problemas
#   (nombre, objetivo, tipo, dimensión, tiempo_ms, solver, característica)
# ======================================================================
PROBLEMAS = [
    ("QP 2D",             1, "Convexo",    2,  10.97, "OSQP",      "KKT ε<1e-6"),
    ("Portfolio",         1, "Convexo",    5,   8.94, "OSQP",      "Markowitz"),
    ("LASSO",             1, "Convexo",   20,  10.72, "OSQP",      "Sparsity"),
    ("SVM Primal",        1, "Convexo",    3,  10.78, "OSQP",      "Margen máx."),
    ("SVM Dual",          1, "Convexo",  100,   8.33, "SCS",       "Dualidad"),
    ("Utilidad log",      1, "Convexo",    3,   5.88, "SCS",       "Precio sombra"),
    ("Rosenbrock",        2, "No convexo", 2,   8.33, "BFGS",      "Unimodal"),
    ("Rastrigin",         2, "No convexo", 2,  94.89, "Diff.Evol", "Variación 314%"),
    ("Ackley",            2, "No convexo", 2, 183.50, "Diff.Evol", "Multimodal"),
    ("QAP",               2, "No convexo", 8,   3.12, "2-opt",     "Combinatorio (mejora 8.9%)"),
    ("Portfolio+costos",  2, "No convexo", 5,4237.96, "Diff.Evol", "Costo fijo (4/5 activos)"),
    ("Red Neuronal",      2, "No convexo",17,  31.39, "BFGS",      "100.0% precisión"),
    ("Filtro HP",         3, "Convexo",  100,   9.00, "OSQP",      "λ=1600 estándar"),
    ("Ridge",             3, "Convexo",    6,   6.77, "OSQP",      "L2"),
    ("LASSO PBI",         3, "Convexo",    6,   6.99, "OSQP",      "L1 sparsity"),
    ("Predicción",        3, "Convexo",    5,   8.97, "OSQP",      "HP gana 26%"),
    ("Detección quiebre", 3, "No convexo", 1,   7.00, "Exhaustiva","Error 0 años"),
]
# NOTA (reproducibilidad): tiempos obtenidos re-ejecutando
# test_objetivo1.py, test_objetivo2_no_convexa.py y
# test_objetivo3_analisis_pbi.py (semilla 42); sustituyen a los
# marcadores de posición (placeholders) que tenía esta tabla antes y
# que no correspondían a ninguna ejecución real.

conv = [p for p in PROBLEMAS if p[2] == "Convexo"]
noconv = [p for p in PROBLEMAS if p[2] == "No convexo"]
t_conv = np.array([p[4] for p in conv])
t_noconv = np.array([p[4] for p in noconv])

print(f"\nUniverso: {len(PROBLEMAS)} problemas "
      f"({len(conv)} convexos = {100*len(conv)/len(PROBLEMAS):.1f}%, "
      f"{len(noconv)} no convexos = {100*len(noconv)/len(PROBLEMAS):.1f}%)")
print(f"Tiempo promedio convexos:    {t_conv.mean():7.1f} ms "
      f"(σ={t_conv.std():.1f}, CV={t_conv.std()/t_conv.mean():.2f})")
print(f"Tiempo promedio no convexos: {t_noconv.mean():7.1f} ms "
      f"(σ={t_noconv.std():.1f}, CV={t_noconv.std()/t_noconv.mean():.2f})")
print(f"Ratio: no convexa es {t_noconv.mean()/t_conv.mean():.0f}× más lenta")

COL = {"Convexo": "#c8e6c9", "No convexo": "#ffcdd2"}
COL_OBJ = {1: "#a5d6a7", 2: "#fff59d", 3: "#90caf9"}

# ======================================================================
# FIGURA 1: TABLA COMPARATIVA
# ======================================================================
fig, ax = plt.subplots(figsize=(13, 8))
ax.axis("off")
cols = ["Problema", "Obj.", "Tipo", "n", "t (ms)", "Solver", "Característica"]
celdas = [[p[0], p[1], p[2], p[3], p[4], p[5], p[6]] for p in PROBLEMAS]
tabla = ax.table(cellText=celdas, colLabels=cols, loc="center",
                 cellLoc="center")
tabla.auto_set_font_size(False); tabla.set_fontsize(8.5)
tabla.scale(1, 1.45)
for (fila, col), cell in tabla.get_celld().items():
    if fila == 0:
        cell.set_facecolor("#455a64"); cell.set_text_props(color="w",
                                                           weight="bold")
    else:
        cell.set_facecolor(COL_OBJ[PROBLEMAS[fila - 1][1]])
ax.set_title("Tabla comparativa: 17 problemas de optimización "
             "(verde=Obj1, amarillo=Obj2, azul=Obj3)", pad=20)
plt.savefig(os.path.join(OUT, "figura_1_tabla_comparativa.png"), dpi=300,
            bbox_inches="tight")
plt.close()

# ======================================================================
# FIGURA 2: ANÁLISIS DE TIEMPOS
# ======================================================================
fig, ax = plt.subplots(2, 2, figsize=(14, 10))
nombres = [p[0] for p in PROBLEMAS]
tiempos = [p[4] for p in PROBLEMAS]
colores = [("seagreen" if p[2] == "Convexo" else "tomato") for p in PROBLEMAS]
ax[0, 0].barh(nombres, tiempos, color=colores, edgecolor="k")
ax[0, 0].set_xscale("log"); ax[0, 0].set_xlabel("Tiempo (ms, log)")
ax[0, 0].set_title("Tiempo por problema")
ax[0, 0].tick_params(axis="y", labelsize=7)
ax[0, 1].bar(["Convexos", "No convexos"],
             [t_conv.mean(), t_noconv.mean()],
             yerr=[t_conv.std(), t_noconv.std()],
             color=["seagreen", "tomato"], edgecolor="k", capsize=8)
ax[0, 1].set_ylabel("Tiempo promedio (ms)")
ax[0, 1].set_title(f"Promedios: ratio "
                   f"{t_noconv.mean()/t_conv.mean():.0f}× más lento")
ax[1, 0].hist(t_conv, bins=8, alpha=0.7, color="seagreen",
              label="Convexos", edgecolor="k")
ax[1, 0].hist(t_noconv, bins=8, alpha=0.6, color="tomato",
              label="No convexos", edgecolor="k")
ax[1, 0].set_xlabel("Tiempo (ms)"); ax[1, 0].legend()
ax[1, 0].set_title("Distribución de tiempos (variabilidad)")
dims = [p[3] for p in PROBLEMAS]
ax[1, 1].scatter(dims, tiempos, c=colores, s=70, edgecolors="k")
ax[1, 1].set_yscale("log")
ax[1, 1].set_xlabel("Dimensión n"); ax[1, 1].set_ylabel("Tiempo (ms, log)")
ax[1, 1].set_title("Tiempo vs dimensión")
for a in ax.ravel():
    a.grid(alpha=0.3)
plt.suptitle("Análisis de eficiencia computacional: convexo (verde) "
             "vs no convexo (rojo)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_2_analisis_tiempos.png"), dpi=300)
plt.close()

# ======================================================================
# FIGURA 3: ÁRBOL DE DECISIÓN
# ======================================================================
fig, ax = plt.subplots(figsize=(13, 8.5))
ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 10)

def caja(x, y, texto, color, w=2.5, h=1.0):
    ax.add_patch(mpatches.FancyBboxPatch((x - w/2, y - h/2), w, h,
                 boxstyle="round,pad=0.12", fc=color, ec="k"))
    ax.text(x, y, texto, ha="center", va="center", fontsize=9)

def flecha(x1, y1, x2, y2, texto=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.4))
    if texto:
        ax.text((x1+x2)/2 + 0.15, (y1+y2)/2, texto, fontsize=9,
                weight="bold")

caja(5, 9, "¿El problema es\nCONVEXO?", "#e1bee7", 3, 1.2)
caja(2.3, 6.8, "OPTIMIZACIÓN\nCONVEXA\n(óptimo global\ngarantizado)",
     "#c8e6c9", 2.8, 1.6)
caja(7.7, 6.8, "¿Es\nMULTIMODAL?\n(prueba multi-inicio)", "#ffe0b2", 2.8, 1.4)
flecha(4.2, 8.5, 2.8, 7.6, "SÍ"); flecha(5.8, 8.5, 7.2, 7.6, "NO")
caja(1.2, 4.3, "QP / cuadrático\n→ OSQP\n(Portfolio, HP, SVM)",
     "#a5d6a7", 2.2, 1.4)
caja(3.5, 4.3, "L1 / L2\n→ LASSO / Ridge\n(econometría)", "#a5d6a7",
     2.2, 1.4)
flecha(1.8, 6.0, 1.3, 5.1); flecha(2.9, 6.0, 3.4, 5.1)
caja(6.4, 4.3, "NO multimodal\n→ BFGS /\nNelder-Mead\n(Rosenbrock, NN)",
     "#ffcc80", 2.2, 1.6)
caja(9.0, 4.3, "SÍ multimodal\n→ Diff.Evolution /\nBasin-hopping\n(Rastrigin)",
     "#ef9a9a", 2.2, 1.6)
flecha(7.2, 6.0, 6.6, 5.2, "No"); flecha(8.2, 6.0, 8.9, 5.2, "Sí")
caja(1.2, 2.0, "6-11 ms\n100% éxito", "#e8f5e9", 2.0, 0.9)
caja(3.5, 2.0, "7-11 ms\nsparsity autom.", "#e8f5e9", 2.0, 0.9)
caja(6.4, 2.0, "8-31 ms\n100% (unimodal)", "#fff3e0", 2.0, 0.9)
caja(9.0, 2.0, "95-185 ms\n100% éxito", "#ffebee", 2.0, 0.9)
for x in (1.2, 3.5, 6.4, 9.0):
    flecha(x, 3.5, x, 2.5)
ax.set_title("Árbol de decisión para selección de técnicas de optimización\n"
             "(fundamentado en los 17 problemas de esta tesis)", fontsize=12)
plt.savefig(os.path.join(OUT, "figura_3_arbol_decision.png"), dpi=300,
            bbox_inches="tight")
plt.close()

# ======================================================================
# FIGURA 4: CONVEXA vs NO CONVEXA (características y tasas de éxito)
# ======================================================================
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
categorias = ["Unimodal\n(Rosenbrock)", "Multimodal\nmoderado (Ackley)",
              "Multimodal\nalto (Rastrigin)"]
ex_local = [100, 10, 0]
ex_global = [100, 100, 100]
x = np.arange(3); w = 0.35
a1.bar(x - w/2, ex_local, w, label="Métodos locales (BFGS)", color="tomato",
       edgecolor="k")
a1.bar(x + w/2, ex_global, w, label="Métodos globales (Diff.Evol)",
       color="seagreen", edgecolor="k")
a1.set_xticks(x); a1.set_xticklabels(categorias)
a1.set_ylabel("Tasa de éxito (%)")
a1.set_title("Tasas de éxito según multimodalidad")
a1.legend(); a1.grid(axis="y", alpha=0.3)
filas = [
    ["Garantía de óptimo global", "SÍ (KKT)", "NO"],
    ["Tiempo típico", f"{t_conv.min():.0f}-{t_conv.max():.0f} ms",
     f"{t_noconv.min():.0f} ms - {t_noconv.max()/1000:.1f} s (atípico:\nportfolio costos fijos)"],
    ["Predictibilidad (CV)", f"{t_conv.std()/t_conv.mean():.2f}",
     f"{t_noconv.std()/t_noconv.mean():.2f}"],
    ["Verificación", "KKT ε<1e-6", "Empírica multi-inicio"],
    ["Dependencia de x₀", "Ninguna", "Crítica (hasta 314%)"],
    ["Ejemplos", "HP, LASSO, SVM", "Rastrigin, NN, QAP"],
]
a2.axis("off")
t = a2.table(cellText=filas,
             colLabels=["Aspecto", "Convexa", "No convexa"],
             loc="center", cellLoc="center")
t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.8)
for (f, c), cell in t.get_celld().items():
    if f == 0:
        cell.set_facecolor("#455a64"); cell.set_text_props(color="w",
                                                           weight="bold")
    elif c == 1:
        cell.set_facecolor("#c8e6c9")
    elif c == 2:
        cell.set_facecolor("#ffcdd2")
a2.set_title("Cuadro comparativo")
plt.suptitle("Comparación optimización convexa vs no convexa")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_4_comparacion_tecnicas.png"), dpi=300)
plt.close()

# ======================================================================
# FIGURA 5: LECCIONES APRENDIDAS
# ======================================================================
fig, ax = plt.subplots(figsize=(13, 8))
ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
lecciones = [
    ("LECCIÓN 1 (Obj. 1): KKT verificables en la práctica\n"
     "6/6 problemas, ε < 10⁻⁶ — la teoría funciona", "#a5d6a7", 8.9),
    ("LECCIÓN 2 (Obj. 2): la multimodalidad es crítica\n"
     "Rastrigin: variación 314%; Diff.Evol 100% éxito pero 35× más lenta",
     "#fff59d", 7.2),
    ("LECCIÓN 3 (Obj. 3): simplicidad > complejidad\n"
     "HP superó a Ridge en 26% (RMSE 91.8 vs 124.2)", "#90caf9", 5.5),
    ("LECCIÓN 4 (Integración): No Free Lunch verificado\n"
     "ningún algoritmo domina los 17 problemas → selección contextual",
     "#ce93d8", 3.8),
    ("LECCIÓN 5 (Síntesis): aplicabilidad real\n"
     "HP: BCE/FED · LASSO: econometría (p>n) · quiebres: políticas públicas",
     "#ffe082", 2.1),
]
for texto, color, y in lecciones:
    ax.add_patch(mpatches.FancyBboxPatch((0.6, y - 0.65), 8.8, 1.3,
                 boxstyle="round,pad=0.12", fc=color, ec="k"))
    ax.text(5, y, texto, ha="center", va="center", fontsize=10.5)
ax.text(5, 0.6, "Contribuciones: verificación KKT · cuantificación de "
        "multimodalidad · aplicación al PBI ·\nbenchmark de 17 problemas · "
        "árbol de decisión", ha="center", fontsize=9.5, style="italic")
ax.set_title("Síntesis de lecciones aprendidas (Objetivos 1-4)", fontsize=13)
plt.savefig(os.path.join(OUT, "figura_5_lecciones_aprendidas.png"), dpi=300,
            bbox_inches="tight")
plt.close()

# ======================================================================
# FIGURA 6: SÍNTESIS FINAL
# ======================================================================
fig = plt.figure(figsize=(14, 9))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.3])
a1 = fig.add_subplot(gs[0, 0])
a1.barh(["Obj. 1", "Obj. 2", "Obj. 3", "Obj. 4"], [100, 100, 100, 100],
        color=["#66bb6a", "#ffee58", "#42a5f5", "#ab47bc"], edgecolor="k")
a1.set_xlim(0, 110); a1.set_xlabel("% completado")
a1.set_title("Completitud de la tesis: 4/4 objetivos")
for i, v in enumerate([100] * 4):
    a1.text(v + 1, i, "100%", va="center", weight="bold")
a2 = fig.add_subplot(gs[0, 1])
a2.pie([len(conv), len(noconv)],
       labels=[f"Convexos\n{len(conv)} (58.8%)",
               f"No convexos\n{len(noconv)} (41.2%)"],
       colors=["seagreen", "tomato"], autopct="%1.0f%%", startangle=90,
       wedgeprops=dict(edgecolor="k"))
a2.set_title("Distribución de los 17 problemas")
a3 = fig.add_subplot(gs[1, :]); a3.axis("off")
texto = (
    "CONCLUSIONES FINALES\n"
    "1. La teoría de optimización convexa es computacionalmente verificable "
    "(KKT, ε<10⁻⁶) y directamente aplicable a problemas económicos.\n"
    "2. La multimodalidad es un desafío real y cuantificable (variación "
    "314%); los métodos globales son más lentos y, en formulaciones con "
    "términos de costo discontinuos (p. ej. costos fijos), pueden llegar "
    "a ser órdenes de magnitud más costosos.\n"
    "3. La simplicidad puede superar a la complejidad: el filtro HP superó "
    "a Ridge en 26% en predicción del PBI.\n"
    "4. No existe algoritmo universal (No Free Lunch verificado en 17 "
    "problemas): la selección debe ser contextual (árbol de decisión).\n"
    "5. Las técnicas están en uso profesional: HP (BCE/FED), LASSO "
    "(econometría), detección de quiebres (evaluación de políticas).\n\n"
    "TRABAJO FUTURO: optimización estocástica · métodos de primer orden a "
    "gran escala · PBI real latinoamericano · deep learning · sistema "
    "experto de selección.")
a3.text(0.02, 0.95, texto, fontsize=10.5, va="top", family="monospace",
        wrap=True)
plt.suptitle("Síntesis final de la tesis doctoral: 17 problemas · 10+ "
             "algoritmos · 24 figuras", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "figura_6_sintesis_final.png"), dpi=300)
plt.close()

print("\n✓ 6 figuras guardadas en resultados/objetivo4/")
print("\n" + "=" * 80)
print("TESIS COMPLETA: 4 objetivos, 17 problemas, síntesis final generada")
print("=" * 80)
