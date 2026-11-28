# -*- coding: utf-8 -*-
"""
generador_problemas.py
======================
Genera los problemas de prueba convexos del Objetivo 1:
  1. QP 2D visualizable
  2. Portfolio Optimization (Markowitz, 5 activos)
  3. LASSO Regression (n=100, p=20)
  4. SVM Primal (n=100, p=2)
  5. Maximización de utilidad log (3 bienes)

Todos los problemas se resuelven con CVXPY y devuelven
(problema, x_optimo, info) para su verificación KKT.
"""

import numpy as np
import cvxpy as cp

SEED = 42


class GeneradorProblemas:
    """Genera y resuelve los problemas convexos de la tesis."""

    def __init__(self, seed=SEED):
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    def generar_qp_2d(self):
        """min 0.5*(x1²+x2²) - x1 - 2x2  s.a. x1+x2 ≤ 2, x ≥ 0"""
        print("=" * 80)
        print("PROBLEMA 1: QP 2D - Visualizable")
        print("=" * 80)
        x = cp.Variable(2)
        objetivo = cp.Minimize(0.5 * cp.sum_squares(x) - x[0] - 2 * x[1])
        restricciones = [x[0] + x[1] <= 2, x[0] >= 0, x[1] >= 0]
        problema = cp.Problem(objetivo, restricciones)
        problema.solve(solver=cp.OSQP)
        x_opt = x.value
        info = {"nombre": "QP 2D", "n": 2, "m": 3, "f_opt": problema.value}
        print(f"  Dimensión: n = 2")
        print(f"  Restricciones: 3 (1 lineal + 2 no-negatividad)")
        print(f"  Solución óptima: x* = [{x_opt[0]:.6f}, {x_opt[1]:.6f}]")
        print(f"  Valor óptimo: f(x*) = {problema.value:.6f}")
        return problema, x_opt, info

    # ------------------------------------------------------------------
    def generar_portfolio(self, n_activos=5, retorno_minimo=0.10):
        """Markowitz: min wᵀΣw  s.a. μᵀw ≥ r_min, 1ᵀw = 1, w ≥ 0"""
        print("=" * 80)
        print(f"PROBLEMA 2: Portfolio Optimization ({n_activos} activos)")
        print("=" * 80)
        mu = self.rng.uniform(0.05, 0.20, n_activos)          # retornos
        A = self.rng.normal(size=(n_activos, n_activos))
        Sigma = A @ A.T / n_activos + 0.01 * np.eye(n_activos)  # PSD

        w = cp.Variable(n_activos)
        objetivo = cp.Minimize(cp.quad_form(w, cp.psd_wrap(Sigma)))
        restricciones = [mu @ w >= retorno_minimo,
                         cp.sum(w) == 1,
                         w >= 0]
        problema = cp.Problem(objetivo, restricciones)
        problema.solve(solver=cp.OSQP)
        w_opt = w.value
        riesgo = float(np.sqrt(max(problema.value, 0.0)))
        info = {"nombre": "Portfolio", "n": n_activos, "m": n_activos + 2,
                "f_opt": problema.value, "mu": mu, "Sigma": Sigma,
                "retorno": float(mu @ w_opt), "riesgo": riesgo}
        print(f"  Activos: n = {n_activos}")
        print(f"  Retorno mínimo: {retorno_minimo*100:.1f}%")
        print(f"  Retorno conseguido: {info['retorno']*100:.2f}%")
        print(f"  Riesgo (volatilidad): {riesgo*100:.2f}%")
        print(f"  Valor óptimo f(x*): {problema.value:.6f}")
        return problema, w_opt, info

    # ------------------------------------------------------------------
    def generar_lasso(self, n=100, p=20, lam=0.1, sparsity=6):
        """min 0.5/n ||Xβ - y||² + λ||β||₁"""
        print("=" * 80)
        print(f"PROBLEMA 3: LASSO Regression (n={n}, p={p})")
        print("=" * 80)
        X = self.rng.normal(size=(n, p))
        beta_true = np.zeros(p)
        idx = self.rng.choice(p, sparsity, replace=False)
        beta_true[idx] = self.rng.uniform(1, 3, sparsity) * \
            self.rng.choice([-1, 1], sparsity)
        y = X @ beta_true + 0.5 * self.rng.normal(size=n)

        beta = cp.Variable(p)
        objetivo = cp.Minimize(0.5 / n * cp.sum_squares(X @ beta - y)
                               + lam * cp.norm1(beta))
        problema = cp.Problem(objetivo)
        problema.solve(solver=cp.OSQP)
        b_opt = beta.value
        seleccionados = int(np.sum(np.abs(b_opt) > 1e-3))
        info = {"nombre": "LASSO", "n": p, "m": 0, "f_opt": problema.value,
                "beta_true": beta_true, "seleccionados": seleccionados,
                "X": X, "y": y, "lam": lam}
        print(f"  Parámetro λ: {lam}")
        print(f"  Features verdaderos no-cero: {sparsity}")
        print(f"  Features seleccionados: {seleccionados}")
        print(f"  Valor óptimo f(x*): {problema.value:.6f}")
        return problema, b_opt, info

    # ------------------------------------------------------------------
    def generar_svm(self, n=100, p=2, C=1.0, separable=True):
        """SVM primal con hinge loss:
           min 0.5||w||² + C·Σ max(0, 1 - yᵢ(wᵀxᵢ + b))"""
        print("=" * 80)
        print(f"PROBLEMA 4: SVM Primal (n={n}, p={p})")
        print("=" * 80)
        X1 = self.rng.normal([2, 2], 0.8, size=(n // 2, p))
        X2 = self.rng.normal([-2, -2], 0.8, size=(n // 2, p))
        X = np.vstack([X1, X2])
        y = np.hstack([np.ones(n // 2), -np.ones(n // 2)])

        w = cp.Variable(p)
        b = cp.Variable()
        xi = cp.Variable(n)  # slack
        objetivo = cp.Minimize(0.5 * cp.sum_squares(w) + C * cp.sum(xi))
        restricciones = [cp.multiply(y, X @ w + b) >= 1 - xi, xi >= 0]
        problema = cp.Problem(objetivo, restricciones)
        problema.solve(solver=cp.OSQP)

        w_opt, b_opt = w.value, float(b.value)
        margenes = y * (X @ w_opt + b_opt)
        sv = int(np.sum(margenes <= 1 + 1e-4))
        info = {"nombre": "SVM", "n": p + 1, "m": 2 * n,
                "f_opt": problema.value, "X": X, "y": y,
                "w": w_opt, "b": b_opt, "support_vectors": sv}
        print(f"  Parámetro C: {C}")
        print(f"  Support vectors: {sv}/{n} ({100*sv/n:.1f}%)")
        print(f"  Valor óptimo f(w*): {problema.value:.6f}")
        sol = np.hstack([w_opt, b_opt])
        return problema, sol, info

    # ------------------------------------------------------------------
    def generar_svm_dual(self, X, y, C=1.0):
        """SVM dual (mismos datos que el primal):
           max Σαᵢ - ½||Σ αᵢyᵢxᵢ||²  s.a. 0 ≤ αᵢ ≤ C, Σ αᵢyᵢ = 0"""
        print("=" * 80)
        print("PROBLEMA 5: SVM Dual (mismos datos del SVM primal)")
        print("=" * 80)
        n = len(y)
        K = y[:, None] * X
        a = cp.Variable(n)
        objetivo = cp.Maximize(cp.sum(a) - 0.5 * cp.sum_squares(K.T @ a))
        restricciones = [a >= 0, a <= C, y @ a == 0]
        problema = cp.Problem(objetivo, restricciones)
        problema.solve(solver=cp.SCS, eps=1e-9)
        a_opt = a.value
        sv = int(np.sum(a_opt > 1e-6))
        w_dual = K.T @ a_opt
        info = {"nombre": "SVM Dual", "n": n, "m": 2 * n + 1,
                "f_opt": problema.value, "w": w_dual, "support_vectors": sv}
        print(f"  Variables duales: n = {n}")
        print(f"  Vectores de soporte (α > 0): {sv}/{n}")
        print(f"  w recuperado del dual: [{w_dual[0]:.4f}, {w_dual[1]:.4f}]")
        print(f"  Valor óptimo dual: {problema.value:.6f}")
        return problema, a_opt, info

    # ------------------------------------------------------------------
    def generar_utilidad(self, n_bienes=3, presupuesto=100.0):
        """Maximización de utilidad log:  max Σ log(xᵢ)  s.a. pᵀx ≤ M"""
        print("=" * 80)
        print("PROBLEMA 6: MAXIMIZACIÓN DE UTILIDAD")
        print("=" * 80)
        precios = np.array([2.0, 3.0, 4.0])[:n_bienes]
        x = cp.Variable(n_bienes)
        objetivo = cp.Maximize(cp.sum(cp.log(x)))
        restricciones = [precios @ x <= presupuesto, x >= 0.01]
        problema = cp.Problem(objetivo, restricciones)
        problema.solve(solver=cp.SCS)   # log → cónico, requiere SCS/ECOS
        x_opt = x.value
        info = {"nombre": "Utilidad", "n": n_bienes, "m": n_bienes + 1,
                "f_opt": problema.value, "precios": precios,
                "presupuesto": presupuesto}
        print(f"  Bienes: n = {n_bienes}")
        print(f"  Presupuesto: ${presupuesto:.2f}")
        for i, (xi, pi) in enumerate(zip(x_opt, precios), 1):
            print(f"    Bien {i}: {xi:.4f} unidades (gasto: ${xi*pi:.2f})")
        print(f"  Gasto total: ${float(precios @ x_opt):.2f}")
        return problema, x_opt, info
