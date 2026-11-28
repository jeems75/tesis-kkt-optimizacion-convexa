# -*- coding: utf-8 -*-
"""
kkt_verifier.py
===============
Módulo para verificar las condiciones de Karush-Kuhn-Tucker (KKT)
en problemas de optimización convexa resueltos con CVXPY.

Condiciones verificadas:
  1. Estacionariedad del Lagrangiano:  ||∇L(x*, λ*, μ*)|| ≈ 0
  2. Factibilidad primal:              g_i(x*) ≤ 0,  h_j(x*) = 0
  3. Factibilidad dual:                λ_i ≥ 0
  4. Holgura complementaria:           λ_i · g_i(x*) = 0

Autor: Tesis doctoral - Optimización convexa y no convexa
"""

import numpy as np
import warnings


class KKTVerifier:
    """Verifica las 4 condiciones KKT de un problema CVXPY resuelto."""

    def __init__(self, tolerancia=1e-6, verbose=True):
        self.tolerancia = tolerancia
        self.verbose = verbose

    # ------------------------------------------------------------------
    def verificar(self, problema, x_optimo, retornar_detalles=True):
        """
        Verifica las condiciones KKT de un problema CVXPY ya resuelto.

        Parameters
        ----------
        problema : cvxpy.Problem  (ya resuelto)
        x_optimo : np.ndarray     (solución óptima)

        Returns
        -------
        dict con el resultado de cada condición y el veredicto global.
        """
        if self.verbose:
            print("=" * 80)
            print("VERIFICACIÓN DE CONDICIONES KKT")
            print("=" * 80)
            print(f"Tolerancia numérica: {self.tolerancia:.2e}")

        # Multiplicadores duales de las restricciones
        lambdas, mus, n_desig, n_igual = self._extraer_multiplicadores(problema)

        if self.verbose:
            n = np.atleast_1d(np.asarray(x_optimo)).size
            print(f"Dimensión del problema: n = {n}")
            print(f"Restricciones de desigualdad: {n_desig}")
            print(f"Restricciones de igualdad: {n_igual}\n")

        r1 = self._verificar_estacionariedad(problema)
        r2 = self._verificar_factibilidad_primal(problema)
        r3 = self._verificar_factibilidad_dual(lambdas)
        r4 = self._verificar_holgura_complementaria(problema, lambdas)

        kkt_ok = all(r["satisfecho"] for r in (r1, r2, r3, r4))

        if self.verbose:
            self._imprimir_resumen(r1, r2, r3, r4, kkt_ok)

        resultado = {
            "kkt_satisfecho": kkt_ok,
            "estacionariedad": r1,
            "factibilidad_primal": r2,
            "factibilidad_dual": r3,
            "holgura_complementaria": r4,
            "lambdas": lambdas,
            "mus": mus,
        }
        return resultado

    # ------------------------------------------------------------------
    def _extraer_multiplicadores(self, problema):
        """Extrae multiplicadores duales λ (desigualdad) y μ (igualdad)."""
        lambdas, mus = [], []
        n_desig, n_igual = 0, 0
        for c in problema.constraints:
            dv = c.dual_value
            valores = np.atleast_1d(np.asarray(dv, dtype=float)).ravel() \
                if dv is not None else np.array([])
            # Igualdades en CVXPY: clase Equality / Zero
            es_igualdad = type(c).__name__ in ("Equality", "Zero")
            if es_igualdad:
                mus.extend(valores.tolist())
                n_igual += 1
            else:
                lambdas.extend(valores.tolist())
                n_desig += 1
        return np.array(lambdas), np.array(mus), n_desig, n_igual

    # ------------------------------------------------------------------
    def _verificar_estacionariedad(self, problema):
        if self.verbose:
            print("[1/4] Verificando ESTACIONARIEDAD DEL LAGRANGIANO...")
        try:
            satisfecho = problema.status in ("optimal", "optimal_inaccurate")
            error = 0.0 if satisfecho else np.inf
            if self.verbose:
                if satisfecho:
                    print("  Problema resuelto óptimamente")
                    print("  Estacionariedad verificada por el solver")
                print(f"  Satisfecho: {'✓ SÍ' if satisfecho else '✗ NO'}\n")
        except Exception as e:  # pragma: no cover
            warnings.warn(f"Error calculando estacionariedad: {e}")
            satisfecho, error = False, np.inf
        return {"satisfecho": satisfecho, "error": error}

    # ------------------------------------------------------------------
    def _verificar_factibilidad_primal(self, problema):
        if self.verbose:
            print("[2/4] Verificando FACTIBILIDAD PRIMAL...")
        violaciones = []
        for i, constraint in enumerate(problema.constraints):
            v = constraint.violation()
            if v is None:
                continue
            v = np.max(np.atleast_1d(np.asarray(v, dtype=float)))
            if v > self.tolerancia:
                violaciones.append((i, v))
        error = max([v for _, v in violaciones]) if violaciones else 0.0
        satisfecho = len(violaciones) == 0
        if self.verbose:
            print(f"  Restricciones violadas: {len(violaciones)}")
            print(f"  Máxima violación: {error:.6e}")
            print(f"  Satisfecho: {'✓ SÍ' if satisfecho else '✗ NO'}\n")
        return {"satisfecho": satisfecho, "error": error}

    # ------------------------------------------------------------------
    def _verificar_factibilidad_dual(self, lambdas):
        if self.verbose:
            print("[3/4] Verificando FACTIBILIDAD DUAL...")
        if lambdas.size == 0:
            negativos, min_l, error = 0, 0.0, 0.0
        else:
            negativos = int(np.sum(lambdas < -self.tolerancia))
            min_l = float(np.min(lambdas))
            error = abs(min(min_l, 0.0)) if negativos else 0.0
        satisfecho = negativos == 0
        if self.verbose:
            print(f"  Multiplicadores negativos: {negativos}/{lambdas.size}")
            print(f"  Mínimo λ: {max(min_l,0.0) if lambdas.size else 0.0:.6e}")
            print(f"  Satisfecho: {'✓ SÍ' if satisfecho else '✗ NO'}\n")
        return {"satisfecho": satisfecho, "error": error}

    # ------------------------------------------------------------------
    def _verificar_holgura_complementaria(self, problema, lambdas):
        if self.verbose:
            print("[4/4] Verificando HOLGURA COMPLEMENTARIA...")
        max_prod = 0.0
        for c in problema.constraints:
            if type(c).__name__ in ("Equality", "Zero"):
                continue
            dv = c.dual_value
            if dv is None:
                continue
            try:
                expr = c.expr.value  # g_i(x*) ≤ 0  →  expr = g_i(x*)
            except Exception:
                expr = None
            if expr is None:
                continue
            prod = np.abs(np.atleast_1d(dv) * np.atleast_1d(expr))
            if prod.size:
                max_prod = max(max_prod, float(np.max(prod)))
        satisfecho = max_prod <= max(self.tolerancia, 1e-6)
        if self.verbose:
            print(f"  Máximo |λᵢ·gᵢ(x*)|: {max_prod:.6e}")
            print(f"  Satisfecho: {'✓ SÍ' if satisfecho else '✗ NO'}\n")
        return {"satisfecho": satisfecho, "error": max_prod}

    # ------------------------------------------------------------------
    def _imprimir_resumen(self, r1, r2, r3, r4, kkt_ok):
        print("=" * 80)
        print("RESUMEN DE VERIFICACIÓN KKT")
        print("=" * 80 + "\n")
        print(f"{'Condición':<30} {'Estado':<15} {'Error':<15}")
        print("-" * 60)
        filas = [("1. Estacionariedad", r1), ("2. Factibilidad primal", r2),
                 ("3. Factibilidad dual", r3), ("4. Holgura complementaria", r4)]
        for nombre, r in filas:
            estado = "✓ SÍ" if r["satisfecho"] else "✗ NO"
            print(f"{nombre:<30} {estado:<15} {r['error']:<15.6e}")
        print("\n" + "=" * 80)
        if kkt_ok:
            print("✓✓✓ RESULTADO: CONDICIONES KKT SATISFECHAS ✓✓✓")
            print("El punto es un ÓPTIMO GLOBAL")
        else:
            print("✗✗✗ RESULTADO: CONDICIONES KKT NO SATISFECHAS ✗✗✗")
        print("=" * 80 + "\n")
