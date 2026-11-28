# Modelo de simulación en un programa convexo bajo las condiciones del teorema de Karush-Kuhn-Tucker

Código fuente, datos y resultados de la tesis de maestría de **James De Bari Sánchez Pérez**
(Maestría en Informática, mención en Matemática y Simulación Computacional,
Escuela de Posgrado, Universidad Nacional del Altiplano, Puno, 2026).

## Estructura

```
scripts/
  kkt_verifier.py                   Verificador de las cuatro condiciones KKT
  generador_problemas.py            Problemas convexos del Objetivo 1 (QP 2D, portafolio, LASSO, SVM primal y dual, utilidad)
  test_objetivo1.py                 Objetivo 1: verificación KKT en programas convexos
  test_objetivo2_no_convexa.py      Objetivo 2: multimodalidad y métodos no convexos
  test_objetivo3_analisis_pbi.py    Objetivo 3: análisis del PBI con serie sintética
  test_objetivo3b_pbi_real.py       Objetivo 3: validación con la serie real del BCRP
  test_objetivo4_comparacion_final.py  Objetivo 4: comparación sistemática y árbol de decisión
datos/
  pbi_sectorial/                    Series descargadas de BCRPData (serie PN01728AM, mensual, 1995-2025)
resultados/
  objetivo1/ ... objetivo4/         Figuras y archivos generados por cada script
```

## Datos

Los datos de los Objetivos 1, 2 y la serie sintética del Objetivo 3 se generan dentro de los
scripts con semilla fija (`seed = 42`). La validación del Objetivo 3 usa la serie PN01728AM
(variación porcentual interanual del PBI) del Banco Central de Reserva del Perú,
descargada de https://estadisticas.bcrp.gob.pe.

## Reproducción

Requisitos: Python 3.14 y las bibliotecas de `requirements.txt`.

```
pip install -r requirements.txt
cd scripts
python test_objetivo1.py
python test_objetivo2_no_convexa.py
python test_objetivo3_analisis_pbi.py
python test_objetivo3b_pbi_real.py
python test_objetivo4_comparacion_final.py
```

Cada script escribe sus figuras en `resultados/objetivoN/`. Los tiempos de cómputo dependen
del equipo; los reportados en la tesis se obtuvieron en un Intel Core i7-8750H con 24 GB de RAM
y Windows 10.

## Licencia

MIT. Ver `LICENSE`.
