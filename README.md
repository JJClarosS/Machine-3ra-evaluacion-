# Árboles frente a deep learning en datos tabulares

Proyecto del curso **SIS-351 Machine Learning** (Grupo 2: *ML frente a Deep Learning tabular*), desarrollado con la metodología **CRISP-DM**.

**Integrantes:** Juan José Claros Suntura, Brayan Joel Apaza Candia, Alan Ariel Maldonado Carvajal
**Docente:** Ing. Ovidio Roger Paton Gutierrez

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TU_USUARIO/TU_REPOSITORIO/blob/main/ML_vs_DL_tabular_CRISP-DM.ipynb)

## Descripción

Los modelos de árboles (Random Forest, gradient boosting) siguen siendo muy usados en datos tabulares, aunque el *deep learning* domina en imágenes y texto. Este proyecto se basa en el paper de Grinsztajn, Oyallon y Varoquaux (2022), *Why do tree-based models still outperform deep learning on typical tabular data?* (NeurIPS 2022, arXiv:2207.08815), y lo contrasta con una práctica propia: predecir el valor mediano de vivienda en California.

Pregunta guía: **¿por qué mayor complejidad no garantiza mayor rendimiento?**

## Datos

- **California Housing** (Pace y Barry, 1997), disponible en scikit-learn (`fetch_california_housing`).
- 20,640 bloques censales, 8 variables numéricas y el objetivo `MedHouseVal` (valor mediano, en cientos de miles de US$). Sin valores faltantes; el objetivo está truncado en 5.0.
- Fuente original: StatLib, http://lib.stat.cmu.edu/datasets/houses.zip. Documentación: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html
- Si la descarga de scikit-learn falla, el notebook usa una copia equivalente del dataset (CSV de Géron: https://github.com/ageron/handson-ml2/tree/master/datasets/housing). Las salidas guardadas en este notebook se generaron con esa copia; al ejecutarlo con la descarga oficial los valores pueden diferir en el tercer decimal.

## Qué se hizo

| Fase CRISP-DM | Contenido |
| --- | --- |
| 1. Negocio | Escenario, criterios de éxito (MAE ≤ 0.40, R² ≥ 0.75, ≤ 60 s), riesgos, hipótesis |
| 2. Datos | Estadísticas, histogramas, correlaciones, mapa de precios |
| 3. Preparación | Una sola partición 80/20; escalado dentro del pipeline |
| 4. Modelado | Ridge, Random Forest, HistGradientBoosting y MLP pequeño |
| 5. Evaluación | MAE, RMSE, R², real vs. predicho, residuos, error por rango, importancia por permutación, robustez a semillas y al escalado |
| 6. Despliegue | Guardado con `joblib`, recarga verificada y plan de monitoreo |

## Resultados (conjunto de prueba, semilla 42)

| Modelo | MAE | RMSE | R² |
| --- | --- | --- | --- |
| HistGradientBoosting | 0.312 | 0.466 | 0.834 |
| Random Forest | 0.328 | 0.506 | 0.805 |
| MLP | 0.355 | 0.527 | 0.788 |
| Ridge | 0.535 | 0.748 | 0.574 |

Los árboles superaron al MLP, en línea con el paper. El MLP además necesita escalado y es más sensible a la semilla. Alcance: un solo dataset, una partición y sin búsqueda de hiperparámetros, por lo que no se afirma que los árboles sean mejores en todos los casos.

## Estructura

```
ML_vs_DL_tabular_CRISP-DM.ipynb   # notebook explicado celda por celda
requirements.txt                  # dependencias
figuras/                          # gráficas generadas (fig01 a fig11)
resultados/                       # tablas en CSV
modelos/                          # mejor_modelo.joblib
```

## Dependencias

Python 3.10 o superior y las librerías de `requirements.txt` (`numpy`, `pandas`, `matplotlib`, `scikit-learn`, `joblib`, `jupyter`).

```bash
pip install -r requirements.txt
```

## Ejecución

**En Google Colab (recomendado):** abre el notebook con el botón de arriba (después de reemplazar `TU_USUARIO` y `TU_REPOSITORIO` por los de tu GitHub) o sube el `.ipynb` en [colab.research.google.com](https://colab.research.google.com), y usa *Entorno de ejecución → Ejecutar todo*. Colab ya trae todas las dependencias.

**En local:**

```bash
jupyter notebook ML_vs_DL_tabular_CRISP-DM.ipynb
```

Ejecutar las celdas de arriba hacia abajo (*Run All*). Se generan `figuras/`, `resultados/` y `modelos/`. Todo es reproducible con la semilla `SEED = 42`; los tiempos de entrenamiento dependen del computador.

## Referencias

- Grinsztajn, L., Oyallon, E. y Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS 2022. arXiv:2207.08815.
- Chapman, P. et al. (2000). *CRISP-DM 1.0*. SPSS Inc.
- Pace, R. K. y Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters, 33*(3).
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR, 12*.
