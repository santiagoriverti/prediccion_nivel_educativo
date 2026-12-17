# ============================================================
# Agregados v2: focalización por cobertura y calibración (PE_NUEVA)
# ============================================================
"""
Evalúa los clasificadores de PE_NUEVA ya entrenados (no se reentrena nada)
sobre el conjunto de test, pensando en un uso de focalización:

* Cobertura: se ordenan los hogares por puntaje (probabilidad predicha, o
  puntaje de decisión en SVM) y se toma el k % de mayor riesgo. Recall = %
  de los hogares privados cubiertos; precisión = % de privados entre los
  cubiertos; lift = precisión / prevalencia (1 = selección al azar).
  Regla de referencia: focalizar por menor IPCF (puntaje = -IPCF).
  Los empates de puntaje se rompen con una permutación aleatoria fija
  (SEED), para no depender del orden de las filas.
* Umbral de prevalencia: se marcan tantos hogares como privados hay en test
  (k = prevalencia). Por construcción precisión = recall = F1.
* Calibración: curva con bins por cuantiles de la probabilidad predicha;
  pendiente = coeficiente de logit(p) en una regresión logística de y sobre
  logit(p) (1 = calibrado); intercepto = calibración en promedio (logística
  con offset logit(p) y solo constante; 0 = calibrado).

Las coberturas se cuentan en hogares de la muestra de test, sin ponderar
(los modelos se entrenan sin ponderar).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import config

REGLA_IPCF = "IPCF rule (lowest income first)"
MODELOS_CALIBRACION = ["Logit", "Random Forest", "XGBoost"]


# ------------------------------------------------------------
# Orden por riesgo con desempate reproducible
# ------------------------------------------------------------
def _orden(score: np.ndarray, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    desempate = rng.permutation(len(score))
    return np.lexsort((desempate, -np.asarray(score, dtype=float)))


def cobertura(y, score, coberturas=None, seed: int | None = None) -> pd.DataFrame:
    y = np.asarray(y, dtype=int)
    coberturas = coberturas or config.COBERTURAS_FOCALIZACION
    orden = _orden(score, seed)
    acum = np.cumsum(y[orden])
    n, positivos, prev = len(y), y.sum(), y.mean()
    filas = []
    for c in coberturas:
        k = int(round(c * n))
        tp = int(acum[k - 1]) if k > 0 else 0
        prec = tp / k if k else np.nan
        filas.append({"Coverage": c, "Households flagged": k, "Deprived captured": tp,
                      "Recall": tp / positivos, "Precision": prec, "Lift": prec / prev})
    return pd.DataFrame(filas).set_index("Coverage")


def curva_recall(y, score, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Recall acumulado para toda cobertura posible (para la figura)."""
    y = np.asarray(y, dtype=int)
    acum = np.cumsum(y[_orden(score, seed)])
    cob = np.arange(1, len(y) + 1) / len(y)
    return np.r_[0, cob], np.r_[0, acum / y.sum()]


def umbral_prevalencia(y, score, seed: int | None = None) -> dict:
    y = np.asarray(y, dtype=int)
    k = int(round(y.mean() * len(y)))
    orden = _orden(score, seed)
    tp = int(y[orden[:k]].sum())
    prec, rec = tp / k, tp / y.sum()
    return {"Prevalence": y.mean(), "Households flagged": k, "Score threshold": float(np.asarray(score)[orden[k - 1]]),
            "Precision": prec, "Recall": rec, "F1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


# ------------------------------------------------------------
# Calibración
# ------------------------------------------------------------
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def pendiente_intercepto(y, p) -> tuple[float, float]:
    y = np.asarray(y, dtype=int)
    lp = _logit(p)
    pend = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]
    inter = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return float(pend), float(inter)


def curva_calibracion(y, p, n_bins: int | None = None) -> pd.DataFrame:
    n_bins = n_bins or config.N_BINS_CALIBRACION
    d = pd.DataFrame({"y": np.asarray(y, dtype=int), "p": np.asarray(p, dtype=float)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=False) + 1
    t = d.groupby("bin").agg(**{"Mean predicted": ("p", "mean"), "Observed rate": ("y", "mean"),
                                "N": ("y", "size"), "Min predicted": ("p", "min"), "Max predicted": ("p", "max")})
    t.index.name = "Bin (quantiles of predicted probability)"
    return t


# ------------------------------------------------------------
# Todo junto para un resultado de modelos.evaluar
# ------------------------------------------------------------
def evaluar_focalizacion(res: dict, ipcf_test: np.ndarray) -> dict:
    y = res["y_test"]
    puntajes = dict(res["puntajes_test"])
    puntajes[REGLA_IPCF] = -np.asarray(ipcf_test, dtype=float)
    cob = pd.concat({m: cobertura(y, s) for m, s in puntajes.items()}, names=["Model"])
    prev = pd.DataFrame({m: umbral_prevalencia(y, s) for m, s in puntajes.items()}).T
    prev.index.name = "Model"
    prev["Households flagged"] = prev["Households flagged"].astype(int)
    prev.loc[REGLA_IPCF, "Score threshold"] *= -1          # la regla ordena por -IPCF: se informa el IPCF
    prev = prev.rename(columns={"Score threshold": "Threshold (score; IPCF in ARS for the IPCF rule)"})
    curvas = {m: curva_recall(y, s) for m, s in puntajes.items()}
    calib, bins = [], {}
    for m in MODELOS_CALIBRACION:
        if m not in res["puntajes_test"]:
            continue
        p = res["puntajes_test"][m]
        pend, inter = pendiente_intercepto(y, p)
        calib.append({"Model": m, "Calibration slope": pend, "Calibration intercept": inter,
                      "Mean predicted": float(np.mean(p)), "Observed prevalence": float(np.mean(y))})
        bins[m] = curva_calibracion(y, p)
    return {"cobertura": cob, "prevalencia": prev, "curvas": curvas,
            "calibracion": pd.DataFrame(calib).set_index("Model"), "bins": bins}


# ------------------------------------------------------------
# Figuras
# ------------------------------------------------------------
_COLORES = {"Logit": "#4C72B0", "Random Forest": "#55A868", "SVM": "#8172B2", "XGBoost": "#C44E52",
            "KNN": "#937860", REGLA_IPCF: "#000000"}


def fig_focalizacion(salidas: dict):
    """salidas = {'With income': evaluar_focalizacion(...), 'Without income': ...}"""
    fig, axes = plt.subplots(1, len(salidas), figsize=(6.2 * len(salidas), 5.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (titulo, s) in zip(axes, salidas.items()):
        for m, (x, r) in s["curvas"].items():
            regla = m == REGLA_IPCF
            ax.plot(100 * x, 100 * r, color=_COLORES.get(m, "grey"), lw=2 if regla else 1.4,
                    ls="--" if regla else "-", label=m)
        ax.plot([0, 100], [0, 100], color="grey", lw=1, ls=":", label="Random selection")
        for c in config.COBERTURAS_FOCALIZACION:
            ax.axvline(100 * c, color="lightgrey", lw=0.6, zorder=0)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Coverage: households flagged, highest risk first (%)")
        ax.set_title(f"PE (union), {titulo.lower()}")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Recall: deprived households captured (%)")
    axes[-1].legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def fig_calibracion(salidas: dict):
    fig, axes = plt.subplots(1, len(salidas), figsize=(5.6 * len(salidas), 5.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (titulo, s) in zip(axes, salidas.items()):
        ax.plot([0, 1], [0, 1], color="grey", lw=1, ls=":", label="Perfect calibration")
        for m, b in s["bins"].items():
            fila = s["calibracion"].loc[m]
            ax.plot(b["Mean predicted"], b["Observed rate"], marker="o", ms=4, color=_COLORES.get(m, "grey"),
                    label=f"{m} (slope {fila['Calibration slope']:.2f}, intercept {fila['Calibration intercept']:.2f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability (decile bins)")
        ax.set_title(f"PE (union), {titulo.lower()}")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    axes[0].set_ylabel("Observed share deprived")
    fig.tight_layout()
    return fig
