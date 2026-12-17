# ============================================================
# Estadísticos ponderados (factores de expansión de la EPH)
# ============================================================
"""
Funciones propias de media, desvío, cuantiles, asimetría y curtosis
ponderados. Los pesos se tratan como pesos de frecuencia (factores de
expansión): el desvío es el poblacional ponderado,
sqrt(sum w (x - m)^2 / sum w). Los cuantiles usan la inversa de la
función de distribución empírica ponderada (el menor x tal que la
proporción acumulada de pesos alcanza q).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _limpiar(x, w):
    x = np.asarray(pd.to_numeric(pd.Series(x), errors="coerce"), dtype=float)
    w = np.asarray(pd.to_numeric(pd.Series(w), errors="coerce"), dtype=float)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return x[ok], w[ok]


def media_pond(x, w) -> float:
    x, w = _limpiar(x, w)
    return float(np.sum(w * x) / np.sum(w)) if w.sum() > 0 else np.nan


def desvio_pond(x, w) -> float:
    x, w = _limpiar(x, w)
    if w.sum() <= 0:
        return np.nan
    m = np.sum(w * x) / np.sum(w)
    return float(np.sqrt(np.sum(w * (x - m) ** 2) / np.sum(w)))


def cuantil_pond(x, w, q) -> float | np.ndarray:
    x, w = _limpiar(x, w)
    if len(x) == 0:
        return np.nan
    orden = np.argsort(x, kind="mergesort")
    x, w = x[orden], w[orden]
    acum = np.cumsum(w) / w.sum()
    qs = np.atleast_1d(q)
    res = np.array([x[min(np.searchsorted(acum, qq - 1e-12, side="left"), len(x) - 1)] for qq in qs])
    return float(res[0]) if np.isscalar(q) else res


def asimetria_pond(x, w) -> float:
    x, w = _limpiar(x, w)
    m = np.sum(w * x) / np.sum(w)
    s = np.sqrt(np.sum(w * (x - m) ** 2) / np.sum(w))
    return float(np.sum(w * (x - m) ** 3) / np.sum(w) / s**3) if s > 0 else np.nan


def curtosis_pond(x, w) -> float:
    """Exceso de curtosis ponderado (0 = normal)."""
    x, w = _limpiar(x, w)
    m = np.sum(w * x) / np.sum(w)
    s = np.sqrt(np.sum(w * (x - m) ** 2) / np.sum(w))
    return float(np.sum(w * (x - m) ** 4) / np.sum(w) / s**4 - 3) if s > 0 else np.nan


def proporcion_pond(indicador, w) -> float:
    """Proporción ponderada de un indicador 0/1 (ignora NaN)."""
    return media_pond(pd.Series(indicador).astype(float), w)


def resumen_pond(df: pd.DataFrame, variables: list[str], pesos: dict | str) -> pd.DataFrame:
    """
    Tabla resumen ponderada: N, media, desvío, P25, P50, P75, asimetría, curtosis.
    `pesos` es el nombre de la columna de pesos o un dict {variable: columna_de_pesos}.
    """
    filas = []
    for v in variables:
        col_w = pesos[v] if isinstance(pesos, dict) else pesos
        x, w = _limpiar(df[v], df[col_w])
        p25, p50, p75 = cuantil_pond(x, w, [0.25, 0.50, 0.75])
        filas.append({
            "variable": v, "peso": col_w, "N": int(len(x)),
            "media": media_pond(x, w), "desvio": desvio_pond(x, w),
            "P25": p25, "P50": p50, "P75": p75,
            "asimetria": asimetria_pond(x, w), "curtosis_exceso": curtosis_pond(x, w),
        })
    return pd.DataFrame(filas).set_index("variable")


def media_por_grupo(df: pd.DataFrame, valor: str, grupo, peso: str) -> pd.DataFrame:
    """Media ponderada, N y suma de pesos por grupo."""
    def _f(g):
        x, w = _limpiar(g[valor], g[peso])
        return pd.Series({"media": np.sum(w * x) / np.sum(w) if w.sum() > 0 else np.nan,
                          "N": len(x), "peso_total": w.sum()})
    return df.groupby(grupo, observed=True)[[valor, peso]].apply(_f)
