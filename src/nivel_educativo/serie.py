# ============================================================
# Serie 2004-2024 de IEA y NE_legacy (ponderada, clave correcta)
# ============================================================
"""
Reescritura de `scripts/legacy/analisis_NE.ipynb`: usa solo la base
individual (PONDERA del hogar = PONDERA de sus miembros, verificado en
validaciones), la clave CODUSU + NRO_HOGAR y los índices nuevos.
Marca trimestres faltantes y el período con reservas del INDEC.

Fórmulas de variación (explícitas para evitar errores aritméticos):
  variación total en puntos      = X_fin - X_inicio
  variación total en %           = 100 * (X_fin / X_inicio - 1)
  variación anual media en puntos = (X_fin - X_inicio) / (año_fin - año_inicio)
  variación anual media en %     = 100 * ((X_fin / X_inicio) ** (1 / (año_fin - año_inicio)) - 1)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config, construccion, descarga, limpieza
from .ponderados import media_pond

K = config.CLAVE_HOGAR


def _con_reservas(anio, trim):
    return config.RESERVAS_DESDE <= (anio, trim) <= config.RESERVAS_HASTA


def indices_trimestre(anio: int, trim: int) -> dict | None:
    ind = descarga.obtener_base(anio, trim, "individual")
    if ind is None:
        return None
    ind = limpieza.preparar_individual(ind)
    if "ANO4" not in ind.columns:
        ind["ANO4"] = anio
    # Hogar mínimo reconstruido desde la base individual (PONDERA y región del hogar)
    hog = ind.groupby(K, as_index=False).agg(PONDERA=("PONDERA", "first"), REGION=("REGION", "first"),
                                              AGLOMERADO=("AGLOMERADO", "first"), IX_TOT=("COMPONENTE", "size"))
    for c in ["II2", "ITF", "IPCF", "DECCFR", "DECIFR"]:
        hog[c] = float("nan")
    hog["NR_INGRESO"] = False
    base, _, _ = construccion.construir_bases(ind, hog, config.PARAMETROS, reg=None, ya_preparadas=True)
    m = base[base["MUESTRA_PRINCIPAL"] == 1]
    leg = base[base["NE_LEGACY"].notna()]
    return {"year": anio, "quarter": trim, "N households": len(m),
            "IEA": media_pond(m["IEA"], m["PONDERA"]),
            "IEA cohort": media_pond(m["IEA_COH_MEDIA"], m["PONDERA"]),
            "Adult deprivation": media_pond(m["PRIV_ADULTA"], m["PONDERA"]),
            "PE union": media_pond(m["PE_NUEVA"], m["PONDERA"]),
            "NE legacy": media_pond(leg["NE_LEGACY"], leg["PONDERA"]),
            "INDEC caution (2007-2015)": _con_reservas(anio, trim)}


def construir_serie(progreso: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    filas, faltantes = [], []
    a0, a1 = config.SERIE_ANIOS
    for anio in range(a0, a1 + 1):
        for trim in range(1, 5):
            if (anio, trim) in config.TRIMESTRES_FALTANTES_CONOCIDOS:
                faltantes.append((anio, trim))
                continue
            try:
                r = indices_trimestre(anio, trim)
            except Exception as e:                      # base corrupta o con formato distinto
                if progreso:
                    print(f"  {anio}T{trim}: error ({e}); se marca como faltante")
                r = None
            if r is None:
                faltantes.append((anio, trim))
            else:
                filas.append(r)
            if progreso:
                print(f"  {anio}T{trim}: {'ok' if r else 'faltante'}", end=" |" if trim < 4 else "\n")
    q = pd.DataFrame(filas)
    falt = pd.DataFrame(faltantes, columns=["year", "quarter"]).assign(missing=True)
    q = q.merge(falt, on=["year", "quarter"], how="outer").sort_values(["year", "quarter"])
    q["missing"] = q["missing"].fillna(False).astype(bool)
    q["INDEC caution (2007-2015)"] = [_con_reservas(a, t) for a, t in zip(q["year"], q["quarter"])]
    vals = ["IEA", "IEA cohort", "Adult deprivation", "PE union", "NE legacy"]
    anual = q[~q["missing"]].groupby("year")[vals].mean()
    anual["quarters available"] = q[~q["missing"]].groupby("year").size()
    anual["missing quarters"] = q[q["missing"]].groupby("year")["quarter"].apply(
        lambda s: ",".join(f"Q{int(t)}" for t in s)).reindex(anual.index).fillna("")
    anual["INDEC caution"] = [(2007 <= a <= 2015) for a in anual.index]
    return q.set_index(["year", "quarter"]), anual


def variaciones(anual: pd.DataFrame, inicio: int, fin: int) -> pd.DataFrame:
    n = fin - inicio
    filas = []
    for v in ["IEA", "IEA cohort", "Adult deprivation", "PE union", "NE legacy"]:
        x0, x1 = anual.loc[inicio, v], anual.loc[fin, v]
        filas.append({"Index": v, f"{inicio}": x0, f"{fin}": x1,
                      "Total change (points)": x1 - x0,
                      "Total change (%)": 100 * (x1 / x0 - 1),
                      "Mean annual change (points)": (x1 - x0) / n,
                      "Mean annual change (%, compound)": 100 * ((x1 / x0) ** (1 / n) - 1)})
    return pd.DataFrame(filas).set_index("Index")


def fig_serie(anual: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for v, est in [("IEA", "-o"), ("NE legacy", "-s"), ("IEA cohort", "--^")]:
        ax.plot(anual.index, anual[v], est, ms=4, label=v)
    ax.axvspan(2007, 2015, color="grey", alpha=0.15, label="INDEC: use with caution (2007-2015)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Weighted mean (annual average of quarters)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig
