# ============================================================
# Limpieza de las bases EPH (individual y hogar)
# ============================================================
"""
Principios (correcciones respecto de la versión anterior):

* La clave de hogar es CODUSU + NRO_HOGAR (CODUSU identifica la vivienda).
* No se descartan personas por variables que el cálculo no usa
  (antes se filtraba por CH07, CH08, CAT_OCUP, ESTADO = 0, etc.).
* Los ingresos con no respuesta (-9, DECCFR/DECIFR = 12) son faltantes, no cero.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .validacion import Registro

VARS_INDIVIDUAL = [
    "CODUSU", "NRO_HOGAR", "COMPONENTE", "ANO4", "TRIMESTRE", "REGION", "AGLOMERADO",
    "PONDERA", "PONDIH", "CH03", "CH04", "CH06", "CH09", "CH10", "CH12", "CH13", "CH14",
    "CH15", "NIVEL_ED", "ESTADO", "CAT_INAC",
]
VARS_HOGAR = [
    "CODUSU", "NRO_HOGAR", "ANO4", "TRIMESTRE", "REGION", "AGLOMERADO", "MAS_500",
    "PONDERA", "PONDIH", "IX_TOT", "II2", "ITF", "IPCF", "DECCFR", "DECIFR",
    "VII1_1", "VII1_2", "VII2_1", "VII2_2", "VII2_3", "VII2_4",
]


def _numerico(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    return pd.to_numeric(s.astype("string").str.strip().str.replace(",", ".", regex=False),
                         errors="coerce")


def _normalizar_codusu(df: pd.DataFrame) -> pd.DataFrame:
    df["CODUSU"] = df["CODUSU"].astype("string").str.strip()
    return df


def preparar_individual(ind: pd.DataFrame, reg: Registro | None = None) -> pd.DataFrame:
    """Selecciona variables, convierte a numérico y valida la clave persona. No filtra filas."""
    ind = ind.copy()
    ind.columns = [c.upper() for c in ind.columns]
    faltan = [v for v in ["CODUSU", "NRO_HOGAR", "COMPONENTE", "CH06", "CH10", "CH12", "CH13", "CH14"]
              if v not in ind.columns]
    if faltan:
        raise KeyError(f"Faltan variables obligatorias en la base individual: {faltan}")
    for c in VARS_INDIVIDUAL:            # variables opcionales ausentes en bases viejas
        if c not in ind.columns:
            ind[c] = np.nan
    cols = VARS_INDIVIDUAL
    ind = _normalizar_codusu(ind[cols].copy())
    for c in cols:
        if c != "CODUSU":
            ind[c] = _numerico(ind[c])
    if reg is not None:
        reg.afirmar_clave_unica(ind, config.CLAVE_PERSONA, "base individual")
        reg.paso_filtrado("individual cruda", ind[config.CLAVE_HOGAR].drop_duplicates().shape[0],
                          len(ind), "base individual completa (sin filtros de rango)")
    return ind


def preparar_hogar(hog: pd.DataFrame, reg: Registro | None = None) -> pd.DataFrame:
    """Selecciona variables, trata la no respuesta de ingresos y valida la clave hogar."""
    hog = hog.copy()
    hog.columns = [c.upper() for c in hog.columns]
    cols = [c for c in VARS_HOGAR if c in hog.columns]
    hog = _normalizar_codusu(hog[cols].copy())
    for c in cols:
        if c != "CODUSU":
            hog[c] = _numerico(hog[c])

    # --- No respuesta de ingresos: faltante, no cero ---
    hog["NR_INGRESO"] = (
        (hog.get("DECIFR", pd.Series(np.nan, index=hog.index)).isin(
            [config.DECIL_NO_RESPUESTA, config.DECIL_SIN_ENTREVISTA]))
        | (hog.get("DECCFR", pd.Series(np.nan, index=hog.index)).isin(
            [config.DECIL_NO_RESPUESTA, config.DECIL_SIN_ENTREVISTA]))
        | (hog["ITF"] == config.INGRESO_NO_RESPUESTA)
        | (hog["IPCF"] == config.INGRESO_NO_RESPUESTA)
    )
    for c in ["ITF", "IPCF"]:
        hog.loc[hog["NR_INGRESO"] | (hog[c] == config.INGRESO_NO_RESPUESTA), c] = np.nan
    for c in ["DECCFR", "DECIFR"]:
        if c in hog.columns:
            hog.loc[hog[c].isin([config.DECIL_NO_RESPUESTA, config.DECIL_SIN_ENTREVISTA]), c] = np.nan

    if reg is not None:
        reg.afirmar_clave_unica(hog, config.CLAVE_HOGAR, "base hogar")
        n_viv_multi = int((hog.groupby("CODUSU").size() > 1).sum())
        reg.conteo("viviendas_con_mas_de_un_hogar", n_viv_multi,
                   "Viviendas (CODUSU) con más de un hogar (NRO_HOGAR)")
        reg.paso_filtrado("hogar cruda", len(hog), None, "base hogar completa")
        reg.conteo("hogares_no_respuesta_ingresos", int(hog["NR_INGRESO"].sum()),
                   "Hogares con no respuesta de ingresos (DECIFR/DECCFR = 12 o -9): ingreso = NaN")
        if "PONDIH" in hog.columns:
            reg.conteo("hogares_no_respuesta_con_PONDIH_positivo",
                       int((hog["NR_INGRESO"] & (hog["PONDIH"] > 0)).sum()),
                       "  de ellos con PONDIH > 0 (debería ser 0)")
    return hog


def validar_consistencia(ind: pd.DataFrame, hog: pd.DataFrame, reg: Registro):
    """Chequeos cruzados entre las bases (no eliminan casos)."""
    n_por_hogar = ind.groupby(config.CLAVE_HOGAR).size().rename("n_registros")
    cmp = hog.set_index(config.CLAVE_HOGAR)[["IX_TOT"]].join(n_por_hogar, how="outer")
    reg.conteo("hogares_sin_personas", int(cmp["n_registros"].isna().sum()),
               "Hogares de la base hogar sin registros individuales")
    reg.conteo("personas_sin_hogar", int(cmp["IX_TOT"].isna().sum()),
               "Claves de hogar de la base individual ausentes en la base hogar")
    distinto = int((cmp["IX_TOT"] != cmp["n_registros"]).dropna().sum())
    reg.conteo("hogares_IX_TOT_distinto_de_registros", distinto,
               "Hogares con IX_TOT distinto de la cantidad de registros individuales")
    # PONDERA individual = PONDERA del hogar (se usa en la serie histórica)
    pw = ind.groupby(config.CLAVE_HOGAR)["PONDERA"].agg(["min", "max"])
    reg.conteo("hogares_PONDERA_no_constante", int((pw["min"] != pw["max"]).sum()),
               "Hogares con PONDERA distinto entre sus miembros")
    m = hog.set_index(config.CLAVE_HOGAR)["PONDERA"].to_frame("PH").join(pw["min"].rename("PI"), how="inner")
    reg.conteo("hogares_PONDERA_hogar_distinto_individual", int((m["PH"] != m["PI"]).sum()),
               "Hogares con PONDERA de la base hogar distinto del de la base individual")
