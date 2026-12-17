# ============================================================
# Índice compuesto (IEH) y medidas de pobreza / privación educativa
# ============================================================
"""
* IEH_w = w * IEA + (1 - w) * ITE; si el hogar no tiene chicos, IEH = IEA.
* PRIV_ADULTA: ningún adulto (25+) completó la secundaria (variante: primaria).
* PRIV_INFANTIL: al menos un chico de 6-17 no asiste o tiene rezago >= 2 años.
* PE_NUEVA = PRIV_ADULTA o PRIV_INFANTIL (unión, principal);
  PE_NUEVA_INTER = PRIV_ADULTA y PRIV_INFANTIL (intersección, robustez).
* Pobreza educativa por umbral continuo sobre IEA: absoluto (IEA < 1, principal:
  al menos un adulto sin secundaria completa) y mediana ponderada (comparación con la
  versión anterior). Variante literal PE_ANIOS_PROM: años promedio de los adultos < 12.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .config import Parametros
from .ponderados import cuantil_pond


def _peso_label(w: float) -> str:
    return f"IEH_W{int(round(w * 100)):03d}"


def indice_compuesto(base: pd.DataFrame, p: Parametros = config.PARAMETROS,
                     col_iea: str = "IEA", col_ite: str = "ITE") -> pd.DataFrame:
    sin_ninos = base["N_NINOS"].fillna(0) == 0
    for w in p.pesos_ieh:
        comp = w * base[col_iea] + (1 - w) * base[col_ite]
        base[_peso_label(w)] = np.where(sin_ninos, base[col_iea], comp)
    return base


def pobreza_educativa(base: pd.DataFrame, p: Parametros = config.PARAMETROS,
                      col_iea: str = "IEA", mascara_muestra: pd.Series | None = None) -> dict:
    """
    Agrega a `base` las medidas binarias de privación y pobreza educativa.
    La mediana se calcula ponderada (PONDERA) sobre la muestra analítica.
    Devuelve los umbrales usados.
    """
    m = mascara_muestra if mascara_muestra is not None else base[col_iea].notna()
    mediana = float(cuantil_pond(base.loc[m, col_iea], base.loc[m, "PONDERA"], 0.5))
    tiene_ninos = base["N_NINOS"].fillna(0) > 0
    pa = base["PRIV_ADULTA"]
    pi = base["PRIV_INFANTIL"].where(tiene_ninos, 0.0)
    # NaN si falta el componente que corresponde
    base["PE_NUEVA"] = np.where(pa.isna() | pi.isna(), np.nan, np.maximum(pa, pi))
    base["PE_NUEVA_INTER"] = np.where(pa.isna() | pi.isna(), np.nan, np.minimum(pa, pi))
    base["PE_NUEVA_PRIM"] = np.where(base["PRIV_ADULTA_PRIM"].isna() | pi.isna(), np.nan,
                                     np.maximum(base["PRIV_ADULTA_PRIM"], pi))
    iea = base[col_iea]
    base["PE_IEA_ABS"] = (iea < p.umbral_absoluto_iea).astype(float).where(iea.notna())
    base["PE_IEA_MEDIANA"] = (iea < mediana).astype(float).where(iea.notna())
    base["PE_IEA"] = base["PE_IEA_ABS"] if p.umbral_principal == "absoluto" else base["PE_IEA_MEDIANA"]
    # Lectura literal de "en promedio los adultos no completaron la secundaria"
    anios = base["ANIOS_AD_MEDIA"]
    base["PE_ANIOS_PROM"] = (anios < p.anios_secundaria).astype(float).where(anios.notna())
    return {"umbral_mediana_iea": mediana, "umbral_absoluto_iea": p.umbral_absoluto_iea}
