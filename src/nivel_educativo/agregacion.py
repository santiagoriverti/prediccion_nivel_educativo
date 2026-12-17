# ============================================================
# Agregación al hogar (clave CODUSU + NRO_HOGAR)
# ============================================================
"""
Agregaciones vectorizadas de los componentes individuales al hogar.
Todas usan la clave compuesta config.CLAVE_HOGAR.

Regla de hogares incompletos (Parametros.excluir_incompletos):
si falta el dato educativo de algún miembro relevante, el agregado del
hogar queda NaN (especificación principal) o se promedia sobre los
miembros válidos (robustez). Siempre se guarda el flag *_INCOMPLETO.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

K = config.CLAVE_HOGAR


def _conteos(per: pd.DataFrame, mask: pd.Series, valor: str, prefijo: str) -> pd.DataFrame:
    sub = per.loc[mask, K + [valor]]
    g = sub.groupby(K)
    out = pd.DataFrame({f"N_{prefijo}": g.size(), f"N_{prefijo}_VALIDOS": g[valor].count()})
    out[f"{prefijo}_INCOMPLETO"] = (out[f"N_{prefijo}_VALIDOS"] < out[f"N_{prefijo}"]).astype(int)
    return out


# ============================================================
# Componente adulto (IEA): todas las variantes de agregación
# ============================================================
def agregar_adultos(per: pd.DataFrame, valor: str, prefijo: str, edad_min: int,
                    eps: float, excluir_incompletos: bool) -> pd.DataFrame:
    """
    Devuelve, por hogar: media (principal), mediana, geométrica, máximo, mínimo,
    jefe/cónyuge y media ponderada con pesos OCDE modificados (1 para el primer
    adulto -jefe si es adulto, si no el de menor COMPONENTE-, 0,5 para el resto).
    """
    adultos = per["CH06"] >= edad_min
    base = _conteos(per, adultos, valor, "ADULTOS")
    v = per.loc[adultos & per[valor].notna(), K + [valor, "CH03", "COMPONENTE"]].copy()
    g = v.groupby(K)[valor]
    res = pd.DataFrame(index=base.index)
    res[f"{prefijo}_MEDIA"] = g.mean()
    res[f"{prefijo}_MEDIANA"] = g.median()
    res[f"{prefijo}_GEOM"] = np.exp(np.log(v[valor] + eps).groupby([v[k] for k in K]).mean()) - eps
    res[f"{prefijo}_MAX"] = g.max()
    res[f"{prefijo}_MIN"] = g.min()
    jc = v[v["CH03"].isin([1, 2])]
    res[f"{prefijo}_JEFECONY"] = jc.groupby(K)[valor].mean()
    v = v.assign(_orden=(v["CH03"] != 1).astype(int)).sort_values(K + ["_orden", "COMPONENTE"])
    v["_w"] = np.where(v.groupby(K).cumcount() == 0, 1.0, 0.5)
    v["_wx"] = v["_w"] * v[valor]
    gw = v.groupby(K)[["_w", "_wx"]].sum()
    res[f"{prefijo}_OCDE"] = gw["_wx"] / gw["_w"]
    if excluir_incompletos:
        res.loc[base["ADULTOS_INCOMPLETO"] == 1, :] = np.nan
    return base.join(res)


# ============================================================
# Componente infantil (ITE)
# ============================================================
def agregar_ninos(per: pd.DataFrame, excluir_incompletos: bool) -> pd.DataFrame:
    ninos = per["ES_NINO"] == 1
    base = _conteos(per, ninos, "ITE_BIN_IND", "NINOS")
    v = per.loc[ninos & per["ITE_BIN_IND"].notna(), K + ["ITE_BIN_IND", "ITE_CONT_IND"]]
    g = v.groupby(K)
    res = pd.DataFrame(index=base.index)
    res["ITE"] = g["ITE_BIN_IND"].mean()
    res["ITE_CONT"] = g["ITE_CONT_IND"].mean()
    res["PRIV_INFANTIL"] = (g["ITE_BIN_IND"].min() == 0).astype(float)
    if excluir_incompletos:
        res.loc[base["NINOS_INCOMPLETO"] == 1, :] = np.nan
    return base.join(res)


# ============================================================
# Privación adulta (estilo Alkire-Foster, binaria)
# ============================================================
def privacion_adulta(per: pd.DataFrame, edad_min: int, excluir_incompletos: bool) -> pd.DataFrame:
    adultos = per["CH06"] >= edad_min
    base = _conteos(per, adultos, "ANIOS_ESC", "ADULTOS")
    v = per.loc[adultos & per["ANIOS_ESC"].notna(), K + ["SEC_COMPLETA", "PRIM_COMPLETA"]]
    g = v.groupby(K)
    res = pd.DataFrame(index=base.index)
    res["PRIV_ADULTA"] = 1.0 - g["SEC_COMPLETA"].max()
    res["PRIV_ADULTA_PRIM"] = 1.0 - g["PRIM_COMPLETA"].max()
    if excluir_incompletos:
        res.loc[base["ADULTOS_INCOMPLETO"] == 1, :] = np.nan
    return res


# ============================================================
# Índice viejo (NE_legacy) corregido
# ============================================================
def agregar_legacy(per: pd.DataFrame, excluir_incompletos: bool) -> pd.DataFrame:
    rel = per["LEG_RELEVANTE"] == 1
    base = _conteos(per, rel, "IEAE", "LEG")
    res = pd.DataFrame(index=base.index)
    res["NE_LEGACY"] = per.loc[rel].groupby(K)["IEAE"].mean()
    if excluir_incompletos:
        res.loc[base["LEG_INCOMPLETO"] == 1, :] = np.nan
    return base.join(res)


# ============================================================
# Variables demográficas y predictores del hogar
# ============================================================
def variables_hogar(per: pd.DataFrame, hog: pd.DataFrame) -> pd.DataFrame:
    """
    Predictores nuevos. Proporciones de composición (menores, 65+) sobre todos los
    miembros; proporciones de características adultas sobre los miembros de 18+;
    ANALFABET (solo robustez) sobre los de 10+.
    """
    p = per.copy()
    edad = p["CH06"]
    a18 = edad >= 18
    p["_menor18"] = (edad < 18).astype(float)
    p["_menor6"] = (edad < 6).astype(float)
    p["_65mas"] = (edad >= 65).astype(float)
    p["_nino"] = p["ES_NINO"].astype(float)
    p["_mujer18"] = np.where(a18, (p["CH04"] == 2).astype(float), np.nan)
    p["_desocup18"] = np.where(a18, (p["ESTADO"] == config.ESTADO_DESOCUPADO).astype(float), np.nan)
    p["_jub18"] = np.where(a18, (p["CAT_INAC"] == config.CAT_INAC_JUBILADO).astype(float), np.nan)
    p["_est18"] = np.where(a18, (p["CAT_INAC"] == config.CAT_INAC_ESTUDIANTE).astype(float), np.nan)
    ext = p["CH15"].isin(config.CH15_EXTRANJERO).astype(float).where(p["CH15"].between(1, 5))
    p["_ext18"] = np.where(a18, ext, np.nan)
    p["_edad18"] = np.where(a18, edad, np.nan)
    p["_analf10"] = np.where(edad >= 10, (p["CH09"] == 2).astype(float), np.nan)
    p["_edad"] = edad.astype(float)
    g = p.groupby(K)
    out = pd.DataFrame({
        "EDAD_MEDIA_ADULTOS": g["_edad18"].mean(),
        "PROP_MENORES18": g["_menor18"].mean(),
        "PROP_MENORES6": g["_menor6"].mean(),
        "PROP_65MAS": g["_65mas"].mean(),
        "N_MIEMBROS_REG": g.size(),
        "N_NINOS_6_17": g["_nino"].sum(),
        "FEM": g["_mujer18"].mean(),
        "DESOCUP": g["_desocup18"].mean(),
        "PROP_JUBILADOS": g["_jub18"].mean(),
        "PROP_ESTUDIANTES": g["_est18"].mean(),
        "PROP_EXTRANJEROS": g["_ext18"].mean(),
        "ANALFABET": g["_analf10"].mean(),
        "EDA": g["_edad"].mean(),   # edad media de todos los miembros (predictor viejo)
    })
    # ----------------------------------------------------------------
    # Jefe de hogar: algunos trimestres (p. ej. 2012T2) traen hogares con
    # más de un CH03 = 1. En esos casos las variables del jefe quedan NaN
    # (no se elige uno arbitrariamente) y se cuentan en N_JEFES.
    # ----------------------------------------------------------------
    jefes = p[p["CH03"] == 1]
    out["N_JEFES"] = jefes.groupby(K).size().reindex(out.index, fill_value=0)
    jefe = jefes.drop_duplicates(K, keep=False).set_index(K)
    out["JEFE_MUJER"] = (jefe["CH04"] == 2).astype(float)
    out["JEFE_EDAD"] = jefe["CH06"].astype(float)

    h = hog.set_index(K)
    hv = pd.DataFrame(index=h.index)
    hv["HAC"] = (h["IX_TOT"] / h["II2"]).where(h["II2"].between(1, 50))
    vii = [c for c in ["VII1_1", "VII1_2", "VII2_1", "VII2_2", "VII2_3", "VII2_4"] if c in h.columns]
    if vii:
        vals = h[vii].where(h[vii].apply(lambda s: s.between(1, 50)))
        personas = vals.apply(lambda fila: fila.dropna().nunique(), axis=1).astype(float)
    else:
        personas = pd.Series(np.nan, index=h.index)
    hv["PERSONAS_TAREAS"] = personas
    hv["INDICE_CARGA_COMPARTIDA"] = personas / h["IX_TOT"]
    return out.join(hv, how="outer")
