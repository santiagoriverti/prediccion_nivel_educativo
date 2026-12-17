# ============================================================
# Estadística descriptiva ponderada y descomposición de composición
# ============================================================
"""
Todo está ponderado: PONDERA en general y PONDIH para lo que involucra
ingreso (IPCF, ITF, deciles, pobreza). Las figuras llevan etiquetas en inglés.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import gaussian_kde

from . import config
from .ponderados import (cuantil_pond, media_pond, media_por_grupo, proporcion_pond,
                         resumen_pond)

K = config.CLAVE_HOGAR

ETIQUETAS_EN = {
    "NE_LEGACY": "NE (legacy, corrected)", "IEA": "Adult education index (IEA)",
    "ITE": "School trajectory index (ITE)", "IEH_W070": "Composite index (IEH, w = 0.7)",
    "IEH_W050": "Composite index (IEH, w = 0.5)", "IEH_W100": "Composite index (IEH, w = 1)",
    "IEA_COH_MEDIA": "IEA, cohort norm", "ANIOS_AD_MEDIA": "Mean years of schooling (adults 25+)",
    "ITE_CONT": "ITE, continuous", "IPCF": "Per capita family income (IPCF)", "ITF": "Total family income (ITF)",
    "IX_TOT": "Household size", "EDAD_MEDIA_ADULTOS": "Mean age of adults (18+)",
    "PROP_MENORES18": "Share of members under 18", "PROP_MENORES6": "Share of members under 6",
    "PROP_65MAS": "Share of members 65+", "JEFE_MUJER": "Female household head",
    "JEFE_EDAD": "Age of household head", "HAC": "Persons per bedroom (crowding)",
    "INDICE_CARGA_COMPARTIDA": "Shared housework index", "FEM": "Share of women (18+)",
    "DESOCUP": "Share unemployed (18+)", "PROP_JUBILADOS": "Share retired/pensioners (18+)",
    "PROP_ESTUDIANTES": "Share students (18+)", "PROP_EXTRANJEROS": "Share foreign-born (18+)",
    "ANALFABET": "Share illiterate (10+)", "EDA": "Mean age of all members",
    "LOG_IPCF": "log(1 + IPCF)", "PRIV_ADULTA": "Adult deprivation", "PRIV_INFANTIL": "Child deprivation",
    "PE_NUEVA": "Educational deprivation (union)", "PE_NUEVA_INTER": "Educational deprivation (intersection)",
    "PRIV_ADULTA_PRIM": "Adult deprivation (primary)", "PE_IEA_ABS": "Educational poverty (IEA < 1)",
    "PE_ANIOS_PROM": "Educational poverty (mean adult years < 12)",
    "POBRE_ING": "Income poor", "INDIGENTE_ING": "Income indigent",
}

VARIABLES_RESUMEN = ["NE_LEGACY", "IEA", "IEA_COH_MEDIA", "ANIOS_AD_MEDIA", "ITE", "ITE_CONT", "IEH_W070",
                     "IEH_W050", "PRIV_ADULTA", "PRIV_INFANTIL", "PE_NUEVA", "IPCF", "ITF", "IX_TOT",
                     "EDAD_MEDIA_ADULTOS", "PROP_MENORES18", "PROP_MENORES6", "PROP_65MAS", "JEFE_MUJER",
                     "JEFE_EDAD", "HAC", "INDICE_CARGA_COMPARTIDA", "FEM", "DESOCUP", "PROP_JUBILADOS",
                     "PROP_ESTUDIANTES", "PROP_EXTRANJEROS", "ANALFABET", "EDA"]


def _en(c):
    return ETIQUETAS_EN.get(c, c)


# ============================================================
# Tabla resumen ponderada
# ============================================================
def tabla_resumen(base: pd.DataFrame) -> pd.DataFrame:
    pesos = {v: ("PONDIH" if v in ("IPCF", "ITF") else "PONDERA") for v in VARIABLES_RESUMEN}
    t = resumen_pond(base, VARIABLES_RESUMEN, pesos)
    t.index = [_en(v) for v in t.index]
    t.columns = ["Weight", "N", "Mean", "SD", "P25", "P50", "P75", "Skewness", "Excess kurtosis"]
    return t


# ============================================================
# Distribuciones (histograma + KDE ponderados)
# ============================================================
def fig_distribuciones(base: pd.DataFrame, variables=("NE_LEGACY", "IEA", "ITE", "IEH_W070")):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, v in zip(axes.ravel(), variables):
        d = base[[v, "PONDERA"]].dropna()
        x, w = d[v].to_numpy(), d["PONDERA"].to_numpy()
        ax.hist(x, bins=30, weights=w / w.sum(), color="#4C72B0", alpha=0.75, edgecolor="white")
        if np.unique(x).size > 2:
            grid = np.linspace(0, 1, 400)
            kde = gaussian_kde(x, weights=w)
            ax2 = ax.twinx()
            ax2.plot(grid, kde(grid), color="#C44E52", lw=1.6)
            ax2.set_yticks([])
        m = media_pond(x, w)
        med = cuantil_pond(x, w, 0.5)
        ax.axvline(m, color="black", ls="--", lw=1.2, label=f"Mean = {m:.3f}")
        ax.axvline(med, color="#55A868", ls="-", lw=1.2, label=f"Median = {med:.3f}")
        ax.set_xlabel(_en(v))
        ax.set_ylabel("Weighted share of households")
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def fig_distribucion_simple(base: pd.DataFrame, v: str):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    d = base[[v, "PONDERA"]].dropna()
    x, w = d[v].to_numpy(), d["PONDERA"].to_numpy()
    ax.hist(x, bins=30, weights=w / w.sum(), color="#4C72B0", alpha=0.75, edgecolor="white")
    ax.axvline(media_pond(x, w), color="black", ls="--", lw=1.2, label=f"Mean = {media_pond(x, w):.3f}")
    ax.axvline(cuantil_pond(x, w, 0.5), color="#55A868", lw=1.2, label=f"Median = {cuantil_pond(x, w, 0.5):.3f}")
    ax.set_xlabel(_en(v))
    ax.set_ylabel("Weighted share of households")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


# ============================================================
# IEA por cohorte de edad de los adultos
# ============================================================
def _tramo(edad: pd.Series) -> pd.Series:
    bins = [lo for lo, _ in config.TRAMOS_EDAD_ADULTOS] + [10_000]
    return pd.cut(edad, bins=bins, right=False, labels=config.ETIQUETAS_TRAMOS)


def iea_por_cohorte(per: pd.DataFrame, base: pd.DataFrame, p=config.PARAMETROS) -> pd.DataFrame:
    a = per[(per["CH06"] >= p.edad_adulto)].merge(base.loc[base["MUESTRA_PRINCIPAL"] == 1, K], on=K)
    a = a.assign(tramo=_tramo(a["CH06"]))
    filas = {}
    for col, nom in [("IEA_FIJA_IND", "IEA fixed norm (person)"), ("IEA_COHORTE_IND", "IEA cohort norm (person)"),
                     ("ANIOS_ESC", "Years of schooling (person)"), ("SEC_COMPLETA", "Completed secondary (person)")]:
        filas[nom] = media_por_grupo(a, col, "tramo", "PONDERA")["media"]
    n_p = a.groupby("tramo", observed=True).size()
    h = base[base["MUESTRA_PRINCIPAL"] == 1].copy()
    h["tramo"] = _tramo(h["EDAD_MEDIA_ADULTOS"].clip(lower=p.edad_adulto))
    filas["IEA fixed norm (household, by mean adult age)"] = media_por_grupo(h, "IEA", "tramo", "PONDERA")["media"]
    filas["IEA cohort norm (household, by mean adult age)"] = media_por_grupo(h, "IEA_COH_MEDIA", "tramo", "PONDERA")["media"]
    t = pd.DataFrame(filas)
    t["N persons"] = n_p
    t["N households"] = h.groupby("tramo", observed=True).size()
    t.index.name = "Age group"
    return t


# ============================================================
# Descomposición de composición (gradiente viejo por edad)
# ============================================================
TRAMOS_EDA = [0, 25, 35, 45, 55, 65, 200]
ETIQ_EDA = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]


def composicion_por_edad(base: pd.DataFrame) -> pd.DataFrame:
    h = base[base["MUESTRA_PRINCIPAL"] == 1].copy()
    h["tramo_EDA"] = pd.cut(h["EDA"], TRAMOS_EDA, right=False, labels=ETIQ_EDA)
    h["con_menores"] = np.where(h["PROP_MENORES18"] > 0, "With members <18", "Without members <18")
    filas = []
    for (tr, cm), g in h.groupby(["tramo_EDA", "con_menores"], observed=True):
        filas.append({"Mean age of members": tr, "Household type": cm, "N": len(g),
                      "NE legacy": media_pond(g["NE_LEGACY"], g["PONDERA"]),
                      "IEA": media_pond(g["IEA"], g["PONDERA"]),
                      "Share <18": media_pond(g["PROP_MENORES18"], g["PONDERA"])})
    for tr, g in h.groupby("tramo_EDA", observed=True):
        filas.append({"Mean age of members": tr, "Household type": "All", "N": len(g),
                      "NE legacy": media_pond(g["NE_LEGACY"], g["PONDERA"]),
                      "IEA": media_pond(g["IEA"], g["PONDERA"]),
                      "Share <18": media_pond(g["PROP_MENORES18"], g["PONDERA"])})
    return pd.DataFrame(filas).set_index(["Mean age of members", "Household type"]).sort_index()


def fig_composicion(tabla: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, col in zip(axes, ["NE legacy", "IEA"]):
        for tipo, est in [("With members <18", "-o"), ("Without members <18", "-s"), ("All", "--^")]:
            try:
                s = tabla.xs(tipo, level="Household type")[col]
            except KeyError:
                continue
            ax.plot(s.index.astype(str), s.values, est, label=tipo)
        ax.set_title(col)
        ax.set_xlabel("Mean age of household members")
    axes[0].set_ylabel("Weighted mean")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def regresion_composicion(base: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """WLS (PONDERA) con errores HC1 de NE_legacy e IEA sobre la composición del hogar."""
    h = base[base["MUESTRA_PRINCIPAL"] == 1]
    xs = ["PROP_MENORES18", "PROP_MENORES6", "EDAD_MEDIA_ADULTOS"]
    filas, escalares = [], {}
    for y in ["NE_LEGACY", "IEA"]:
        d = h[[y, "PONDERA"] + xs].dropna()
        X = sm.add_constant(d[xs])
        r = sm.WLS(d[y], X, weights=d["PONDERA"]).fit(cov_type="HC1")
        for v in ["const"] + xs:
            ci = r.conf_int().loc[v]
            filas.append({"Dependent": _en(y), "Variable": _en(v) if v != "const" else "Constant",
                          "Coef.": r.params[v], "Robust SE (HC1)": r.bse[v], "p-value": r.pvalues[v],
                          "CI 2.5%": ci[0], "CI 97.5%": ci[1]})
        filas.append({"Dependent": _en(y), "Variable": "R-squared", "Coef.": r.rsquared})
        filas.append({"Dependent": _en(y), "Variable": "N", "Coef.": float(r.nobs)})
        escalares[f"comp_reg_{y}_r2"] = r.rsquared
        for v in xs:
            escalares[f"comp_reg_{y}_coef_{v}"] = r.params[v]
            escalares[f"comp_reg_{y}_p_{v}"] = r.pvalues[v]
    # Solo composición (sin edad de adultos): cuánta varianza explica la presencia de chicos
    for y in ["NE_LEGACY", "IEA"]:
        d = h[[y, "PONDERA", "PROP_MENORES18", "PROP_MENORES6"]].dropna()
        r = sm.WLS(d[y], sm.add_constant(d[["PROP_MENORES18", "PROP_MENORES6"]]), weights=d["PONDERA"]).fit()
        escalares[f"comp_reg_{y}_r2_solo_menores"] = r.rsquared
    return pd.DataFrame(filas).set_index(["Dependent", "Variable"]), escalares


# ============================================================
# IEA por decil de ingreso, región y aglomerado
# ============================================================
def por_decil(base: pd.DataFrame) -> pd.DataFrame:
    h = base[(base["MUESTRA_PRINCIPAL"] == 1) & base["DECCFR"].between(1, 10) & (base["PONDIH"] > 0)]
    t = pd.DataFrame({_en(v): media_por_grupo(h, v, "DECCFR", "PONDIH")["media"]
                      for v in ["IEA", "IEA_COH_MEDIA", "NE_LEGACY", "PRIV_ADULTA", "PE_NUEVA"]})
    t["N"] = h.groupby("DECCFR").size()
    t.index = t.index.astype(int)
    t.index.name = "IPCF decile (national)"
    return t


def por_region(base: pd.DataFrame) -> pd.DataFrame:
    h = base[base["MUESTRA_PRINCIPAL"] == 1]
    t = pd.DataFrame({_en(v): media_por_grupo(h, v, "REGION", "PONDERA")["media"]
                      for v in ["IEA", "IEA_COH_MEDIA", "NE_LEGACY", "ITE", "PRIV_ADULTA", "PE_NUEVA"]})
    t["N"] = h.groupby("REGION").size()
    t.index = [config.REGIONES.get(int(r), r) for r in t.index]
    t.index.name = "Region"
    return t


def por_aglomerado(base: pd.DataFrame) -> pd.DataFrame:
    h = base[base["MUESTRA_PRINCIPAL"] == 1]
    t = pd.DataFrame({_en(v): media_por_grupo(h, v, "AGLOMERADO", "PONDERA")["media"]
                      for v in ["IEA", "NE_LEGACY", "PE_NUEVA"]})
    t["N"] = h.groupby("AGLOMERADO").size()
    t.index = t.index.astype(int)
    t.index.name = "Agglomerate (EPH code)"
    return t.sort_values(_en("IEA"), ascending=False)


def fig_barras(t: pd.DataFrame, col: str, xlabel: str, horizontal: bool = False):
    fig, ax = plt.subplots(figsize=(7, 4.5) if not horizontal else (7, 9))
    s = t[col]
    if horizontal:
        ax.barh(s.index.astype(str), s.values, color="#4C72B0")
        ax.invert_yaxis()
        ax.set_xlabel(col)
        ax.set_ylabel(xlabel)
    else:
        ax.bar(s.index.astype(str), s.values, color="#4C72B0")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(col)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return fig


# ============================================================
# Proporciones de privación (hogar y persona)
# ============================================================
def proporciones_privacion(base: pd.DataFrame, per: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    h = base[base["MUESTRA_PRINCIPAL"] == 1]
    pers = per[K + ["PONDERA"]].merge(h[K + ["PRIV_ADULTA", "PRIV_INFANTIL", "PE_NUEVA", "PE_NUEVA_INTER",
                                              "PRIV_ADULTA_PRIM", "PE_IEA_ABS", "PE_ANIOS_PROM", "N_NINOS"]], on=K)
    filas, esc = [], {}
    for v in ["PRIV_ADULTA", "PRIV_ADULTA_PRIM", "PRIV_INFANTIL", "PE_NUEVA", "PE_NUEVA_INTER", "PE_IEA_ABS",
              "PE_ANIOS_PROM"]:
        hh = h if v != "PRIV_INFANTIL" else h[h["N_NINOS"] > 0]
        pp = pers if v != "PRIV_INFANTIL" else pers[pers["N_NINOS"] > 0]
        ph = proporcion_pond(hh[v], hh["PONDERA"])
        pq = proporcion_pond(pp[v], pp["PONDERA"])
        fila = {"Indicator": _en(v), "Households (share)": ph, "Persons (share)": pq,
                "N households": int(hh[v].notna().sum())}
        if v == "PRIV_INFANTIL":
            fila["Indicator"] += " (households with children 6-17)"
            fila["Households (share), all households"] = proporcion_pond(h[v].fillna(0), h["PONDERA"])
        filas.append(fila)
        esc[f"prop_hogares_{v}"] = ph
        esc[f"prop_personas_{v}"] = pq
    esc["prop_hogares_PRIV_INFANTIL_sobre_todos"] = proporcion_pond(h["PRIV_INFANTIL"].fillna(0), h["PONDERA"])
    esc["prop_hogares_con_ninos_6_17"] = proporcion_pond((h["N_NINOS"] > 0).astype(float), h["PONDERA"])
    return pd.DataFrame(filas).set_index("Indicator"), esc
