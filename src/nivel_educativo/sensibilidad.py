# ============================================================
# Sensibilidad de la agregación, la normalización y los parámetros
# ============================================================
"""
Núcleo para una revista de medición:
* correlaciones de Spearman y Kendall entre variantes (+ NE_legacy);
* tasas de reclasificación de pobreza educativa (umbral mediana y absoluto)
  entre la variante principal (IEA = media aritmética, norma fija) y cada alternativa;
* estabilidad del ranking de aglomerados entre variantes;
* sensibilidad a parámetros: edad adulta 30, terciario de 3 años, hogares incompletos.
"""
from __future__ import annotations

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from . import config, construccion
from .ponderados import cuantil_pond, media_pond, proporcion_pond

K = config.CLAVE_HOGAR

AGREG = ["MEDIA", "MEDIANA", "GEOM", "MAX", "MIN", "JEFECONY", "OCDE"]
NOMBRE_AGREG = {"MEDIA": "mean", "MEDIANA": "median", "GEOM": "geometric", "MAX": "max", "MIN": "min",
                "JEFECONY": "head & spouse", "OCDE": "OECD weights"}


def variantes() -> dict:
    """{columna: etiqueta en inglés} de todas las variantes comparadas."""
    v = {}
    for a in AGREG:
        v[f"IEA_FIJA_{a}"] = f"IEA fixed, {NOMBRE_AGREG[a]}"
    for a in AGREG:
        v[f"IEA_COH_{a}"] = f"IEA cohort, {NOMBRE_AGREG[a]}"
    v["ANIOS_AD_MEDIA"] = "Years of schooling, mean"
    v["IEH_W070"] = "IEH, w = 0.7"
    v["IEH_W050"] = "IEH, w = 0.5"
    v["NE_LEGACY"] = "NE legacy"
    return v


PRINCIPAL = "IEA_FIJA_MEDIA"


def _muestra(base):
    return base[(base["MUESTRA_PRINCIPAL"] == 1) & base["NE_LEGACY"].notna()]


def correlaciones(base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    v = variantes()
    d = _muestra(base)[list(v)].dropna()
    sp = d.rank().corr()                                  # Spearman = Pearson de rangos
    kd = pd.DataFrame(np.eye(len(v)), index=list(v), columns=list(v))
    cols = list(v)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            t = kendalltau(d[cols[i]], d[cols[j]]).statistic
            kd.iloc[i, j] = kd.iloc[j, i] = t
    sp.index = sp.columns = [v[c] for c in sp.columns]
    kd.index = kd.columns = [v[c] for c in kd.columns]
    return sp, kd


def fig_heatmap(m: pd.DataFrame, titulo: str):
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(m.values, vmin=m.values.min(), vmax=1, cmap="viridis")
    ax.set_xticks(range(len(m)))
    ax.set_xticklabels(m.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels(m.index, fontsize=8)
    for i in range(len(m)):
        for j in range(len(m)):
            ax.text(j, i, f"{m.values[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if m.values[i, j] < (m.values.min() + 1) / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label=titulo)
    fig.tight_layout()
    return fig


def reclasificacion(base: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    % de hogares que cambian de estado de pobreza educativa entre la variante principal y
    cada alternativa, con umbral de mediana ponderada de cada variante y con umbral absoluto
    (< 1; solo variantes en escala [0, 1] con 1 = norma cumplida).
    """
    v = variantes()
    d = _muestra(base)
    w = d["PONDERA"]
    med_p = cuantil_pond(d[PRINCIPAL], w, 0.5)
    pe_med_p = d[PRINCIPAL] < med_p
    pe_abs_p = d[PRINCIPAL] < 1
    filas, esc = [], {}
    for c, et in v.items():
        if c == PRINCIPAL:
            continue
        x = d[c]
        ok = x.notna()
        med = cuantil_pond(x[ok], w[ok], 0.5)
        cambio_med = (pe_med_p != (x < med))[ok]
        fila = {"Variant": et, "Median threshold": med,
                "Reclassified, median threshold (%)": 100 * proporcion_pond(cambio_med.astype(float), w[ok]),
                "Poor under variant, median threshold (%)": 100 * proporcion_pond((x[ok] < med).astype(float), w[ok])}
        if c not in ("ANIOS_AD_MEDIA", "NE_LEGACY"):
            cambio_abs = (pe_abs_p != (x < 1))[ok]
            fila["Reclassified, absolute threshold < 1 (%)"] = 100 * proporcion_pond(cambio_abs.astype(float), w[ok])
            fila["Poor under variant, absolute threshold (%)"] = 100 * proporcion_pond((x[ok] < 1).astype(float), w[ok])
            esc[f"reclasif_abs_{c}"] = fila["Reclassified, absolute threshold < 1 (%)"]
        fila["N"] = int(ok.sum())
        esc[f"reclasif_mediana_{c}"] = fila["Reclassified, median threshold (%)"]
        filas.append(fila)
    esc["umbral_mediana_principal"] = med_p
    esc["prop_pobres_principal_mediana_pct"] = 100 * proporcion_pond(pe_med_p.astype(float), w)
    esc["prop_pobres_principal_absoluto_pct"] = 100 * proporcion_pond(pe_abs_p.astype(float), w)
    return pd.DataFrame(filas).set_index("Variant"), esc


def ranking_aglomerados(base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    v = variantes()
    d = _muestra(base)
    medias = pd.DataFrame({c: d.groupby("AGLOMERADO")[[c, "PONDERA"]].apply(
        lambda g: media_pond(g[c], g["PONDERA"])) for c in v})
    filas = []
    for c, et in v.items():
        if c == PRINCIPAL:
            continue
        r = spearmanr(medias[PRINCIPAL], medias[c], nan_policy="omit").statistic
        filas.append({"Variant": et, "Spearman with principal (agglomerate means)": r,
                      "Max rank shift": int((medias[PRINCIPAL].rank(ascending=False)
                                             - medias[c].rank(ascending=False)).abs().max())})
    medias.columns = [v[c] for c in medias.columns]
    medias.index = medias.index.astype(int)
    medias.index.name = "Agglomerate (EPH code)"
    return pd.DataFrame(filas).set_index("Variant"), medias


# ============================================================
# Sensibilidad a parámetros (reconstruye las bases)
# ============================================================
ESCENARIOS = {
    "Principal (adults 25+, tertiary 2 y, exclude incomplete)": {},
    "Adults 30+": {"edad_adulto": 30},
    "Tertiary = 3 years": {"dur_terciario": 3},
    "Incomplete households included (valid members)": {"excluir_incompletos": False},
}


def parametros(ind: pd.DataFrame, hog: pd.DataFrame, base_principal: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Recalcula el índice con cada escenario y lo compara con el principal."""
    bp = base_principal.set_index(K)
    filas, esc = [], {}
    for nombre, cambios in ESCENARIOS.items():
        p = replace(config.PARAMETROS, **cambios)
        b, _, info = construccion.construir_bases(ind, hog, p, reg=None, ya_preparadas=True)
        b = b.set_index(K)
        m = b[b["MUESTRA_PRINCIPAL"] == 1]
        comun = m.index.intersection(bp.index[bp["MUESTRA_PRINCIPAL"] == 1])
        w = m["PONDERA"]
        fila = {
            "Scenario": nombre, "N households": len(m),
            "Mean IEA": media_pond(m["IEA"], w),
            "Mean IEA cohort": media_pond(m["IEA_COH_MEDIA"], w),
            "Mean NE legacy": media_pond(m["NE_LEGACY"], w),
            "Adult deprivation (%)": 100 * proporcion_pond(m["PRIV_ADULTA"], w),
            "Educational deprivation, union (%)": 100 * proporcion_pond(m["PE_NUEVA"], w),
            "IEA < 1 (%)": 100 * proporcion_pond(m["PE_IEA_ABS"], w),
            "Spearman IEA vs principal": spearmanr(m.loc[comun, "IEA"], bp.loc[comun, "IEA"]).statistic,
            "Reclassified PE union (%)": 100 * proporcion_pond(
                (m.loc[comun, "PE_NUEVA"] != bp.loc[comun, "PE_NUEVA"]).astype(float), m.loc[comun, "PONDERA"]),
            "Reclassified IEA < 1 (%)": 100 * proporcion_pond(
                (m.loc[comun, "PE_IEA_ABS"] != bp.loc[comun, "PE_IEA_ABS"]).astype(float), m.loc[comun, "PONDERA"]),
            "Households in common": len(comun),
        }
        filas.append(fila)
        clave = {"": "principal", "edad_adulto": "adultos30", "dur_terciario": "terciario3",
                 "excluir_incompletos": "incluye_incompletos"}[next(iter(cambios), "")]
        for k, val in fila.items():
            if k != "Scenario":
                esc[f"sens_{clave}_{k.lower().replace(' ', '_').replace('(%)', 'pct').replace(',', '').replace('<', 'lt').replace('.', '')}"] = val
    return pd.DataFrame(filas).set_index("Scenario"), esc


# ============================================================
# Agregados v2: sensibilidad de los cortes de cohorte
# ============================================================
def _cortes(k: int) -> str:
    """Descripción de los cortes de nacimiento desplazados k años."""
    n = config.NORMAS_COHORTE
    return (f"<={n[0][1] + k}: {n[0][2]}y; {n[1][0] + k}-{n[1][1] + k}: {n[1][2]}y; "
            f">={n[2][0] + k}: {n[2][2]}y")


def cortes_cohorte(ind: pd.DataFrame, hog: pd.DataFrame, base_principal: pd.DataFrame,
                   desplazamientos=None, reg=None) -> tuple[pd.DataFrame, dict]:
    """
    Recalcula IEA_COH_MEDIA desplazando todos los cortes de año de nacimiento k años
    (k en config.DESPLAZAMIENTOS_COHORTE). Compara con la cohorte base (k = 0) y con el
    IEA principal. La norma fija no depende de los cortes: se afirma que el IEA principal
    y la muestra analítica no cambian.
    """
    from . import descriptivos
    desplazamientos = desplazamientos or config.DESPLAZAMIENTOS_COHORTE
    bp = base_principal.set_index(K)
    mp = bp[bp["MUESTRA_PRINCIPAL"] == 1]
    filas, esc = [], {}
    for k in desplazamientos:
        p = replace(config.PARAMETROS, desplazamiento_cohorte=k)
        b, per, _ = construccion.construir_bases(ind, hog, p, reg=None, ya_preparadas=True)
        b = b.set_index(K)
        m = b[b["MUESTRA_PRINCIPAL"] == 1]
        # --- Asserts: la norma fija y la muestra no dependen de los cortes ---
        ok_muestra = m.index.equals(mp.index)
        ok_iea = ok_muestra and np.allclose(m["IEA"], mp["IEA"], equal_nan=True)
        if reg is not None:
            reg.afirmar(ok_muestra, f"Cohorte desplazada {k:+d}: la muestra principal no cambia")
            reg.afirmar(ok_iea, f"Cohorte desplazada {k:+d}: el IEA principal (norma fija) no cambia")
        else:
            assert ok_muestra and ok_iea, f"desplazamiento {k}: cambió la muestra o el IEA principal"
        if k == 0 and not np.allclose(m["IEA_COH_MEDIA"], mp["IEA_COH_MEDIA"], equal_nan=True):
            raise AssertionError("El desplazamiento 0 no reproduce IEA_COH_MEDIA de la base principal")
        w = m["PONDERA"]
        coh_base = mp["IEA_COH_MEDIA"]
        pe_k, pe_0 = (m["IEA_COH_MEDIA"] < 1), (coh_base < 1)
        fila = {"Shift (years)": k, "Birth-year cut-offs": _cortes(k),
                "Mean IEA cohort (weighted)": media_pond(m["IEA_COH_MEDIA"], w),
                "Spearman vs base cohort": spearmanr(m["IEA_COH_MEDIA"], coh_base).statistic,
                "Spearman vs main IEA": spearmanr(m["IEA_COH_MEDIA"], m["IEA"]).statistic,
                "IEA cohort < 1 (%)": 100 * proporcion_pond(pe_k.astype(float), w),
                "Reclassified vs base cohort (%)": 100 * proporcion_pond((pe_k != pe_0).astype(float), w)}
        tr = descriptivos.iea_por_cohorte(per, b.reset_index(), p)["IEA cohort norm (person)"]
        for t, v in tr.items():
            fila[f"IEA cohort, persons {t}"] = v
        filas.append(fila)
        clave = f"sens_cohorte_desplaz_{'m' if k < 0 else 'p' if k > 0 else ''}{abs(k)}"
        esc[f"{clave}_media_iea_coh"] = fila["Mean IEA cohort (weighted)"]
        esc[f"{clave}_spearman_vs_cohorte_base"] = fila["Spearman vs base cohort"]
        esc[f"{clave}_spearman_vs_iea_principal"] = fila["Spearman vs main IEA"]
        esc[f"{clave}_pct_iea_coh_lt1"] = fila["IEA cohort < 1 (%)"]
        esc[f"{clave}_pct_reclasificados"] = fila["Reclassified vs base cohort (%)"]
        for t, v in tr.items():
            esc[f"{clave}_iea_coh_persona_{t}"] = v
    return pd.DataFrame(filas).set_index("Shift (years)"), esc
