# ============================================================
# Validación con el panel rotativo de la EPH (confiabilidad)
# ============================================================
"""
Esquema de rotación 2-2-2: un hogar del 4T2024 puede repetirse en el 3T2024
o en el 1T2025. Se emparejan hogares por CODUSU + NRO_HOGAR y se verifica,
por COMPONENTE, que sean los mismos adultos (mismo sexo y edad ±1 año).
Se reporta la estabilidad de IEA (correlación, diferencia media) y de
PE_NUEVA (% que mantiene la clasificación, kappa de Cohen).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score

from . import config, construccion, descarga, limpieza

K = config.CLAVE_HOGAR


def _bases_trimestre(anio, trim):
    ind, hog = descarga.obtener_trimestre(anio, trim)
    ind = limpieza.preparar_individual(ind)
    hog = limpieza.preparar_hogar(hog)
    base, per, _ = construccion.construir_bases(ind, hog, config.PARAMETROS, reg=None, ya_preparadas=True)
    return base, per


def emparejar(base0, per0, base1, per1, edad_min: int) -> pd.DataFrame:
    """Hogares presentes en ambos trimestres con los mismos adultos verificados."""
    comunes = base0[K].merge(base1[K], on=K)
    a0 = per0.loc[per0["CH06"] >= edad_min, K + ["COMPONENTE", "CH04", "CH06"]].merge(comunes, on=K)
    a1 = per1[K + ["COMPONENTE", "CH04", "CH06"]]
    m = a0.merge(a1, on=K + ["COMPONENTE"], how="left", suffixes=("_0", "_1"))
    m["ok"] = (m["CH04_0"] == m["CH04_1"]) & ((m["CH06_0"] - m["CH06_1"]).abs() <= 1)
    verif = m.groupby(K)["ok"].all().rename("mismos_adultos").reset_index()
    # Mismo número de adultos en ambos trimestres
    n0 = per0[per0["CH06"] >= edad_min].groupby(K).size().rename("n0")
    n1 = per1[per1["CH06"] >= edad_min].groupby(K).size().rename("n1")
    verif = verif.merge(n0, left_on=K, right_index=True).merge(n1, left_on=K, right_index=True, how="left")
    verif["mismos_adultos"] &= verif["n0"] == verif["n1"]
    return verif


def estabilidad(base_ref: pd.DataFrame, per_ref: pd.DataFrame, otros: dict) -> tuple[pd.DataFrame, dict]:
    filas, esc = [], {}
    edad = config.PARAMETROS.edad_adulto
    for etiqueta, (anio, trim) in otros.items():
        b1, p1 = _bases_trimestre(anio, trim)
        v = emparejar(base_ref, per_ref, b1, p1, edad)
        ok = v[v["mismos_adultos"]][K]
        cols = K + ["IEA", "PE_NUEVA", "PRIV_ADULTA", "MUESTRA_PRINCIPAL"]
        d = ok.merge(base_ref[cols], on=K).merge(b1[cols], on=K, suffixes=("_ref", "_otro"))
        d = d[(d["MUESTRA_PRINCIPAL_ref"] == 1) & (d["MUESTRA_PRINCIPAL_otro"] == 1)]
        x, y = d["IEA_ref"], d["IEA_otro"]
        pe0, pe1 = d["PE_NUEVA_ref"].astype(int), d["PE_NUEVA_otro"].astype(int)
        fila = {
            "Comparison": f"4T{config.ANIO} vs {etiqueta}",
            "Households in both quarters": len(v), "Same adults verified": int(v["mismos_adultos"].sum()),
            "Analytic sample (both)": len(d),
            "IEA Pearson": pearsonr(x, y).statistic, "IEA Spearman": spearmanr(x, y).statistic,
            "IEA mean difference (other - 4T)": float((y - x).mean()),
            "IEA mean absolute difference": float((y - x).abs().mean()),
            "IEA identical (%)": 100 * float((np.isclose(x, y)).mean()),
            "PE union same classification (%)": 100 * float((pe0 == pe1).mean()),
            "PE union Cohen kappa": cohen_kappa_score(pe0, pe1),
            "Adult deprivation same classification (%)": 100 * float(
                (d["PRIV_ADULTA_ref"] == d["PRIV_ADULTA_otro"]).mean()),
        }
        filas.append(fila)
        clave = etiqueta.replace(" ", "")
        for k, val in fila.items():
            if k != "Comparison":
                esc[f"panel_{clave}_{k.lower().replace(' ', '_').replace('(%)', 'pct').replace('(', '').replace(')', '').replace('-', '').replace('__', '_')}"] = val
    return pd.DataFrame(filas).set_index("Comparison"), esc
