# ============================================================
# Agregados v2: intervalos de confianza por bootstrap de hogares
# ============================================================
"""
La base pública de la EPH no trae conglomerados ni estratos del diseño
muestral, así que los IC se aproximan con un bootstrap de HOGARES: se
remuestrean hogares con reposición (todos sus miembros van juntos) y se
recalcula cada estadístico ponderado (PONDERA, o PONDIH si involucra
ingresos). IC del 95 % por percentiles (2,5 y 97,5) y error estándar
bootstrap = desvío de las réplicas.

Implementación: casi todos los estadísticos son cocientes de sumas
ponderadas, sum_h a_h / sum_h d_h, donde a_h y d_h son sumas dentro del
hogar h (para estadísticos de personas, se suman sus miembros). Una réplica
con c_h copias de cada hogar da sum c_h a_h / sum c_h d_h, así que todas las
réplicas salen de un producto de matrices. Con c_h = 1 se recupera la
estimación puntual, que se verifica contra las funciones originales del
pipeline. El Spearman IEA-IPCF (sin ponderar, como en la sección 4.3) se
recalcula réplica por réplica sobre las filas remuestreadas.

Advertencia: al no reflejar el diseño por conglomerados y estratos, estos
IC son aproximados y probablemente subestiman la varianza.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config, descriptivos, pobreza_ingresos
from .ponderados import media_pond, proporcion_pond

K = config.CLAVE_HOGAR


# ------------------------------------------------------------
# Construcción de los vectores (a_h, d_h) por estadístico
# ------------------------------------------------------------
def _par(x: pd.Series, w: pd.Series, en: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Media ponderada de x sobre las filas `en` (ignora NaN y pesos <= 0, como media_pond)."""
    x = pd.to_numeric(x, errors="coerce").astype(float)
    w = pd.to_numeric(w, errors="coerce").astype(float)
    ok = en & x.notna() & w.notna() & (w > 0)
    a = np.where(ok, w * x.fillna(0), 0.0)
    d = np.where(ok, w, 0.0)
    return a, d


def _par_personas(per: pd.DataFrame, idx_hogar: pd.Index, x: pd.Series, w: pd.Series, en: pd.Series):
    """Igual que _par pero para personas: suma dentro de cada hogar (orden de idx_hogar)."""
    a, d = _par(x, w, en)
    g = pd.DataFrame({"a": a, "d": d}, index=per.index).groupby([per[k] for k in K]).sum()
    g = g.reindex(idx_hogar, fill_value=0.0)
    return g["a"].to_numpy(), g["d"].to_numpy()


def estadisticos(base: pd.DataFrame, per: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Devuelve (definiciones, A, D): A y D son matrices hogares x estadísticos.
    `definiciones` tiene nombre, etiqueta en inglés, unidad y escala (100 para porcentajes).
    """
    b = base.reset_index(drop=True)
    idx = pd.MultiIndex.from_frame(b[K])
    m = b["MUESTRA_PRINCIPAL"] == 1
    cols, defs = [], []

    def agregar(nombre, etiqueta, par, escala=1.0, unidad="share"):
        cols.append(par)
        defs.append({"estadistico": nombre, "Statistic": etiqueta, "Units": unidad, "escala": escala})

    # --- Medias de los índices (PONDERA, muestra principal) ---
    for v, et in [("IEA", "Mean IEA"), ("ITE", "Mean ITE"), ("IEH_W070", "Mean IEH (w = 0.7)"),
                  ("NE_LEGACY", "Mean NE legacy")]:
        agregar(f"media_{v}", et, _par(b[v], b["PONDERA"], m), unidad="index (0-1)")
    # --- Proporciones de privación (PRIV_INFANTIL es NaN sin chicos: queda sobre hogares con chicos) ---
    for v, et in [("PRIV_ADULTA", "Share PRIV_ADULTA"), ("PRIV_INFANTIL", "Share PRIV_INFANTIL (households with children 6-17)"),
                  ("PE_NUEVA", "Share PE_NUEVA"), ("PE_NUEVA_INTER", "Share PE_NUEVA_INTER"),
                  ("PE_IEA_ABS", "Share IEA < 1")]:
        agregar(f"prop_{v}", et, _par(b[v], b["PONDERA"], m))
    # --- Pobreza e indigencia por ingresos (PONDIH), como tasas_oficiales ---
    con_itf = b["ITF"].notna()
    agregar("pobreza_hogares", "Income poverty, households (%)", _par(b["POBRE_ING"], b["PONDIH"], con_itf), 100, "%")
    agregar("indigencia_hogares", "Income indigence, households (%)",
            _par(b["INDIGENTE_ING"], b["PONDIH"], con_itf), 100, "%")
    p = per[K + ["PONDIH"]].merge(b[K + ["POBRE_ING", "INDIGENTE_ING"]], on=K, how="inner")
    en_p = p["POBRE_ING"].notna()
    agregar("pobreza_personas", "Income poverty, persons (%)",
            _par_personas(p, idx, p["POBRE_ING"], p["PONDIH"], en_p), 100, "%")
    agregar("indigencia_personas", "Income indigence, persons (%)",
            _par_personas(p, idx, p["INDIGENTE_ING"], p["PONDIH"], en_p), 100, "%")
    # --- Focalización PE_NUEVA vs pobreza por ingresos (PONDIH, muestra principal), como focalizacion() ---
    ok = m & b["PE_NUEVA"].notna() & b["POBRE_ING"].notna() & (b["PONDIH"] > 0)
    priv, pobre = b["PE_NUEVA"] == 1, b["POBRE_ING"] == 1
    w = b["PONDIH"].where(ok, 0.0).fillna(0.0).to_numpy()
    agregar("focal_PE_NUEVA_no_pobres", "PE_NUEVA households not income poor (% of deprived)",
            (w * (priv & ~pobre), w * priv), 100, "%")
    agregar("focal_pobres_sin_PE_NUEVA", "Income-poor households without PE_NUEVA (% of poor)",
            (w * (pobre & ~priv), w * pobre), 100, "%")
    agregar("focal_PE_NUEVA_y_pobres", "Households both PE_NUEVA and income poor (% of all)",
            (w * (priv & pobre), w), 100, "%")
    # --- IEA por tramo de edad de las personas (adultos 25+ de hogares de la muestra principal) ---
    pa = per[K + ["CH06", "IEA_FIJA_IND", "PONDERA"]].merge(b.loc[m, K], on=K)
    pa = pa[pa["CH06"] >= config.PARAMETROS.edad_adulto]
    tramo = descriptivos._tramo(pa["CH06"])
    for t in config.ETIQUETAS_TRAMOS:
        agregar(f"iea_persona_tramo_{t}", f"Mean IEA, persons aged {t}",
                _par_personas(pa, idx, pa["IEA_FIJA_IND"], pa["PONDERA"], tramo == t), unidad="index (0-1)")
    # --- IEA por región (hogares, muestra principal) ---
    for r, nom in sorted(config.REGIONES.items()):
        agregar(f"iea_region_{nom.replace(' ', '_')}", f"Mean IEA, {nom}",
                _par(b["IEA"], b["PONDERA"], m & (b["REGION"] == r)), unidad="index (0-1)")

    A = np.column_stack([a for a, _ in cols]).astype(float)
    D = np.column_stack([d for _, d in cols]).astype(float)
    return pd.DataFrame(defs), A, D


def puntuales_originales(base: pd.DataFrame, per: pd.DataFrame) -> dict:
    """Las mismas estimaciones con las funciones originales del pipeline (para el control)."""
    m = base[base["MUESTRA_PRINCIPAL"] == 1]
    w = m["PONDERA"]
    o = {f"media_{v}": media_pond(m[v], w) for v in ["IEA", "ITE", "IEH_W070", "NE_LEGACY"]}
    o.update({f"prop_{v}": proporcion_pond(m[v], w)
              for v in ["PRIV_ADULTA", "PRIV_INFANTIL", "PE_NUEVA", "PE_NUEVA_INTER", "PE_IEA_ABS"]})
    o.update({k: 100 * v for k, v in pobreza_ingresos.tasas_oficiales(base, per).items()})
    f = pobreza_ingresos.focalizacion(m, "PE_NUEVA")
    o["focal_PE_NUEVA_no_pobres"] = f["pct_PE_NUEVA_no_pobres"]
    o["focal_pobres_sin_PE_NUEVA"] = f["pct_pobres_sin_PE_NUEVA"]
    o["focal_PE_NUEVA_y_pobres"] = f["pct_PE_NUEVA_y_pobres_del_total"]
    coh = descriptivos.iea_por_cohorte(per, base)["IEA fixed norm (person)"]
    o.update({f"iea_persona_tramo_{t}": v for t, v in coh.items()})
    reg = descriptivos.por_region(base)[descriptivos.ETIQUETAS_EN["IEA"]]
    o.update({f"iea_region_{n.replace(' ', '_')}": v for n, v in reg.items()})
    return o


# ------------------------------------------------------------
# Réplicas
# ------------------------------------------------------------
def bootstrap(base: pd.DataFrame, per: pd.DataFrame, n_rep: int | None = None, seed: int | None = None,
              reg=None, bloque: int = 100) -> tuple[pd.DataFrame, dict]:
    n_rep = n_rep or config.N_BOOTSTRAP
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    b = base.reset_index(drop=True)
    defs, A, D = estadisticos(b, per)
    n = len(b)
    escala = defs["escala"].to_numpy()

    # --- Control: la estimación puntual (c_h = 1) reproduce las funciones del pipeline ---
    punto = A.sum(0) / D.sum(0) * escala
    orig = puntuales_originales(base, per)
    difs = {s: abs(punto[i] - orig[s]) for i, s in enumerate(defs["estadistico"])}
    ok = all(np.isclose(punto[i], orig[s], rtol=0, atol=1e-10) for i, s in enumerate(defs["estadistico"]))
    if reg is not None:
        reg.afirmar(ok, "Bootstrap: la estimación puntual de cada estadístico reproduce la del pipeline "
                        f"(máx. |dif| = {max(difs.values()):.2e})")
    elif not ok:
        raise AssertionError(f"Bootstrap: estimación puntual distinta de la del pipeline: {difs}")

    # --- Spearman IEA-IPCF (sin ponderar, sobre la muestra principal con IPCF) ---
    sub = ((b["MUESTRA_PRINCIPAL"] == 1) & b["IPCF"].notna() & b["IEA"].notna()).to_numpy()
    iea, ipcf = b["IEA"].to_numpy(float), b["IPCF"].to_numpy(float)
    rho0 = spearmanr(iea[sub], ipcf[sub]).statistic

    reps = np.empty((n_rep, A.shape[1]))
    rhos = np.empty(n_rep)
    hechas = 0
    while hechas < n_rep:
        k = min(bloque, n_rep - hechas)
        C = np.empty((k, n))
        for j in range(k):
            ii = rng.integers(0, n, n)
            C[j] = np.bincount(ii, minlength=n)
            s = ii[sub[ii]]
            rhos[hechas + j] = spearmanr(iea[s], ipcf[s]).statistic
        with np.errstate(invalid="ignore", divide="ignore"):
            reps[hechas:hechas + k] = (C @ A) / (C @ D) * escala
        hechas += k

    filas = []
    for i, r in defs.iterrows():
        x = reps[:, i]
        filas.append({"estadistico": r["estadistico"], "Statistic": r["Statistic"], "Units": r["Units"],
                      "Estimate": punto[i], "CI 2.5%": np.nanpercentile(x, 2.5),
                      "CI 97.5%": np.nanpercentile(x, 97.5), "Bootstrap SE": np.nanstd(x, ddof=1)})
    filas.append({"estadistico": "spearman_IEA_IPCF", "Statistic": "Spearman IEA vs IPCF (unweighted)",
                  "Units": "correlation", "Estimate": rho0, "CI 2.5%": np.percentile(rhos, 2.5),
                  "CI 97.5%": np.percentile(rhos, 97.5), "Bootstrap SE": np.std(rhos, ddof=1)})
    tab = pd.DataFrame(filas)
    esc = {}
    for _, r in tab.iterrows():
        esc[f"ic95_{r['estadistico']}_inf"] = r["CI 2.5%"]
        esc[f"ic95_{r['estadistico']}_sup"] = r["CI 97.5%"]
        esc[f"ic95_{r['estadistico']}_ee"] = r["Bootstrap SE"]
    esc["ic95_n_replicas"] = n_rep
    if reg is not None:
        dentro = ((tab["Estimate"] >= tab["CI 2.5%"]) & (tab["Estimate"] <= tab["CI 97.5%"])).all()
        reg.afirmar(bool(dentro), "Bootstrap: cada estimación puntual cae dentro de su IC del 95 %")
    tab = tab.set_index("estadistico")
    tab.index.name = "Key (resultados_clave.json: ic95_<key>_inf/_sup/_ee)"
    return tab, esc
