# ============================================================
# Orquestador: una función por sección del notebook
# ============================================================
"""
`scripts/pipeline_paper.ipynb` solo llama a estas funciones en orden.
Cada sección escribe sus tablas, figuras y escalares a través del
`Exportador` y anota sus validaciones en el `Registro`.
"""
from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import (config, construccion, descarga, descriptivos, ejemplo, legacy, limpieza, manifiesto,
               modelos, pobreza_ingresos, sensibilidad)
from .ponderados import media_pond, proporcion_pond
from .reportes import Exportador
from .validacion import Registro

K = config.CLAVE_HOGAR


@dataclass
class Contexto:
    exp: Exportador = None
    reg: Registro = field(default_factory=Registro)
    ind_raw: pd.DataFrame = None
    hog_raw: pd.DataFrame = None
    ind: pd.DataFrame = None
    hog: pd.DataFrame = None
    base: pd.DataFrame = None
    per: pd.DataFrame = None
    info: dict = field(default_factory=dict)
    tiempos: dict = field(default_factory=dict)
    t0: float = field(default_factory=time.time)


def _t(ctx, nombre, t):
    ctx.tiempos[nombre] = round(time.time() - t, 1)
    print(f"  [{nombre}] {ctx.tiempos[nombre]} s")


# ============================================================
# 1. Datos
# ============================================================
def seccion_datos(ctx: Contexto | None = None) -> Contexto:
    t = time.time()
    ctx = ctx or Contexto()
    ctx.exp = Exportador()
    ctx.reg.seccion(f"DATOS EPH {config.TRIMESTRE}T{config.ANIO}: CLAVES Y PASOS DE FILTRADO")
    ctx.ind_raw, ctx.hog_raw = descarga.obtener_trimestre()
    ctx.ind = limpieza.preparar_individual(ctx.ind_raw, ctx.reg)
    ctx.hog = limpieza.preparar_hogar(ctx.hog_raw, ctx.reg)
    limpieza.validar_consistencia(ctx.ind, ctx.hog, ctx.reg)
    ctx.exp.escalar("n_hogares_base_hogar", len(ctx.hog), "Hogares en la base hogar EPH")
    ctx.exp.escalar("n_personas_base_individual", len(ctx.ind), "Personas en la base individual EPH")
    print(f"Base individual: {len(ctx.ind):,} personas | base hogar: {len(ctx.hog):,} hogares")
    _t(ctx, "datos", t)
    return ctx


# ============================================================
# 2. Índices
# ============================================================
def seccion_indices(ctx: Contexto) -> Contexto:
    t = time.time()
    exp, reg = ctx.exp, ctx.reg
    base, per, info = construccion.construir_bases(ctx.ind, ctx.hog, config.PARAMETROS, reg, ya_preparadas=True)
    base = pobreza_ingresos.clasificar_hogares(base, per)
    ctx.base, ctx.per, ctx.info = base, per, info
    for k, v in reg.conteos.items():
        exp.escalar(f"n_{k}" if not k.startswith("n_") else k, v)
    exp.escalar("umbral_mediana_iea", info["umbral_mediana_iea"],
                "Mediana ponderada de IEA en la muestra principal (umbral de pobreza educativa 'mediana')")
    exp.escalar("umbral_mediana_coincide_con_absoluto", bool(np.isclose(info["umbral_mediana_iea"], 1.0)))

    m = base[base["MUESTRA_PRINCIPAL"] == 1]
    w = m["PONDERA"]
    for c in ["NE_LEGACY", "IEA", "IEA_COH_MEDIA", "ANIOS_AD_MEDIA", "ITE", "ITE_CONT", "IEH_W100", "IEH_W070",
              "IEH_W050", "PRIV_ADULTA", "PRIV_ADULTA_PRIM", "PRIV_INFANTIL", "PE_NUEVA", "PE_NUEVA_INTER",
              "PE_IEA_ABS", "PE_IEA_MEDIANA", "PE_ANIOS_PROM"]:
        exp.escalar(f"media_pond_{c}", media_pond(m[c], w), "Media ponderada (PONDERA), muestra principal")
        exp.escalar(f"media_simple_{c}", m[c].mean(), "Media sin ponderar, muestra principal")
    leg = base[base["NE_LEGACY"].notna()]
    exp.escalar("n_hogares_ne_legacy", len(leg))
    exp.escalar("media_simple_NE_LEGACY_todos", leg["NE_LEGACY"].mean(), "NE_legacy en todos los hogares completos")
    exp.escalar("media_pond_NE_LEGACY_todos", media_pond(leg["NE_LEGACY"], leg["PONDERA"]))

    # --- Cambios respecto de la versión anterior ---
    tc = legacy.tabla_correcciones(ctx.ind_raw, ctx.hog_raw, base)
    ctx.info["tabla_correcciones"] = tc
    tc_en = tc.rename(columns={"paso": "Step", "N_hogares": "N households", "NE_media": "Mean NE",
                               "NE_media_ponderada": "Weighted mean NE", "NE_mediana": "Median NE",
                               "cambio_NE_media_vs_anterior": "Change in mean vs previous step"}).set_index("Step")
    tc_en.index = ["0. Original (previous version)", "1. + Household key CODUSU + NRO_HOGAR",
                   "2. + CH14 = 98/99 and CH12 = 9 as missing", "3. + Incomplete EGB mapped from grade 1",
                   "4. + No irrelevant filters, valid-member denominator, incomplete households excluded"]
    tc_en.index.name = "Step"
    exp.tabla(tc_en, "cambios_ne_por_correccion", "Effect of each correction on the legacy NE index",
              "NE medio y N de hogares al aplicar cada corrección (sección 'Cambios respecto de la versión anterior')",
              "Apéndice / respuesta a revisores")
    for i, r in tc.iterrows():
        exp.escalar(f"legacy_paso{i}_NE_media", r["NE_media"])
        exp.escalar(f"legacy_paso{i}_NE_media_pond", r["NE_media_ponderada"])
        exp.escalar(f"legacy_paso{i}_NE_mediana", r["NE_mediana"])
        exp.escalar(f"legacy_paso{i}_N_hogares", r["N_hogares"])

    # --- Ejemplo ilustrativo ---
    tab, det = ejemplo.tabla_ejemplo()
    tab.columns = ["Household A", "Household B", "Household C", "Household D"]
    nombres = {**descriptivos.ETIQUETAS_EN, **sensibilidad.variantes(),
               "NE_ORIGINAL_FORMULA": "NE, original formula (previous version)", "IEA": "IEA (main: fixed norm, mean)",
               "N_ADULTOS": "Adults 25+", "N_NINOS": "Children 6-17", "N_LEG": "Members 2+ (legacy denominator)"}
    tab.index = [nombres.get(i, i) for i in tab.index]
    tab.index.name = "Index"
    exp.tabla(tab, "ejemplo_ilustrativo", "Illustrative example: indices for four synthetic households",
              "Todos los índices (viejo y nuevos) de los hogares sintéticos A, B, C y D, calculados con el pipeline",
              "Sección de medición (ejemplo)")
    exp.tabla(det.set_index(["CODUSU", "COMPONENTE"]), "ejemplo_ilustrativo_personas",
              "Illustrative example: person-level components",
              "Detalle por persona del ejemplo (años, EDA_ESC/EDA_ESP, IEA e ITE individuales)",
              "Sección de medición (ejemplo)")
    for hog, col in [("A", "Household A"), ("B", "Household B"), ("C", "Household C"), ("D", "Household D")]:
        for idx, v in tab[col].items():
            exp.escalar(f"ejemplo_hogar{hog}_{idx}", v)
    print(f"Muestra principal: {len(m):,} hogares | IEA medio ponderado = {media_pond(m['IEA'], w):.4f} | "
          f"NE_legacy = {media_pond(m['NE_LEGACY'], w):.4f}")
    _t(ctx, "indices", t)
    return ctx


# ============================================================
# 3. Descriptivos
# ============================================================
def seccion_descriptivos(ctx: Contexto) -> Contexto:
    t = time.time()
    exp, base, per = ctx.exp, ctx.base, ctx.per
    m = base[base["MUESTRA_PRINCIPAL"] == 1]
    S = "4.1 Descriptivos"
    exp.tabla(descriptivos.tabla_resumen(m), "resumen_ponderado",
              "Weighted summary statistics (households, main analytic sample)",
              "N, media, desvío, P25, P50, P75, asimetría y curtosis ponderados (PONDIH para ingresos)", S)
    exp.figura(descriptivos.fig_distribuciones(m), "distribucion_indices_2x2",
               "Histograma y KDE ponderados de NE_legacy, IEA, ITE e IEH (w = 0.7)", S)
    for v in ["NE_LEGACY", "IEA", "ITE", "IEH_W070"]:
        exp.figura(descriptivos.fig_distribucion_simple(m, v), f"distribucion_{v.lower()}",
                   f"Distribución ponderada de {v}", S)

    coh = descriptivos.iea_por_cohorte(per, base)
    exp.tabla(coh, "iea_por_cohorte_edad", "Adult education index by age group (weighted)",
              "IEA por tramo de edad: persona (adultos 25+) y hogar (edad media de los adultos 18+)", S)
    for tr, r in coh.iterrows():
        exp.escalar(f"iea_persona_tramo_{tr}", r["IEA fixed norm (person)"])
        exp.escalar(f"iea_cohorte_persona_tramo_{tr}", r["IEA cohort norm (person)"])

    comp = descriptivos.composicion_por_edad(base)
    exp.tabla(comp, "composicion_ne_iea_por_edad_media",
              "Legacy NE and IEA by mean age of household members, with and without children",
              "Descomposición de composición: el gradiente del NE viejo por edad media vs IEA", S)
    exp.figura(descriptivos.fig_composicion(comp), "composicion_ne_vs_iea_por_edad_media",
               "NE_legacy vs IEA por edad media del hogar, con y sin menores de 18", S)
    rc, esc = descriptivos.regresion_composicion(base)
    exp.tabla(rc, "regresion_composicion",
              "WLS regressions of legacy NE and IEA on household composition (HC1 robust SE)",
              "NE_legacy e IEA sobre proporción de menores de 18, de 6 y edad media de los adultos", S)
    exp.escalares(esc)

    dec = descriptivos.por_decil(base)
    exp.tabla(dec, "iea_por_decil_ipcf", "Educational indices by national IPCF decile (PONDIH-weighted)",
              "IEA, NE_legacy y privación por decil de IPCF (PONDIH)", S)
    exp.figura(descriptivos.fig_barras(dec, "Adult education index (IEA)", "IPCF decile (national)"),
               "iea_por_decil_ipcf", "IEA por decil de IPCF", S)
    reg_ = descriptivos.por_region(base)
    exp.tabla(reg_, "iea_por_region", "Educational indices by region (weighted)", "Índices por región", S)
    exp.figura(descriptivos.fig_barras(reg_, "Adult education index (IEA)", "Region"), "iea_por_region",
               "IEA por región", S)
    ag = descriptivos.por_aglomerado(base)
    exp.tabla(ag, "iea_por_aglomerado", "Educational indices by urban agglomerate (weighted)",
              "Índices por aglomerado (código EPH)", S)
    exp.figura(descriptivos.fig_barras(ag, "Adult education index (IEA)", "Agglomerate (EPH code)", True),
               "iea_por_aglomerado", "IEA por aglomerado", S)
    for d, r in dec.iterrows():
        exp.escalar(f"iea_decil_{d}", r["Adult education index (IEA)"])
    for rg, r in reg_.iterrows():
        exp.escalar(f"iea_region_{rg.replace(' ', '_')}", r["Adult education index (IEA)"])

    pp, esc = descriptivos.proporciones_privacion(base, per)
    exp.tabla(pp, "proporciones_privacion", "Educational deprivation: household and person shares (weighted)",
              "PRIV_ADULTA, PRIV_INFANTIL, PE_NUEVA (unión e intersección) a nivel hogar y persona", S)
    exp.escalares(esc)
    _t(ctx, "descriptivos", t)
    return ctx


# ============================================================
# 4. Sensibilidad
# ============================================================
def seccion_sensibilidad(ctx: Contexto) -> Contexto:
    t = time.time()
    exp, base = ctx.exp, ctx.base
    S = "4.2 Sensibilidad de la agregación"
    sp, kd = sensibilidad.correlaciones(base)
    exp.tabla(sp, "correlaciones_spearman_variantes", "Spearman rank correlations between index variants",
              "Spearman entre todas las variantes de agregación y normalización y NE_legacy", S)
    exp.tabla(kd, "correlaciones_kendall_variantes", "Kendall rank correlations between index variants",
              "Kendall tau-b entre variantes", S)
    exp.figura(sensibilidad.fig_heatmap(sp, "Spearman correlation"), "heatmap_spearman_variantes",
               "Mapa de calor de correlaciones de Spearman entre variantes", S)
    princ = "IEA fixed, mean"
    for c in sp.columns:
        if c != princ:
            exp.escalar(f"spearman_principal_vs_{c}", sp.loc[princ, c])
            exp.escalar(f"kendall_principal_vs_{c}", kd.loc[princ, c])
    rc, esc = sensibilidad.reclasificacion(base)
    exp.tabla(rc, "reclasificacion_variantes",
              "Reclassification of educational poverty status relative to the main index (%)",
              "% de hogares que cambian de estado (umbral mediana y absoluto) frente a la variante principal", S)
    exp.escalares(esc)
    rk, medias = sensibilidad.ranking_aglomerados(base)
    exp.tabla(rk, "ranking_aglomerados_estabilidad", "Stability of agglomerate rankings across index variants",
              "Spearman de las medias por aglomerado entre la principal y cada variante", S)
    exp.tabla(medias, "medias_aglomerado_por_variante", "Agglomerate means by index variant",
              "Medias ponderadas por aglomerado para cada variante", S)
    for v, r in rk.iterrows():
        exp.escalar(f"ranking_aglo_spearman_{v}", r.iloc[0])
    ps, esc = sensibilidad.parametros(ctx.ind, ctx.hog, base)
    exp.tabla(ps, "sensibilidad_parametros",
              "Sensitivity to adult age cut-off, tertiary duration and the incomplete-household rule",
              "Edad adulta 30+, terciario 3 años e inclusión de hogares incompletos", S)
    exp.escalares(esc)
    # --- Agregados v2: cortes de cohorte desplazados ---
    cc, esc = sensibilidad.cortes_cohorte(ctx.ind, ctx.hog, base, reg=ctx.reg)
    exp.tabla(cc, "sensibilidad_cortes_cohorte",
              "Sensitivity of the cohort-norm index to shifting all birth-year cut-offs",
              "IEA por cohorte con todos los cortes de nacimiento desplazados -2 a +2 años: media, Spearman, "
              "reclasificación (IEA_COH < 1) y medias por tramo de edad de las personas", S)
    exp.escalares(esc)
    _t(ctx, "sensibilidad", t)
    return ctx


# ============================================================
# 5. Pobreza por ingresos
# ============================================================
def seccion_pobreza_ingresos(ctx: Contexto) -> Contexto:
    t = time.time()
    exp, base, per = ctx.exp, ctx.base, ctx.per
    S = "4.3 Valor agregado frente a la pobreza por ingresos"
    tas = pobreza_ingresos.tasas_oficiales(base, per)
    exp.escalares({k: 100 * v for k, v in tas.items()}, prefijo="pct_",
                  descripcion="Tasas de pobreza/indigencia por ingresos 4T2024 (PONDIH)")
    m = base[(base["MUESTRA_PRINCIPAL"] == 1)]
    filas = []
    for priv in ["PE_NUEVA", "PRIV_ADULTA", "PE_IEA_ABS", "PE_ANIOS_PROM"]:
        cr = pobreza_ingresos.cruce_ponderado(m, priv, "POBRE_ING")
        cr.index = [f"{descriptivos.ETIQUETAS_EN[priv]} = {int(i)}" for i in cr.index]
        cr.columns = [f"Income poor = {int(c)}" for c in cr.columns]
        cr.index.name = "Row (% of all households)"
        exp.tabla(cr, f"cruce_{priv.lower()}_x_pobreza_ingresos",
                  f"{descriptivos.ETIQUETAS_EN[priv]} by income poverty (% of households, PONDIH)",
                  f"Tabla cruzada ponderada {priv} x pobreza por ingresos", S)
        f = pobreza_ingresos.focalizacion(m, priv)
        exp.escalares(f)
        filas.append({"Indicator": descriptivos.ETIQUETAS_EN[priv],
                      "Deprived and not income poor (% of deprived)": f[f"pct_{priv}_no_pobres"],
                      "Income poor not deprived (% of poor)": f[f"pct_pobres_sin_{priv}"],
                      "Deprived and income poor (% of all)": f[f"pct_{priv}_y_pobres_del_total"],
                      "N households": f[f"n_hogares_cruce_{priv}"]})
    exp.tabla(pd.DataFrame(filas).set_index("Indicator"), "focalizacion_privacion_vs_ingresos",
              "Targeting mismatch between educational deprivation and income poverty",
              "% de hogares con privación educativa no pobres por ingresos y % de pobres sin privación", S)
    d = m[m["IPCF"].notna()]
    rho = spearmanr(d["IEA"], d["IPCF"]).statistic
    exp.escalar("spearman_IEA_IPCF", rho, "Correlación de Spearman entre IEA e IPCF (respondentes de ingresos)")
    exp.escalar("spearman_NE_LEGACY_IPCF", spearmanr(d["NE_LEGACY"], d["IPCF"], nan_policy="omit").statistic)
    tasas = pd.DataFrame({"Rate (%)": {k: 100 * v for k, v in tas.items()}})
    tasas.index = ["Poverty, households", "Indigence, households", "Poverty, persons", "Indigence, persons"]
    tasas.index.name = "Income poverty 4T2024 (INDEC method, PONDIH)"
    exp.tabla(tasas, "pobreza_ingresos_tasas", "Income poverty and indigence rates, 4T2024",
              "Pobreza e indigencia por ingresos (ITF vs CBT/CBA regionales por adulto equivalente)", S)
    print(f"Pobreza por ingresos: personas {100 * tas['pobreza_personas']:.1f}% | hogares "
          f"{100 * tas['pobreza_hogares']:.1f}% | Spearman IEA-IPCF = {rho:.3f}")
    _t(ctx, "pobreza_ingresos", t)
    return ctx


# ============================================================
# 5b. Agregados v2: intervalos de confianza por bootstrap de hogares
# ============================================================
def seccion_bootstrap(ctx: Contexto) -> Contexto:
    from . import bootstrap
    t = time.time()
    ctx.reg.seccion(f"BOOTSTRAP DE HOGARES ({config.N_BOOTSTRAP} réplicas, SEED = {config.SEED})")
    tab, esc = bootstrap.bootstrap(ctx.base, ctx.per, reg=ctx.reg)
    ctx.exp.tabla(tab, "intervalos_confianza_bootstrap",
                  f"Approximate 95% confidence intervals (household bootstrap, {config.N_BOOTSTRAP} replicates, "
                  f"percentile method; ignores clustering and stratification)",
                  "IC del 95 % por percentiles y error estándar bootstrap de medias, proporciones, pobreza por "
                  "ingresos, focalización, IEA por tramo de edad y región y Spearman IEA-IPCF",
                  "4.1-4.3 (precisión de las estimaciones)")
    ctx.exp.escalares(esc)
    ctx.info["bootstrap"] = tab
    _t(ctx, "bootstrap", t)
    return ctx


# ============================================================
# 6. Modelos predictivos
# ============================================================
def _exportar_eval(exp, res, nombre, titulo, S, prefijo):
    exp.tabla(res["test"], f"{nombre}_test", f"{titulo}: test-set performance (25% hold-out)",
              f"Métricas de test de {titulo}", S)
    for mod, r in res["test"].iterrows():
        for met, v in r.items():
            exp.escalar(f"{prefijo}_{mod.replace(' ', '')}_test_{met}", v)
    if "cv" in res:
        exp.tabla(res["cv"], f"{nombre}_cv10", f"{titulo}: 10-fold cross-validation (mean and SD)",
                  f"CV de 10 folds (mismos folds para todos los modelos) de {titulo}", S)
        for mod, r in res["cv"].iterrows():
            for met, v in r.items():
                exp.escalar(f"{prefijo}_{mod.replace(' ', '')}_cv_{met.replace(' ', '_')}", v)
    if len(res["hiper"]):
        h = res["hiper"]
        exp.tabla(h.set_index(["Model", "Selected on"]), f"{nombre}_hiperparametros",
                  f"{titulo}: tuned hyperparameters (training split and each outer CV fold)",
                  f"Hiperparámetros elegidos por GridSearchCV (CV interna de {config.N_FOLDS_INTERNOS} folds)", S)
    exp.escalar(f"{prefijo}_n", res["n"])
    exp.escalar(f"{prefijo}_n_train", res["n_train"])
    exp.escalar(f"{prefijo}_n_test", res["n_test"])
    if res.get("prevalencia") is not None:
        exp.escalar(f"{prefijo}_prevalencia", res["prevalencia"])


def seccion_modelos(ctx: Contexto) -> Contexto:
    t0 = time.time()
    exp, base = ctx.exp, ctx.base
    S = "4.4 Modelos predictivos"
    resultados = {}
    tareas = [("reg", "IEA", "Regression of IEA"), ("clf", "PE_NUEVA", "Classification of PE (union)")]
    for tarea, obj, titulo in tareas:
        b = modelos.muestra_modelos(base, obj)
        for con in [True, False]:
            t = time.time()
            spec = "con_ingreso" if con else "sin_ingreso"
            res = modelos.evaluar(b, obj, tarea, con)
            resultados[(obj, spec)] = res
            tit = f"{titulo}, {'with' if con else 'without'} income"
            _exportar_eval(exp, res, f"{tarea}_{obj.lower()}_{spec}", tit, S, f"{tarea}_{obj}_{spec}")
            print(f"  {tit}: {round(time.time() - t)} s")
            if tarea == "clf":
                exp.figura(modelos.fig_roc(res), f"roc_{obj.lower()}_{spec}", f"Curvas ROC ({tit}, test)", S)
                exp.figura(modelos.fig_pr(res), f"pr_{obj.lower()}_{spec}", f"Curvas PR ({tit}, test)", S)

    # --- Aporte del ingreso ---
    filas = []
    for obj, met in [("IEA", "R2 mean"), ("PE_NUEVA", "AUC mean"), ("PE_NUEVA", "Accuracy mean")]:
        a, s = resultados[(obj, "con_ingreso")]["cv"][met], resultados[(obj, "sin_ingreso")]["cv"][met]
        for mod in a.index:
            filas.append({"Target": obj, "Metric (10-fold CV)": met.replace(" mean", ""), "Model": mod,
                          "With income": a[mod], "Without income": s[mod], "Difference": a[mod] - s[mod]})
            exp.escalar(f"aporte_ingreso_{obj}_{mod.replace(' ', '')}_{met.split()[0]}", a[mod] - s[mod])
    exp.tabla(pd.DataFrame(filas).set_index(["Target", "Metric (10-fold CV)", "Model"]), "aporte_ingreso",
              "Predictive contribution of income (with vs without log IPCF, same sample)",
              "Diferencia de desempeño CV entre las especificaciones con y sin ingreso", S)

    # --- Robustez: umbral de mediana sobre IEA ---
    b = modelos.muestra_modelos(base, "PE_IEA_MEDIANA")
    res = modelos.evaluar(b, "PE_IEA_MEDIANA", "clf", True, nombres=["Logit", "XGBoost"])
    nota = " (median = 1: identical to IEA < 1)" if np.isclose(ctx.info["umbral_mediana_iea"], 1) else ""
    _exportar_eval(exp, res, "clf_pe_iea_mediana_con_ingreso", f"Classification IEA < median{nota}", S,
                   "clf_PE_IEA_MEDIANA_con_ingreso")

    # --- statsmodels: OLS y Logit (HC1) ---
    for con in [True, False]:
        spec = "con_ingreso" if con else "sin_ingreso"
        b = modelos.muestra_modelos(base, "IEA")
        t, info = modelos.ols_hc1(b, "IEA", con)
        exp.tabla(t, f"ols_iea_{spec}", f"OLS of IEA, {'with' if con else 'without'} income (HC1 robust SE)",
                  "Coeficientes MCO con errores robustos HC1, p-values e IC 95%", S)
        exp.escalares(info, prefijo=f"ols_iea_{spec}_")
        b = modelos.muestra_modelos(base, "PE_NUEVA")
        t, me, info = modelos.logit_hc1(b, "PE_NUEVA", con)
        exp.tabla(t, f"logit_pe_nueva_{spec}_odds_ratios_por_desvio",
                  f"Logit of PE (union), {'with' if con else 'without'} income: odds ratios per SD "
                  f"(standardized continuous predictors, HC1)", "Coeficientes estandarizados, OR por desvío estándar", S)
        exp.tabla(me, f"logit_pe_nueva_{spec}_efectos_marginales",
                  f"Logit of PE (union), {'with' if con else 'without'} income: average marginal effects "
                  f"(original units)", "Efectos marginales promedio (AME) en unidades originales", S)
        exp.escalares(info, prefijo=f"logit_pe_nueva_{spec}_")
        for v, r in t.iterrows():
            exp.escalar(f"logit_{spec}_OR_{v}", r["Odds ratio per SD"])
        for v, r in me.iterrows():
            exp.escalar(f"logit_{spec}_AME_{v}", r["AME (dy/dx)"])

    # --- SHAP ---
    for obj, tarea in [("IEA", "reg"), ("PE_NUEVA", "clf")]:
        imp, figs = modelos.shap_xgb(resultados[(obj, "con_ingreso")], f"shap_{tarea}_{obj.lower()}")
        exp.tabla(imp, f"shap_{tarea}_{obj.lower()}_importancia",
                  f"Mean absolute SHAP values, XGBoost ({'IEA regression' if tarea == 'reg' else 'PE classification'}, "
                  f"with income, test set)", "Media de |SHAP| de todas las variables", S)
        for i, (v, r) in enumerate(imp.iterrows(), start=1):
            exp.escalar(f"shap_{tarea}_{obj}_rank{i:02d}_{v}", r.iloc[0])
        for nombre, fig in figs.items():
            exp.figura(fig, nombre, "SHAP (beeswarm o dependencia de las 3 variables principales)", S)

    # --- Robustez: pesos, ANALFABET, muestra completa sin ingreso, umbrales ---
    rob = []
    for obj, tarea, noms in [("IEA", "reg", ["Ridge", "LASSO", "Elastic Net", "Random Forest", "SVR", "XGBoost"]),
                             ("PE_NUEVA", "clf", ["Logit", "Random Forest", "SVM", "XGBoost"])]:
        b = modelos.muestra_modelos(base, obj)
        r = modelos.evaluar(b, obj, tarea, True, nombres=noms, cv=False, pesos=True)
        for mod, f in r["test"].iterrows():
            rob.append({"Robustness": "sample_weight = PONDERA", "Target": obj, "Model": mod, **f})
        r = modelos.evaluar(b, obj, tarea, True, extra=["ANALFABET"], nombres=["XGBoost"], cv=False)
        for mod, f in r["test"].iterrows():
            rob.append({"Robustness": "+ ANALFABET", "Target": obj, "Model": mod, **f})
        bf = modelos.muestra_modelos(base, obj, solo_respondentes=False)
        r = modelos.evaluar(bf, obj, tarea, False, nombres=["XGBoost"], cv=False)
        for mod, f in r["test"].iterrows():
            rob.append({"Robustness": f"Without income, full sample (N = {r['n']})", "Target": obj, "Model": mod, **f})
    robdf = pd.DataFrame(rob).set_index(["Robustness", "Target", "Model"])
    exp.tabla(robdf, "robustez_modelos", "Robustness of predictive models (test set)",
              "Pesos muestrales, ANALFABET y muestra completa sin ingreso", S)
    for (rb, obj, mod), f in robdf.iterrows():
        for met, v in f.dropna().items():
            exp.escalar(f"robustez_{rb.split(' (')[0].replace(' ', '_').replace('=', '').replace('+', 'mas')}_{obj}_{mod.replace(' ', '')}_{met}", v)
    b = modelos.muestra_modelos(base, "IEA")
    t, info = modelos.ols_hc1(b, "IEA", True, extra=["ANALFABET"])
    exp.tabla(t, "ols_iea_con_ingreso_mas_analfabet", "OLS of IEA with income + ANALFABET (HC1)",
              "Robustez: ANALFABET (10+) en la especificación con ingreso", S)
    b = modelos.muestra_modelos(base, "PE_NUEVA")
    t, me, info = modelos.logit_hc1(b, "PE_NUEVA", True, extra=["ANALFABET"])
    exp.tabla(t, "logit_pe_nueva_con_ingreso_mas_analfabet_odds_ratios_por_desvio",
              "Logit of PE (union) with income + ANALFABET: odds ratios per SD (HC1)",
              "Robustez: ANALFABET en el Logit", S)
    ru = modelos.robustez_umbral(modelos.muestra_modelos(base, "IEA"))
    exp.tabla(ru, "robustez_umbral_iea", "Classification of IEA < threshold: robustness to the threshold (test set)",
              f"Logit y XGBoost para la grilla de umbrales {config.GRILLA_UMBRALES_IEA}", S)
    for (tau, mod), f in ru.iterrows():
        exp.escalar(f"umbral_{tau:.2f}_{mod}_AUC", f["AUC"])
        exp.escalar(f"umbral_{tau:.2f}_prevalencia", f["Prevalence"])
    ctx.info["modelos"] = resultados
    _t(ctx, "modelos", t0)
    return ctx


# ============================================================
# 6b. Agregados v2: focalización y calibración (PE_NUEVA, test set)
# ============================================================
def seccion_focalizacion(ctx: Contexto) -> Contexto:
    """Usa los clasificadores ya entrenados en seccion_modelos (no reentrena)."""
    from . import focalizacion as F
    t = time.time()
    exp = ctx.exp
    S = "4.4 Modelos predictivos (focalización y calibración)"
    b = modelos.muestra_modelos(ctx.base, "PE_NUEVA")
    salidas, prev, calib, bins, reglas = {}, [], [], [], {}
    for spec, titulo in [("con_ingreso", "With income"), ("sin_ingreso", "Without income")]:
        res = ctx.info["modelos"][("PE_NUEVA", spec)]
        ipcf = b.loc[res["X_test"].index, "IPCF"].to_numpy()
        ctx.reg.afirmar(bool(np.isfinite(ipcf).all()), f"Focalización ({spec}): IPCF disponible en todo el test")
        s = F.evaluar_focalizacion(res, ipcf)
        salidas[titulo] = s
        cob = s["cobertura"]
        exp.tabla(cob, f"focalizacion_cobertura_{spec}",
                  f"Targeting by coverage, PE (union), {titulo.lower()} (test set, households ranked by predicted risk)",
                  "Recall, precisión y lift al cubrir el 10-40 % de hogares de mayor riesgo; incluye la regla de "
                  "focalizar por menor IPCF", S)
        for (mod, c), r in cob.iterrows():
            k = int(round(100 * c))
            if mod == F.REGLA_IPCF:
                reglas.setdefault(k, []).append((r["Recall"], r["Precision"], r["Lift"]))
                continue
            for met in ["Recall", "Precision", "Lift"]:
                exp.escalar(f"focal_{spec}_{mod.replace(' ', '')}_cob{k}_{met.lower()}", r[met])
        p = s["prevalencia"].assign(Specification=titulo).reset_index().set_index(["Specification", "Model"])
        prev.append(p)
        for mod, r in s["prevalencia"].iterrows():
            nombre = "regla_ipcf" if mod == F.REGLA_IPCF else mod.replace(" ", "")
            for met in ["Precision", "Recall", "F1"]:
                exp.escalar(f"umbral_prev_{spec}_{nombre}_{met.lower()}", r[met])
        c = s["calibracion"].assign(Specification=titulo).reset_index().set_index(["Specification", "Model"])
        calib.append(c)
        for mod, r in s["calibracion"].iterrows():
            exp.escalar(f"calib_{spec}_{mod.replace(' ', '')}_pendiente", r["Calibration slope"])
            exp.escalar(f"calib_{spec}_{mod.replace(' ', '')}_intercepto", r["Calibration intercept"])
        for mod, tb in s["bins"].items():
            bins.append(tb.assign(Specification=titulo, Model=mod).reset_index()
                        .set_index(["Specification", "Model", tb.index.name]))
    # La regla de IPCF no depende de la especificación (mismo test set): se exporta una vez
    for k, v in reglas.items():
        ctx.reg.afirmar(len(set(v)) == 1, f"Regla IPCF, cobertura {k} %: idéntica con y sin ingreso (mismo test)")
        for met, x in zip(["recall", "precision", "lift"], v[0]):
            exp.escalar(f"focal_regla_ipcf_cob{k}_{met}", x)
    exp.tabla(pd.concat(prev), "umbral_prevalencia",
              "Classification at the prevalence-matching threshold (flag as many households as are deprived)",
              "Precisión, recall y F1 de cada modelo cuando se marca al k % = prevalencia (por construcción "
              "precisión = recall = F1)", S)
    exp.tabla(pd.concat(calib), "calibracion",
              "Calibration of predicted probabilities, PE (union) (test set)",
              "Pendiente e intercepto de calibración (logística de y sobre logit(p); intercepto con offset)", S)
    exp.tabla(pd.concat(bins), "calibracion_bins", "Calibration curves: decile bins of predicted probability",
              "Curva de calibración: probabilidad media predicha y tasa observada por decil", S)
    exp.figura(F.fig_focalizacion(salidas), "curva_focalizacion_pe_nueva",
               "Recall vs cobertura (modelos y regla de menor IPCF, con y sin ingreso)", S)
    exp.figura(F.fig_calibracion(salidas), "calibracion_pe_nueva",
               "Curvas de calibración de Logit, RF y XGBoost, con y sin ingreso", S)
    ctx.info["focalizacion"] = salidas
    for titulo, s in salidas.items():
        r = s["cobertura"].loc[("XGBoost", 0.25), "Recall"]
        print(f"  {titulo}: recall XGBoost al 25 % de cobertura = {r:.3f}")
    print(f"  Regla IPCF: recall al 25 % = {reglas[25][0][0]:.3f}")
    _t(ctx, "focalizacion", t)
    return ctx


# ============================================================
# 7. Panel rotativo (opcional)
# ============================================================
def seccion_panel(ctx: Contexto) -> Contexto:
    if not config.RUN_PANEL:
        print("RUN_PANEL = False: se omite.")
        return ctx
    from . import panel
    t = time.time()
    tab, esc = panel.estabilidad(ctx.base, ctx.per, {"3T2024": (2024, 3), "1T2025": (2025, 1)})
    ctx.exp.tabla(tab, "panel_estabilidad", "Test-retest stability of IEA and PE across rotating-panel quarters",
                  "Estabilidad de IEA y PE_NUEVA en hogares que repiten (mismos adultos verificados)",
                  "4.5 Validación con el panel rotativo")
    ctx.exp.escalares(esc)
    _t(ctx, "panel", t)
    return ctx


# ============================================================
# 8. Serie 2004-2024 (opcional)
# ============================================================
def seccion_serie(ctx: Contexto) -> Contexto:
    if not config.RUN_SERIE:
        print("RUN_SERIE = False: se omite.")
        return ctx
    from . import serie
    t = time.time()
    S = "4.6 Serie 2004-2024"
    q, anual = serie.construir_serie()
    ctx.exp.tabla(q, "serie_trimestral", "Quarterly weighted means of educational indices, 2004-2024",
                  "Medias ponderadas por trimestre, con trimestres faltantes y período con reservas del INDEC", S)
    ctx.exp.tabla(anual, "serie_anual", "Annual means of educational indices, 2004-2024",
                  "Promedio anual de los trimestres disponibles; nota del INDEC 2007-2015", S)
    a0, a1 = int(anual.index.min()), int(anual.index.max())
    var = serie.variaciones(anual, a0, a1)
    ctx.exp.tabla(var, "serie_variaciones", f"Change in educational indices, {a0}-{a1}",
                  "Variación total y anual en puntos y en % (fórmulas en serie.py)", S)
    var16 = serie.variaciones(anual, 2016, a1)
    ctx.exp.tabla(var16, "serie_variaciones_2016", f"Change in educational indices, 2016-{a1} (post-caution period)",
                  "Variaciones desde 2016 (fuera del período con reservas)", S)
    ctx.exp.figura(serie.fig_serie(anual), "serie_indices_2004_2024", "Serie anual de IEA y NE_legacy", S)
    for (ix, r) in var.iterrows():
        for k, v in r.items():
            ctx.exp.escalar(f"serie_{a0}_{a1}_{ix.replace(' ', '_')}_{k.replace(' ', '_')}", v)
    for (ix, r) in var16.iterrows():
        for k, v in r.items():
            ctx.exp.escalar(f"serie_2016_{a1}_{ix.replace(' ', '_')}_{k.replace(' ', '_')}", v)
    ctx.exp.escalar("serie_trimestres_faltantes", int(q["missing"].sum()))
    ctx.exp.escalar("serie_nota_indec", config.NOTA_RESERVAS)
    _t(ctx, "serie", t)
    return ctx


# ============================================================
# 9. Tests y exportación final
# ============================================================
def seccion_tests(ctx: Contexto) -> Contexto:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(config.RAIZ / "tests")],
                       capture_output=True, text=True, cwd=config.RAIZ)
    ctx.reg.seccion("RESULTADO DE PYTEST")
    for linea in r.stdout.strip().splitlines()[-15:]:
        ctx.reg.nota(linea)
    ctx.reg.afirmar(r.returncode == 0, "pytest sin fallas")
    print(r.stdout.strip().splitlines()[-1])
    return ctx


# Escalares que pueden cambiar entre corridas sin que cambie ningún resultado
CLAVES_VARIABLES = {"tiempo_total_segundos"}


def comparar_version_anterior(ctx: Contexto, ruta=None) -> dict:
    """
    Compara los escalares actuales con el resultados_clave.json de la versión anterior
    (scripts/legacy/resultados_clave_20261217.json). Anota en validaciones.txt cada
    diferencia y las claves nuevas; afirma que no hay diferencias inesperadas.
    """
    import json
    from .reportes import _num
    ruta = ruta or (config.RAIZ / "scripts" / "legacy" / "resultados_clave_20261217.json")
    reg = ctx.reg
    reg.seccion("AGREGADOS V2: ESCALARES DE LA VERSIÓN ANTERIOR (resultados_clave_20261217.json)")
    if not ruta.exists():
        reg.nota(f"No se encontró {ruta}: se omite la comparación.")
        return {}
    viejo = json.loads(ruta.read_text(encoding="utf-8"))
    nuevo = {k: _num(v) for k, v in ctx.exp.claves.items()}
    faltan = sorted(k for k in viejo if k not in nuevo)
    difieren = sorted(k for k in viejo if k in nuevo and viejo[k] != nuevo[k] and k not in CLAVES_VARIABLES)
    nuevas = sorted(k for k in nuevo if k not in viejo)
    reg.nota(f"Claves en la versión anterior: {len(viejo)}; iguales: {len(viejo) - len(faltan) - len(difieren)}; "
             f"con distinto valor: {len(difieren)}; ausentes ahora: {len(faltan)}; "
             f"excluidas por variar entre corridas: {sorted(CLAVES_VARIABLES)}.")
    for k in difieren:
        reg.nota(f"  DIFERENCIA {k}: anterior {viejo[k]} -> actual {nuevo[k]}")
    for k in faltan:
        reg.nota(f"  AUSENTE {k} (anterior {viejo[k]})")
    reg.nota(f"Claves nuevas (agregados v2): {len(nuevas)}")
    reg.afirmar(not difieren and not faltan,
                "Todos los escalares de la versión anterior se mantienen idénticos (4 decimales)")
    return {"difieren": difieren, "faltan": faltan, "nuevas": nuevas}


def seccion_exportar(ctx: Contexto):
    exp, base, per = ctx.exp, ctx.base, ctx.per
    exp.escalar("tiempo_total_segundos", time.time() - ctx.t0)
    try:
        ctx.info["comparacion_anterior"] = comparar_version_anterior(ctx)
    except Exception as e:        # se anota y se sigue: el ZIP se genera igual para poder revisar
        ctx.reg.nota(f"FALLA en la comparación con la versión anterior: {e}")
        print("ATENCIÓN:", e)
    cols_per = [c for c in per.columns if c not in ("ITF", "IPCF")]
    exp.datos(base, "base_hogar_final", "Una fila por hogar (CODUSU + NRO_HOGAR) con todos los índices, "
                                        "flags, predictores y pobreza por ingresos", "Datos")
    exp.datos(per[cols_per], "base_persona_final", "Una fila por persona con años, IEA, ITE e IEAE individuales "
                                                   "y flags", "Datos")
    dic =manifiesto.diccionario(base, per)
    ruta = exp.dir / "diccionario_variables.csv"
    dic.to_csv(ruta, index=False, encoding="utf-8")
    exp._registrar(ruta, "Variable, definición, fuente EPH y construcción", "Datos")
    exp.texto(ctx.reg.texto(), "validaciones.txt", "N por paso de filtrado, claves, casos especiales, "
                                                   "tabla ANIOS_ESC x NIVEL_ED, rangos y pytest", "Validaciones")
    exp.escribir_config({"tiempos_por_seccion_segundos": ctx.tiempos})
    exp.escribir_json()
    manifiesto.escribir_leeme(exp, ctx)
    ruta_zip = exp.comprimir()
    print(f"ZIP de resultados: {ruta_zip}")
    return ruta_zip
