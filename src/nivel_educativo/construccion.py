# ============================================================
# Construcción de las bases persona y hogar con todos los índices
# ============================================================
"""
`construir_bases` es el núcleo del pipeline: recibe las bases EPH crudas y
un juego de parámetros y devuelve la base persona y la base hogar con
todos los índices (viejo corregido y nuevos), flags y predictores.
Los análisis de sensibilidad la llaman con parámetros alternativos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import agregacion, config, escolaridad, limpieza, privacion
from .config import Parametros
from .validacion import Registro

K = config.CLAVE_HOGAR

# Rangos esperados de ANIOS_ESC según NIVEL_ED (para detectar mapeos absurdos)
RANGO_ESPERADO_NIVEL_ED = {
    1: (0, 6, "Primario incompleto (incl. especial)"),
    2: (7, 8, "Primario completo"),
    3: (7, 11, "Secundario incompleto"),
    4: (12, 12, "Secundario completo"),
    5: (12, 16, "Superior universitario incompleto"),
    6: (14, 18, "Superior universitario completo"),
    7: (0, 0, "Sin instrucción"),
}


def construir_persona(ind: pd.DataFrame, p: Parametros) -> pd.DataFrame:
    esc = escolaridad.anios_escolaridad(ind, p)
    iea = escolaridad.iea_individual(ind, esc["ANIOS_ESC"], p)
    ite = escolaridad.trayectoria_infantil(ind, esc, p)
    leg = escolaridad.ieae_legacy(ind, esc["ANIOS_ESC"])
    per = pd.concat([ind, esc, iea, ite, leg], axis=1)
    per["ES_ADULTO"] = (per["CH06"] >= p.edad_adulto).astype(int)
    return per


def construir_bases(ind_raw: pd.DataFrame, hog_raw: pd.DataFrame,
                    p: Parametros = config.PARAMETROS, reg: Registro | None = None,
                    ya_preparadas: bool = False):
    """
    Devuelve (base_hogar, base_persona, info). `info` trae umbrales y conteos.
    Con `reg` se registran validaciones y conteos; sin `reg` (sensibilidad) es silencioso.
    """
    silencio = reg is None
    reg = reg or Registro()
    if ya_preparadas:
        ind, hog = ind_raw, hog_raw
    else:
        ind = limpieza.preparar_individual(ind_raw, None if silencio else reg)
        hog = limpieza.preparar_hogar(hog_raw, None if silencio else reg)
        if not silencio:
            limpieza.validar_consistencia(ind, hog, reg)

    per = construir_persona(ind, p)

    # ------------------------------------------------------------
    # Agregaciones al hogar
    # ------------------------------------------------------------
    eps = p.eps_geometrica
    a_fija = agregacion.agregar_adultos(per, "IEA_FIJA_IND", "IEA_FIJA", p.edad_adulto, eps, p.excluir_incompletos)
    a_coh = agregacion.agregar_adultos(per, "IEA_COHORTE_IND", "IEA_COH", p.edad_adulto, eps, p.excluir_incompletos)
    a_anios = agregacion.agregar_adultos(per, "ANIOS_ESC", "ANIOS_AD", p.edad_adulto, eps, p.excluir_incompletos)
    a_coh = a_coh.drop(columns=["N_ADULTOS", "N_ADULTOS_VALIDOS", "ADULTOS_INCOMPLETO"])
    a_anios = a_anios[["ANIOS_AD_MEDIA", "ANIOS_AD_MAX", "ANIOS_AD_MIN"]]
    ninos = agregacion.agregar_ninos(per, p.excluir_incompletos)
    priv = agregacion.privacion_adulta(per, p.edad_adulto, p.excluir_incompletos)
    leg = agregacion.agregar_legacy(per, p.excluir_incompletos)
    dem = agregacion.variables_hogar(per, hog)

    base = hog.set_index(K)
    for parte in [a_fija, a_coh, a_anios, ninos, priv, leg, dem]:
        base = base.join(parte, how="left")
    base = base.reset_index()
    for c in ["N_ADULTOS", "N_ADULTOS_VALIDOS", "N_NINOS", "N_NINOS_VALIDOS", "N_LEG", "N_LEG_VALIDOS"]:
        base[c] = base[c].fillna(0).astype(int)
    for c in ["ADULTOS_INCOMPLETO", "NINOS_INCOMPLETO", "LEG_INCOMPLETO"]:
        base[c] = base[c].fillna(0).astype(int)

    # Variante principal del componente adulto
    base["IEA"] = base["IEA_FIJA_MEDIA"]
    base["SIN_ADULTOS"] = (base["N_ADULTOS"] == 0).astype(int)
    base["SIN_NINOS"] = (base["N_NINOS"] == 0).astype(int)
    base["n_miembros_validos"] = base["N_LEG_VALIDOS"]

    # ------------------------------------------------------------
    # Compuesto y pobreza educativa
    # ------------------------------------------------------------
    privacion.indice_compuesto(base, p)
    # Muestra analítica principal: hay adultos, componentes completos
    base["MUESTRA_PRINCIPAL"] = (
        base["IEA"].notna()
        & base["PRIV_ADULTA"].notna()
        & ((base["N_NINOS"] == 0) | base["ITE"].notna())
    ).astype(int)
    umbrales = privacion.pobreza_educativa(base, p, mascara_muestra=base["MUESTRA_PRINCIPAL"] == 1)
    base["IDHOGAR"] = base["CODUSU"].astype(str) + "_" + base["NRO_HOGAR"].astype(int).astype(str)

    # ------------------------------------------------------------
    # Validaciones
    # ------------------------------------------------------------
    reg.afirmar_clave_unica(base, K, "base hogar final")
    for c in ["IEA", "IEA_FIJA_MEDIANA", "IEA_FIJA_GEOM", "IEA_FIJA_MAX", "IEA_FIJA_MIN",
              "IEA_FIJA_JEFECONY", "IEA_FIJA_OCDE", "IEA_COH_MEDIA", "IEA_COH_MEDIANA", "IEA_COH_GEOM",
              "IEA_COH_MAX", "IEA_COH_MIN", "IEA_COH_JEFECONY", "IEA_COH_OCDE", "ITE", "ITE_CONT",
              "NE_LEGACY"] + [c for c in base.columns if c.startswith("IEH_W")]:
        reg.afirmar_rango(base[c], c) if not silencio else _rango_silencioso(base[c], c)
    for c in ["IEA_FIJA_IND", "IEA_COHORTE_IND", "ITE_BIN_IND", "ITE_CONT_IND", "IEAE"]:
        reg.afirmar_rango(per[c], f"{c} (persona)") if not silencio else _rango_silencioso(per[c], c)

    info = dict(umbrales)
    if not silencio:
        _registrar_conteos(per, base, p, reg)
    return base, per, info


def _rango_silencioso(s: pd.Series, nombre: str):
    s = s.dropna()
    if len(s) and ((s < -1e-12).any() or (s > 1 + 1e-12).any()):
        from .validacion import ValidacionError
        raise ValidacionError(f"{nombre} fuera de [0, 1]")


def _registrar_conteos(per: pd.DataFrame, base: pd.DataFrame, p: Parametros, reg: Registro):
    reg.seccion("CASOS ESPECIALES Y COMBINACIONES INCONSISTENTES (personas)")
    for f, txt in [
        ("FLAG_CH14_98", "CH14 = 98 (educación especial) -> NaN"),
        ("FLAG_CH14_99", "CH14 = 99 (Ns./Nr.) -> NaN"),
        ("FLAG_CH12_ESPECIAL", "CH12 = 9 (educación especial) -> NaN (antes recibía 23, el máximo)"),
        ("FLAG_CH12_NSNR", "CH12 = 99 (Ns./Nr.) -> NaN"),
        ("FLAG_CH13_NSNR", "No asiste y CH13 Ns./Nr. -> NaN"),
        ("FLAG_CH10_NSNR", "CH10 Ns./Nr. -> NaN"),
        ("FLAG_INCONSISTENTE", "Combinación inconsistente CH10/CH12/CH13/CH14 -> NaN"),
        ("FLAG_CH14_EXCEDE_DURACION", "Nivel incompleto con CH14 >= duración teórica (se acota a duración - 1)"),
        ("FLAG_FINALIZO_Y_ASISTE", "Asiste, CH14 vacío y CH13 = 1 (años al final del nivel)"),
        ("FLAG_ESC_FALTANTE", "Personas con ANIOS_ESC faltante (total)"),
        ("FLAG_IEAE_TOPE", "Personas con EDA_ESC > EDA_ESP en el índice viejo (tope en 1)"),
    ]:
        reg.conteo(f.lower(), int(per[f].sum()), txt)
    adultos = per["CH06"] >= p.edad_adulto
    reg.conteo("adultos_escolaridad_faltante", int((adultos & per["ANIOS_ESC"].isna()).sum()),
               f"Adultos ({p.edad_adulto}+) con ANIOS_ESC faltante")
    ninos = per["ES_NINO"] == 1
    reg.conteo("ninos_ite_faltante", int((ninos & per["ITE_BIN_IND"].isna()).sum()),
               f"Chicos ({p.edad_nino_min}-{p.edad_nino_max}) con ITE faltante")

    # --- Tabla cruzada ANIOS_ESC x NIVEL_ED ---
    reg.seccion("CONSISTENCIA ANIOS_ESC vs NIVEL_ED (personas de 18+ con dato)")
    d = per[(per["CH06"] >= 18) & per["ANIOS_ESC"].notna()]
    tab = pd.crosstab(d["ANIOS_ESC"].astype(int), d["NIVEL_ED"].astype(int))
    reg.tabla(tab, "filas: ANIOS_ESC; columnas: NIVEL_ED (1 prim. inc., 2 prim. comp., 3 sec. inc., "
                   "4 sec. comp., 5 sup. inc., 6 sup. comp., 7 sin instr.)")
    fuera_tot = 0
    for cod, (lo, hi, nom) in RANGO_ESPERADO_NIVEL_ED.items():
        sub = d[d["NIVEL_ED"] == cod]["ANIOS_ESC"]
        fuera = int(((sub < lo) | (sub > hi)).sum())
        fuera_tot += fuera
        reg.nota(f"  NIVEL_ED={cod} ({nom}): n={len(sub)}, fuera del rango esperado [{lo}, {hi}] = {fuera}"
                 f" ({100 * fuera / max(len(sub), 1):.2f}%)")
    reg.conteo("personas_anios_fuera_rango_nivel_ed", fuera_tot,
               "Total de personas 18+ con ANIOS_ESC fuera del rango esperado para su NIVEL_ED")

    # --- Hogares ---
    reg.seccion("HOGARES: COMPONENTES Y MUESTRA ANALÍTICA")
    n = len(base)
    reg.paso_filtrado("hogares con registros individuales", n, len(per), "punto de partida")
    sa = int(base["SIN_ADULTOS"].sum())
    reg.conteo("hogares_sin_adultos", sa,
               f"Hogares sin adultos de {p.edad_adulto}+ (IEA = NaN; quedan fuera de la muestra analítica)")
    reg.conteo("hogares_sin_ninos", int(base["SIN_NINOS"].sum()),
               "Hogares sin chicos de 6-17 (sin componente infantil; IEH = IEA)")
    ia = int(((base["SIN_ADULTOS"] == 0) & (base["ADULTOS_INCOMPLETO"] == 1)).sum())
    reg.conteo("hogares_adultos_incompletos", ia,
               "Hogares con algún adulto sin dato educativo (excluidos en la especificación principal)")
    ini = int(((base["N_NINOS"] > 0) & (base["NINOS_INCOMPLETO"] == 1)).sum())
    reg.conteo("hogares_ninos_incompletos", ini,
               "Hogares con algún chico sin dato de trayectoria (excluidos en la especificación principal)")
    if "N_JEFES" in base.columns:
        reg.conteo("hogares_sin_un_unico_jefe", int((base["N_JEFES"] != 1).sum()),
                   "Hogares con 0 o más de un CH03 = 1 (variables del jefe = NaN)")
    reg.conteo("hogares_legacy_incompletos", int(base["LEG_INCOMPLETO"].sum()),
               "Hogares con algún miembro de 2+ años sin dato (NE_legacy, excluidos en la principal)")
    mp = int(base["MUESTRA_PRINCIPAL"].sum())
    reg.paso_filtrado("muestra analítica principal", mp,
                      int(per.merge(base.loc[base["MUESTRA_PRINCIPAL"] == 1, K], on=K).shape[0]),
                      f"pierde {n - mp} hogares: sin adultos {p.edad_adulto}+ o con datos educativos incompletos")
    reg.conteo("hogares_muestra_principal", mp, "Hogares en la muestra analítica principal")
