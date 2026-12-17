# ============================================================
# Escolaridad por persona: años (ANIOS_ESC), IEA, ITE y IEAE legacy
# ============================================================
"""
ANIOS_ESC cuenta años de educación formal desde 1.er grado (el jardín no
suma). Reglas (CH10 asistencia, CH12 nivel, CH13 finalizó, CH14 último año
aprobado):

* Nunca asistió (CH10 = 3) o menor de 2 años (CH10 = 0): 0 años.
* Asiste o no completó el nivel: inicio del nivel + min(CH14, duración - 1)
  (quien no completó un nivel no acumula sus años completos).
* Completó el nivel (CH13 = 1, no asiste): inicio + duración del nivel.
* CH14 = 98 (educación especial), CH14 = 99 (Ns./Nr.), CH12 = 9 (educación
  especial), CH12 = 99, CH13 Ns./Nr. y combinaciones inconsistentes: NaN con flag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .config import Parametros

NIVELES_SUPERIORES = ("terciario", "universitario", "posgrado")


# ============================================================
# Años de escolaridad por persona
# ============================================================
def anios_escolaridad(ind: pd.DataFrame, p: Parametros = config.PARAMETROS) -> pd.DataFrame:
    """Devuelve ANIOS_ESC, GRADO_CURSA, SEC_COMPLETA, PRIM_COMPLETA y flags por persona."""
    ch10 = ind["CH10"].astype(float)
    ch12 = ind["CH12"].astype(float)
    ch13 = ind["CH13"].astype(float)
    ch14 = ind["CH14"].astype(float)

    nivel = ch12.map(config.NIVELES_CH12)
    inicio = nivel.map(p.inicios()).astype(float)
    dur = nivel.map(p.duraciones()).astype(float)

    asiste = ch10 == 1
    estudio = ch10.isin([1, 2])
    nunca = ch10 == 3
    menor2 = ch10 == 0
    nsnr_ch10 = ~(estudio | nunca | menor2)

    especial = estudio & (ch12 == config.CH12_ESPECIAL)
    nivel_valido = estudio & ch12.between(1, 8)
    nsnr_ch12 = estudio & (ch12 == 99)
    nivel_invalido = estudio & ~nivel_valido & ~especial & ~nsnr_ch12   # p. ej. CH12 = 0 con CH10 = 1/2

    f98 = ch14 == config.CH14_ESPECIAL
    f99 = ch14 == config.CH14_NSNR
    ch14_ok = ch14.between(0, 9)
    jardin = nivel == "jardin"

    # --- Rutas de cálculo ---
    ruta_fin = nivel_valido & (ch13 == 1) & (~asiste | ch14.isna())
    ruta_parcial = nivel_valido & ~ruta_fin & (asiste | (ch13 == 2))
    nsnr_ch13 = nivel_valido & ~ruta_fin & ~ruta_parcial      # no asiste y CH13 Ns./Nr.

    anios = pd.Series(np.nan, index=ind.index)
    anios[nunca | menor2] = 0.0
    anios[ruta_fin] = (inicio + dur)[ruta_fin]
    parcial_ok = ruta_parcial & ch14_ok
    tope = dur - 1                                            # nivel incompleto: a lo sumo duración - 1
    anios[parcial_ok] = (inicio + np.minimum(ch14, tope))[parcial_ok]
    anios[(ruta_fin | ruta_parcial) & jardin] = 0.0           # el jardín no suma años

    inconsistente_ch14 = ruta_parcial & ~ch14_ok & ~f98 & ~f99 & ~jardin
    excede = parcial_ok & ~jardin & (ch14 > tope)

    # --- Grado que cursa (solo asistentes) ---
    grado = pd.Series(np.nan, index=ind.index)
    g_ok = asiste & parcial_ok
    grado[g_ok] = (inicio + np.minimum(ch14, tope) + 1)[g_ok]
    grado[asiste & (ruta_fin | ruta_parcial) & jardin] = 0.0
    grado[asiste & ruta_fin & ~jardin] = (inicio + dur)[asiste & ruta_fin & ~jardin]

    # --- Hitos (definidos por nivel, no por años) ---
    determinado = nunca | menor2 | ruta_fin | ruta_parcial
    sec = (nivel.isin(["secundario", "polimodal"]) & ruta_fin) | (nivel_valido & nivel.isin(NIVELES_SUPERIORES))
    prim = (
        (nivel.eq("primario") & ruta_fin)
        | (nivel_valido & nivel.isin(["secundario", "polimodal"] + list(NIVELES_SUPERIORES)))
        | (nivel.eq("egb") & (ruta_fin | (ruta_parcial & ch14_ok & (ch14 >= p.dur_primario))))
    )
    prim_det = determinado & ~(nivel.eq("egb") & ruta_parcial & ~ch14_ok)

    out = pd.DataFrame(index=ind.index)
    out["ANIOS_ESC"] = anios
    out["GRADO_CURSA"] = grado
    out["SEC_COMPLETA"] = sec.astype(float).where(determinado)
    out["PRIM_COMPLETA"] = prim.astype(float).where(prim_det)
    out["FLAG_CH14_98"] = (f98 & estudio).astype(int)
    out["FLAG_CH14_99"] = (f99 & estudio).astype(int)
    out["FLAG_CH12_ESPECIAL"] = especial.astype(int)
    out["FLAG_CH12_NSNR"] = nsnr_ch12.astype(int)
    out["FLAG_CH13_NSNR"] = nsnr_ch13.astype(int)
    out["FLAG_CH10_NSNR"] = nsnr_ch10.astype(int)
    out["FLAG_INCONSISTENTE"] = (inconsistente_ch14 | nivel_invalido).astype(int)
    out["FLAG_CH14_EXCEDE_DURACION"] = excede.astype(int)
    out["FLAG_FINALIZO_Y_ASISTE"] = (asiste & ruta_fin).astype(int)
    out["FLAG_ESC_FALTANTE"] = out["ANIOS_ESC"].isna().astype(int)
    return out


# ============================================================
# Componente adulto por persona (IEA individual)
# ============================================================
def norma_cohorte(anio_nacimiento: pd.Series, desplazamiento: int = 0) -> pd.Series:
    """
    Años de escolaridad obligatoria vigentes para la cohorte de nacimiento.
    `desplazamiento` corre todos los cortes internos (no los extremos 1800/2100):
    con +1, la norma de 9 años rige para nacidos 1985-1994 en lugar de 1984-1993.
    """
    res = pd.Series(np.nan, index=anio_nacimiento.index)
    normas = config.NORMAS_COHORTE
    for i, (desde, hasta, norma, _) in enumerate(normas):
        d = desde + (desplazamiento if i > 0 else 0)
        h = hasta + (desplazamiento if i < len(normas) - 1 else 0)
        res[anio_nacimiento.between(d, h)] = norma
    return res


def iea_individual(ind: pd.DataFrame, anios: pd.Series, p: Parametros = config.PARAMETROS) -> pd.DataFrame:
    """IEA por persona: norma fija, norma por cohorte y años continuos."""
    nac = ind["ANO4"] - ind["CH06"]
    norma = norma_cohorte(nac, p.desplazamiento_cohorte)
    out = pd.DataFrame(index=ind.index)
    out["ANIO_NAC"] = nac
    out["NORMA_COHORTE"] = norma
    out["IEA_FIJA_IND"] = np.minimum(1.0, anios / p.norma_fija)
    out["IEA_COHORTE_IND"] = np.minimum(1.0, anios / norma)
    return out


# ============================================================
# Componente infantil por persona (ITE individual)
# ============================================================
def trayectoria_infantil(ind: pd.DataFrame, esc: pd.DataFrame, p: Parametros = config.PARAMETROS) -> pd.DataFrame:
    """
    Para chicos de edad_nino_min a edad_nino_max:
    ITE_BIN = 1 si asiste sin rezago (atraso < umbral) o ya completó la secundaria; 0 si no.
    ITE_CONT = min(1, (grado + umbral - 1) / grado_esperado) para asistentes (la misma
    tolerancia que la versión binaria, así ITE_CONT = 1 sii no hay rezago) y
    min(1, años aprobados / grado esperado) para no asistentes.
    """
    edad = ind["CH06"]
    es_nino = edad.between(p.edad_nino_min, p.edad_nino_max)
    esperado = edad - (p.edad_inicio_primaria - 1)
    asiste = ind["CH10"] == 1
    no_asiste = ind["CH10"].isin([2, 3])
    sec = esc["SEC_COMPLETA"] == 1

    atraso = esperado - esc["GRADO_CURSA"]
    rezago = atraso >= p.umbral_rezago

    bin_ = pd.Series(np.nan, index=ind.index)
    bin_[asiste & esc["GRADO_CURSA"].notna()] = (~rezago).astype(float)
    bin_[no_asiste & esc["SEC_COMPLETA"].notna()] = 0.0
    bin_[no_asiste & (ind["CH10"] == 3)] = 0.0
    bin_[sec] = 1.0

    cont = pd.Series(np.nan, index=ind.index)
    ga = asiste & esc["GRADO_CURSA"].notna()
    cont[ga] = np.minimum(1.0, (esc["GRADO_CURSA"] + p.umbral_rezago - 1) / esperado)[ga]
    gn = no_asiste & esc["ANIOS_ESC"].notna()
    cont[gn] = np.minimum(1.0, esc["ANIOS_ESC"] / esperado)[gn]
    cont[sec] = 1.0

    out = pd.DataFrame(index=ind.index)
    out["ES_NINO"] = es_nino.astype(int)
    out["GRADO_ESPERADO"] = esperado.where(es_nino)
    out["ASISTE"] = asiste.astype(int)
    out["ATRASO"] = atraso.where(es_nino)
    out["REZAGO"] = rezago.astype(float).where(es_nino & asiste & esc["GRADO_CURSA"].notna())
    out["ITE_BIN_IND"] = bin_.where(es_nino)
    out["ITE_CONT_IND"] = cont.where(es_nino)
    return out


# ============================================================
# Índice viejo (IEAE) corregido, para NE_legacy
# ============================================================
EDA_ESP_MAX = 23   # escolaridad esperada máxima del índice viejo (incluye 5 años previos a 1.er grado)


def ieae_legacy(ind: pd.DataFrame, anios: pd.Series) -> pd.DataFrame:
    """
    IEAE de la versión anterior del paper, con los errores corregidos:
    EDA_ESC = 5 + ANIOS_ESC (2-6 años: EDA_ESC = CH06; nunca asistió con 7+: 0),
    EDA_ESP = min(CH06, 23); menores de 2 años no son relevantes (no entran ni al
    numerador ni al denominador). El tope en 1 es parte de la definición del índice
    (EDA_ESC puede superar a EDA_ESP en quien avanzó más rápido que la norma);
    se cuenta cuántas personas lo alcanzan.
    """
    edad = ind["CH06"].astype(float)
    eda_esc = 5 + anios
    eda_esc = eda_esc.where(~edad.between(2, 6), edad)
    eda_esc = eda_esc.where(~((ind["CH10"] == 3) & (edad >= 7)), 0.0)
    eda_esp = np.minimum(edad, EDA_ESP_MAX)
    relevante = edad >= 2
    ratio = (eda_esc / eda_esp).where(relevante)
    out = pd.DataFrame(index=ind.index)
    out["LEG_RELEVANTE"] = relevante.astype(int)
    out["EDA_ESC"] = eda_esc.where(relevante)
    out["EDA_ESP"] = eda_esp.where(relevante)
    out["IEAE_RATIO"] = ratio
    out["IEAE"] = np.minimum(1.0, ratio)
    out["FLAG_IEAE_TOPE"] = (ratio > 1).astype(int)
    return out
