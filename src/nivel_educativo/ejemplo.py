# ============================================================
# Ejemplo ilustrativo del paper (hogares sintéticos A, B, C y D)
# ============================================================
"""
Calcula todos los índices (viejo y nuevos) con las MISMAS funciones del
pipeline para los dos hogares sintéticos del paper:

* Hogar A: dos adultos de 30 y 35 años con universitario completo y un chico
  de 8 años en 3.er grado.
* Hogar B: dos adultos de 40 y 45 años (universitario completo y secundario
  completo) y dos hijos de 15 y 22 años (el de 22 dejó tras terminar la
  secundaria; el de 15 cursa 3.er año de secundaria sin rezago).
* Hogar C: dos adultos de 38 y 40 años con primaria completa, sin hijos.
* Hogar D: los mismos dos adultos más tres hijos de 6, 9 y 12 años que asisten
  a 1.er, 4.º y 7.º grado sin rezago (CH14 = 0, 3 y 6 años aprobados).

C y D tienen el mismo componente adulto (IEA = 7/12); el NE viejo de D es
mucho más alto solo porque los chicos con trayectoria normal suben el
promedio: es el sesgo de composición que motiva el rediseño.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, construccion

NAN = np.nan


def _p(cod, comp, edad, sexo, ch03, ch10, ch12, ch13, ch14=NAN):
    return dict(CODUSU=cod, NRO_HOGAR=1, COMPONENTE=comp, ANO4=config.ANIO, TRIMESTRE=config.TRIMESTRE,
                REGION=1, AGLOMERADO=33, PONDERA=1, PONDIH=1, CH03=ch03, CH04=sexo, CH06=edad, CH09=1,
                CH10=ch10, CH12=ch12, CH13=ch13, CH14=ch14, CH15=1, NIVEL_ED=NAN, ESTADO=1, CAT_INAC=0)


def hogares_sinteticos():
    ind = pd.DataFrame([
        _p("HOGAR_A", 1, 35, 1, 1, 2, 7, 1),             # universitario completo
        _p("HOGAR_A", 2, 30, 2, 2, 2, 7, 1),             # universitario completo
        _p("HOGAR_A", 3, 8, 1, 3, 1, 2, 2, 2),           # 3.er grado (aprobó 2.º)
        _p("HOGAR_B", 1, 45, 1, 1, 2, 4, 1),             # secundario completo
        _p("HOGAR_B", 2, 40, 2, 2, 2, 7, 1),             # universitario completo
        _p("HOGAR_B", 3, 22, 1, 3, 2, 4, 1),             # secundario completo, no sigue
        _p("HOGAR_B", 4, 15, 2, 3, 1, 4, 2, 2),          # 3.er año de secundaria (aprobó 2.º)
        _p("HOGAR_C", 1, 40, 1, 1, 2, 2, 1),             # primario completo
        _p("HOGAR_C", 2, 38, 2, 2, 2, 2, 1),             # primario completo
        _p("HOGAR_D", 1, 40, 1, 1, 2, 2, 1),             # primario completo
        _p("HOGAR_D", 2, 38, 2, 2, 2, 2, 1),             # primario completo
        _p("HOGAR_D", 3, 12, 1, 3, 1, 2, 2, 6),          # 7.º grado (aprobó 6.º)
        _p("HOGAR_D", 4, 9, 2, 3, 1, 2, 2, 3),           # 4.º grado (aprobó 3.º)
        _p("HOGAR_D", 5, 6, 1, 3, 1, 2, 2, 0),           # 1.er grado (ninguno aprobado)
    ])
    hog = pd.DataFrame([
        dict(CODUSU=c, NRO_HOGAR=1, ANO4=config.ANIO, TRIMESTRE=config.TRIMESTRE, REGION=1, AGLOMERADO=33,
             MAS_500=1, PONDERA=1, PONDIH=1, IX_TOT=n, II2=2, ITF=NAN, IPCF=NAN, DECCFR=NAN, DECIFR=NAN)
        for c, n in [("HOGAR_A", 3), ("HOGAR_B", 4), ("HOGAR_C", 2), ("HOGAR_D", 5)]
    ])
    return ind, hog


def ne_original(ind: pd.DataFrame) -> pd.Series:
    """NE con la fórmula de la versión anterior (todos los miembros, denominador IX_TOT)."""
    eda_esc = pd.Series(NAN, index=ind.index)
    for i, r in ind.iterrows():
        if 2 <= r.CH06 <= 6:
            eda_esc[i] = r.CH06
        elif r.CH10 == 1 or r.CH13 == 2:
            off = {1: 0, 2: 5, 3: 12, 4: 12, 5: 14, 6: 17, 7: 17, 8: 21}[int(r.CH12)]
            eda_esc[i] = r.CH14 + off
        else:
            eda_esc[i] = {1: 5, 2: 12, 3: 14, 4: 17, 5: 17, 6: 19, 7: 21, 8: 23}[int(r.CH12)]
    esp = np.minimum(ind["CH06"], 23)
    ieae = np.minimum(1, eda_esc / esp)
    return ieae.groupby(ind["CODUSU"]).sum() / ind.groupby("CODUSU").size()


def tabla_ejemplo() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (tabla por hogar, detalle por persona)."""
    ind, hog = hogares_sinteticos()
    base, per, _ = construccion.construir_bases(ind, hog, config.PARAMETROS, reg=None)
    base = base.set_index("CODUSU")
    base["NE_ORIGINAL_FORMULA"] = ne_original(ind)
    cols = ["NE_ORIGINAL_FORMULA", "NE_LEGACY", "IEA", "IEA_FIJA_MEDIANA", "IEA_FIJA_GEOM", "IEA_FIJA_MAX",
            "IEA_FIJA_MIN", "IEA_FIJA_JEFECONY", "IEA_FIJA_OCDE", "IEA_COH_MEDIA", "ANIOS_AD_MEDIA", "ITE",
            "ITE_CONT", "IEH_W100", "IEH_W070", "IEH_W050", "PRIV_ADULTA", "PRIV_INFANTIL", "PE_NUEVA",
            "N_ADULTOS", "N_NINOS", "N_LEG"]
    det = per[["CODUSU", "COMPONENTE", "CH06", "CH10", "CH12", "CH13", "CH14", "ANIOS_ESC", "EDA_ESC",
               "EDA_ESP", "IEAE", "IEA_FIJA_IND", "NORMA_COHORTE", "IEA_COHORTE_IND", "GRADO_CURSA",
               "GRADO_ESPERADO", "ITE_BIN_IND", "ITE_CONT_IND"]]
    return base[cols].T, det
