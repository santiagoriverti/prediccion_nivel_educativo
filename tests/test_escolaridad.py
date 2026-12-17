# ============================================================
# Tests del mapeo de escolaridad por persona (filas sintéticas)
# ============================================================
import numpy as np
import pandas as pd
import pytest

from nivel_educativo import escolaridad
from nivel_educativo.config import PARAMETROS, Parametros


def persona(CH06=30, CH10=2, CH12=4, CH13=1, CH14=np.nan, ANO4=2024, CH04=1, CH03=1):
    return dict(CH06=CH06, CH10=CH10, CH12=CH12, CH13=CH13, CH14=CH14, ANO4=ANO4, CH04=CH04, CH03=CH03)


def esc_de(*filas, p=PARAMETROS):
    df = pd.DataFrame(list(filas)).astype(float)
    return df, escolaridad.anios_escolaridad(df, p)


# ------------------------------------------------------------
# Años de escolaridad
# ------------------------------------------------------------
@pytest.mark.parametrize("fila, esperado", [
    (persona(CH12=2, CH13=1), 7),                       # primario completo
    (persona(CH12=4, CH13=1), 12),                      # secundario completo
    (persona(CH12=5, CH13=1), 12),                      # polimodal completo
    (persona(CH12=3, CH13=1), 9),                       # EGB completa
    (persona(CH12=6, CH13=1), 14),                      # terciario completo
    (persona(CH12=7, CH13=1), 16),                      # universitario completo
    (persona(CH12=8, CH13=1), 18),                      # posgrado completo
    (persona(CH12=2, CH13=2, CH14=3), 3),               # primario incompleto, aprobó 3.º
    (persona(CH12=4, CH13=2, CH14=2), 9),               # secundario incompleto, aprobó 2.º
    (persona(CH12=3, CH13=2, CH14=4), 4),               # EGB incompleta desde 1.er grado
    (persona(CH12=7, CH13=2, CH14=2), 14),              # universitario incompleto
    (persona(CH12=4, CH13=2, CH14=5), 11),              # incompleto con CH14 = duración -> se acota
    (persona(CH12=7, CH13=2, CH14=6), 15),              # universitario incompleto largo -> acotado
    (persona(CH06=10, CH10=1, CH12=2, CH13=2, CH14=4), 4),   # asiste a 5.º grado
    (persona(CH06=5, CH10=1, CH12=1, CH13=2, CH14=0), 0),    # jardín: no suma años
    (persona(CH10=3, CH12=0, CH13=0), 0),               # nunca asistió
    (persona(CH06=1, CH10=0, CH12=0, CH13=0), 0),       # menor de 2 años
])
def test_anios(fila, esperado):
    _, e = esc_de(fila)
    assert e["ANIOS_ESC"].iloc[0] == esperado


@pytest.mark.parametrize("fila, flag", [
    (persona(CH12=4, CH13=2, CH14=98), "FLAG_CH14_98"),
    (persona(CH12=4, CH13=2, CH14=99), "FLAG_CH14_99"),
    (persona(CH12=9, CH13=2, CH14=98), "FLAG_CH12_ESPECIAL"),
    (persona(CH12=9, CH13=1), "FLAG_CH12_ESPECIAL"),
    (persona(CH12=99, CH13=9, CH14=99), "FLAG_CH12_NSNR"),
    (persona(CH12=4, CH13=9), "FLAG_CH13_NSNR"),
    (persona(CH10=9, CH12=0, CH13=0), "FLAG_CH10_NSNR"),
    (persona(CH12=4, CH13=2, CH14=np.nan), "FLAG_INCONSISTENTE"),
])
def test_casos_especiales_son_nan_con_flag(fila, flag):
    _, e = esc_de(fila)
    assert np.isnan(e["ANIOS_ESC"].iloc[0])
    assert e[flag].iloc[0] == 1
    assert e["FLAG_ESC_FALTANTE"].iloc[0] == 1


def test_ch12_especial_ya_no_recibe_el_maximo():
    _, e = esc_de(persona(CH12=9, CH13=1))
    assert np.isnan(e["ANIOS_ESC"].iloc[0])


def test_asiste_con_ch14_vacio_y_finalizo():
    _, e = esc_de(persona(CH10=1, CH12=7, CH13=1, CH14=np.nan))
    assert e["ANIOS_ESC"].iloc[0] == 16 and e["FLAG_FINALIZO_Y_ASISTE"].iloc[0] == 1


def test_terciario_tres_anios_en_sensibilidad():
    p3 = Parametros(dur_terciario=3)
    _, e = esc_de(persona(CH12=6, CH13=1), p=p3)
    assert e["ANIOS_ESC"].iloc[0] == 15


def test_hitos_secundaria_y_primaria():
    _, e = esc_de(persona(CH12=4, CH13=1), persona(CH12=4, CH13=2, CH14=3),
                  persona(CH12=7, CH13=2, CH14=1), persona(CH12=3, CH13=2, CH14=7),
                  persona(CH10=3, CH12=0, CH13=0))
    assert list(e["SEC_COMPLETA"]) == [1, 0, 1, 0, 0]
    assert list(e["PRIM_COMPLETA"]) == [1, 1, 1, 1, 0]


# ------------------------------------------------------------
# Componente adulto
# ------------------------------------------------------------
def test_iea_norma_fija_y_cohorte():
    df, e = esc_de(persona(CH06=70, CH12=2, CH13=1),      # nacido 1954, norma 7
                   persona(CH06=35, CH12=2, CH13=1),      # nacido 1989, norma 9
                   persona(CH06=26, CH12=4, CH13=1))      # nacido 1998, norma 12
    iea = escolaridad.iea_individual(df, e["ANIOS_ESC"])
    assert np.allclose(iea["IEA_FIJA_IND"], [7 / 12, 7 / 12, 1.0])
    assert np.allclose(iea["NORMA_COHORTE"], [7, 9, 12])
    assert np.allclose(iea["IEA_COHORTE_IND"], [1.0, 7 / 9, 1.0])


# ------------------------------------------------------------
# Componente infantil
# ------------------------------------------------------------
def test_ite_asistentes_y_no_asistentes():
    df, e = esc_de(
        persona(CH06=8, CH10=1, CH12=2, CH13=2, CH14=2),     # 3.er grado a los 8: sin rezago
        persona(CH06=10, CH10=1, CH12=2, CH13=2, CH14=1),    # 2.º grado a los 10: rezago 3
        persona(CH06=9, CH10=1, CH12=2, CH13=2, CH14=2),     # 3.er grado a los 9: atraso 1, sin rezago
        persona(CH06=15, CH10=2, CH12=2, CH13=1),            # no asiste: privado
        persona(CH06=6, CH10=1, CH12=1, CH13=2, CH14=0),     # 6 años en jardín: sin rezago
        persona(CH06=4, CH10=1, CH12=1, CH13=2, CH14=0),     # menor de 6: fuera del rango
        persona(CH06=17, CH10=2, CH12=4, CH13=1),            # 17 con secundaria completa: no privado
        persona(CH06=12, CH10=1, CH12=9, CH13=2, CH14=98),   # especial: NaN
    )
    t = escolaridad.trayectoria_infantil(df, e)
    assert list(t["ITE_BIN_IND"].iloc[:5]) == [1, 0, 1, 0, 1]
    assert np.isnan(t["ITE_BIN_IND"].iloc[5])
    assert t["ITE_BIN_IND"].iloc[6] == 1
    assert np.isnan(t["ITE_BIN_IND"].iloc[7])
    assert t["ITE_CONT_IND"].iloc[0] == 1 and t["ITE_CONT_IND"].iloc[4] == 1
    assert np.isclose(t["ITE_CONT_IND"].iloc[1], (2 + 1) / 5)


# ------------------------------------------------------------
# Índice viejo corregido
# ------------------------------------------------------------
def test_ieae_legacy():
    df, e = esc_de(persona(CH06=40, CH12=4, CH13=1),        # 17/23
                   persona(CH06=4, CH10=1, CH12=1, CH13=2, CH14=0),   # 2-6 años: 1
                   persona(CH06=1, CH10=0, CH12=0, CH13=0),           # menor de 2: no relevante
                   persona(CH06=20, CH12=7, CH13=1))        # 21/20 -> tope en 1
    leg = escolaridad.ieae_legacy(df, e["ANIOS_ESC"])
    assert np.isclose(leg["IEAE"].iloc[0], 17 / 23)
    assert leg["IEAE"].iloc[1] == 1
    assert np.isnan(leg["IEAE"].iloc[2]) and leg["LEG_RELEVANTE"].iloc[2] == 0
    assert leg["IEAE"].iloc[3] == 1 and leg["FLAG_IEAE_TOPE"].iloc[3] == 1


# ------------------------------------------------------------
# Agregados v2: desplazamiento de los cortes de cohorte
# ------------------------------------------------------------
def test_norma_cohorte_desplazada():
    nac = pd.Series([1983, 1984, 1993, 1994, 1950, 2005])
    base = escolaridad.norma_cohorte(nac)
    assert list(base) == [7, 9, 9, 12, 7, 12]
    mas1 = escolaridad.norma_cohorte(nac, 1)        # cortes 1984/1985 y 1994/1995
    assert list(mas1) == [7, 7, 9, 9, 7, 12]
    menos2 = escolaridad.norma_cohorte(nac, -2)     # cortes 1981/1982 y 1991/1992
    assert list(menos2) == [9, 9, 12, 12, 7, 12]
    # Los extremos (nacidos muy temprano o muy tarde) no se mueven
    assert escolaridad.norma_cohorte(pd.Series([1800, 2100]), 2).tolist() == [7, 12]


def test_desplazamiento_no_cambia_norma_fija():
    from dataclasses import replace
    df, e = esc_de(persona(CH06=40, CH12=2, CH13=1), persona(CH06=31, CH12=4, CH13=1))
    a = escolaridad.iea_individual(df, e["ANIOS_ESC"])
    b = escolaridad.iea_individual(df, e["ANIOS_ESC"], replace(PARAMETROS, desplazamiento_cohorte=2))
    assert np.allclose(a["IEA_FIJA_IND"], b["IEA_FIJA_IND"])
