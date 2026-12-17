# ============================================================
# Tests de agregación al hogar (hogares sintéticos)
# ============================================================
import numpy as np
import pandas as pd

from nivel_educativo import construccion, ejemplo, legacy, ponderados
from nivel_educativo.config import PARAMETROS, Parametros

NAN = np.nan


def _bases(ind, hog, p=PARAMETROS):
    base, per, info = construccion.construir_bases(ind, hog, p, reg=None)
    return base.set_index("CODUSU"), per, info


def test_ejemplo_hogar_a_y_b():
    tab, _ = ejemplo.tabla_ejemplo()
    a, b = tab["HOGAR_A"], tab["HOGAR_B"]
    # Componente adulto: A = (1 + 1)/2; B = (1 + 1)/2 (ambos adultos con 12+ años)
    assert a["IEA"] == 1 and b["IEA"] == 1
    assert a["ITE"] == 1 and b["ITE"] == 1
    assert a["PE_NUEVA"] == 0 and b["PE_NUEVA"] == 0
    # El de 22 no es adulto (25+) ni chico (6-17)
    assert b["N_ADULTOS"] == 2 and b["N_NINOS"] == 1
    # Índice viejo corregido: adultos universitarios 21/23; chico de 8 en 3.er grado (aprobó 2.º):
    # EDA_ESC = 5 + 2 = 7 sobre EDA_ESP = 8 (el índice viejo penaliza a un chico sin atraso)
    exp_a = np.mean([21 / 23, 21 / 23, 7 / 8])
    assert np.isclose(a["NE_LEGACY"], exp_a)
    exp_b = np.mean([17 / 23, 21 / 23, 17 / 22, (5 + 7 + 2) / 15])
    assert np.isclose(b["NE_LEGACY"], exp_b)


def test_ejemplo_hogar_c_y_d_sesgo_de_composicion():
    tab, det = ejemplo.tabla_ejemplo()
    c, d = tab["HOGAR_C"], tab["HOGAR_D"]
    # Mismo componente adulto: dos adultos con primaria completa = 7/12
    assert np.isclose(c["IEA"], 7 / 12) and np.isclose(d["IEA"], 7 / 12)
    assert c["PRIV_ADULTA"] == 1 and d["PRIV_ADULTA"] == 1
    # Los tres chicos de D asisten sin rezago
    ninos = det[(det["CODUSU"] == "HOGAR_D") & (det["CH06"] < 18)]
    assert (ninos["GRADO_CURSA"] == ninos["GRADO_ESPERADO"]).all()
    assert d["ITE"] == 1 and d["PRIV_INFANTIL"] == 0 and np.isnan(c["ITE"])
    # NE viejo: adultos (5 + 7)/23; chicos 6/6 (2-6 años: EDA_ESC = CH06), (5 + 3)/9, (5 + 6)/12
    assert np.isclose(c["NE_LEGACY"], 12 / 23)
    assert np.isclose(d["NE_LEGACY"], np.mean([12 / 23, 12 / 23, 1, 8 / 9, 11 / 12]))
    assert d["NE_LEGACY"] - c["NE_LEGACY"] > 0.2


def _hog(cods, ix):
    return pd.DataFrame([dict(CODUSU=c, NRO_HOGAR=1, ANO4=2024, TRIMESTRE=4, REGION=1, AGLOMERADO=33,
                              MAS_500=1, PONDERA=10, PONDIH=10, IX_TOT=n, II2=1, ITF=NAN, IPCF=NAN,
                              DECCFR=NAN, DECIFR=NAN) for c, n in zip(cods, ix)])


def _per(cod, comp, edad, ch03, ch10, ch12, ch13, ch14=NAN):
    return ejemplo._p(cod, comp, edad, 1, ch03, ch10, ch12, ch13, ch14)


def test_agregaciones_adultas():
    ind = pd.DataFrame([
        _per("H", 1, 50, 1, 2, 2, 1),             # 7 años  -> 7/12
        _per("H", 2, 45, 2, 2, 4, 1),             # 12 años -> 1
        _per("H", 3, 30, 3, 2, 4, 2, 1),          # 8 años  -> 8/12
    ])
    base, _, _ = _bases(ind, _hog(["H"], [3]))
    x = np.array([7, 12, 8]) / 12
    h = base.loc["H"]
    assert np.isclose(h["IEA_FIJA_MEDIA"], x.mean())
    assert np.isclose(h["IEA_FIJA_MEDIANA"], np.median(x))
    assert np.isclose(h["IEA_FIJA_MAX"], 1) and np.isclose(h["IEA_FIJA_MIN"], 7 / 12)
    assert np.isclose(h["IEA_FIJA_JEFECONY"], (7 / 12 + 1) / 2)
    assert np.isclose(h["IEA_FIJA_OCDE"], (1 * 7 / 12 + 0.5 * 1 + 0.5 * 8 / 12) / 2)
    eps = PARAMETROS.eps_geometrica
    assert np.isclose(h["IEA_FIJA_GEOM"], np.exp(np.log(x + eps).mean()) - eps)
    assert h["PRIV_ADULTA"] == 0 and h["PE_NUEVA"] == 0


def test_hogar_incompleto_y_regla_de_robustez():
    ind = pd.DataFrame([
        _per("H", 1, 50, 1, 2, 4, 1),             # 12 años
        _per("H", 2, 45, 2, 2, 4, 2, 99),         # Ns./Nr. -> NaN
    ])
    base, _, _ = _bases(ind, _hog(["H"], [2]))
    assert base.loc["H", "ADULTOS_INCOMPLETO"] == 1
    assert np.isnan(base.loc["H", "IEA"]) and base.loc["H", "MUESTRA_PRINCIPAL"] == 0
    base2, _, _ = _bases(ind, _hog(["H"], [2]), Parametros(excluir_incompletos=False))
    assert base2.loc["H", "IEA"] == 1


def test_sin_adultos_y_sin_ninos():
    ind = pd.DataFrame([_per("J", 1, 22, 1, 1, 7, 2, 2), _per("J", 2, 21, 2, 1, 7, 2, 1)])
    base, _, _ = _bases(ind, _hog(["J"], [2]))
    assert base.loc["J", "SIN_ADULTOS"] == 1 and np.isnan(base.loc["J", "IEA"])
    assert base.loc["J", "SIN_NINOS"] == 1


def test_privacion_infantil_y_compuesto():
    ind = pd.DataFrame([
        _per("K", 1, 40, 1, 2, 4, 1),                 # adulto con secundaria: IEA = 1
        _per("K", 2, 12, 3, 1, 2, 2, 2),              # 12 años en 3.er grado: rezago
        _per("K", 3, 9, 3, 1, 2, 2, 3),               # 9 años en 4.º grado: OK
    ])
    base, _, _ = _bases(ind, _hog(["K"], [3]))
    h = base.loc["K"]
    assert h["PRIV_ADULTA"] == 0 and h["PRIV_INFANTIL"] == 1 and h["PE_NUEVA"] == 1
    assert h["PE_NUEVA_INTER"] == 0
    assert np.isclose(h["ITE"], 0.5)
    assert np.isclose(h["IEH_W070"], 0.7 * 1 + 0.3 * 0.5)
    assert np.isclose(h["IEH_W100"], 1)


def test_clave_compuesta_separa_hogares_de_una_vivienda():
    ind = pd.DataFrame([_per("V", 1, 40, 1, 2, 7, 1), _per("V", 1, 60, 1, 3, 0, 0)])
    ind.loc[1, "NRO_HOGAR"] = 2
    hog = pd.concat([_hog(["V"], [1]), _hog(["V"], [1]).assign(NRO_HOGAR=2)])
    base, _, _ = construccion.construir_bases(ind, hog, PARAMETROS, reg=None)
    assert len(base) == 2
    assert sorted(base["IEA"].tolist()) == [0.0, 1.0]


def test_ponderados():
    x = [1, 2, 3, 4]
    w = [1, 1, 1, 5]
    assert np.isclose(ponderados.media_pond(x, w), (1 + 2 + 3 + 20) / 8)
    assert ponderados.cuantil_pond(x, w, 0.5) == 4
    assert ponderados.cuantil_pond([1, 2, 3], [1, 1, 1], 0.5) == 2
    m = (1 + 2 + 3 + 20) / 8
    assert np.isclose(ponderados.desvio_pond(x, w),
                      np.sqrt((1 * (1 - m) ** 2 + (2 - m) ** 2 + (3 - m) ** 2 + 5 * (4 - m) ** 2) / 8))


def test_iea_menor_a_uno_equivale_a_algun_adulto_sin_secundaria():
    """Con la norma fija, media < 1 <=> mínimo < 1: IEA < 1 no es 'en promedio no completaron'."""
    ind = pd.DataFrame([
        _per("L", 1, 50, 1, 2, 7, 1),             # 16 años -> 1
        _per("L", 2, 45, 2, 2, 4, 2, 4),          # 11 años -> 11/12
    ])
    base, _, _ = _bases(ind, _hog(["L"], [2]))
    h = base.loc["L"]
    assert h["PE_IEA_ABS"] == 1 and h["IEA_FIJA_MIN"] < 1
    assert h["PE_ANIOS_PROM"] == 0          # promedio 13,5 años >= 12
    assert h["PRIV_ADULTA"] == 0
