# ============================================================
# Tests de los agregados v2: bootstrap, focalización, calibración y notación
# ============================================================
import numpy as np
import pandas as pd
import pytest

from nivel_educativo import bootstrap, config, focalizacion, notacion


# ------------------------------------------------------------
# Bootstrap de hogares
# ------------------------------------------------------------
def _base_sintetica(n=60, seed=0):
    rng = np.random.default_rng(seed)
    b = pd.DataFrame({
        "CODUSU": [f"H{i}" for i in range(n)], "NRO_HOGAR": 1, "MUESTRA_PRINCIPAL": 1,
        "PONDERA": rng.integers(50, 500, n).astype(float), "PONDIH": rng.integers(50, 500, n).astype(float),
        "IEA": rng.uniform(0.3, 1, n), "IPCF": rng.uniform(1, 100, n), "REGION": rng.choice([1, 40], n),
    })
    b["x"] = rng.uniform(0, 1, n)
    return b


def test_par_reproduce_media_ponderada_y_ignora_nan():
    b = _base_sintetica()
    b.loc[3, "x"] = np.nan
    b.loc[5, "PONDERA"] = 0
    a, d = bootstrap._par(b["x"], b["PONDERA"], b["MUESTRA_PRINCIPAL"] == 1)
    ok = b["x"].notna() & (b["PONDERA"] > 0)
    esperado = np.sum(b.loc[ok, "x"] * b.loc[ok, "PONDERA"]) / b.loc[ok, "PONDERA"].sum()
    assert np.isclose(a.sum() / d.sum(), esperado)
    assert d[3] == 0 and d[5] == 0


def test_par_personas_suma_dentro_del_hogar():
    per = pd.DataFrame({"CODUSU": ["A", "A", "B"], "NRO_HOGAR": 1, "x": [1.0, 0.0, 1.0], "w": [2.0, 2.0, 1.0]})
    idx = pd.MultiIndex.from_tuples([("B", 1), ("A", 1), ("C", 1)], names=["CODUSU", "NRO_HOGAR"])
    a, d = bootstrap._par_personas(per, idx, per["x"], per["w"], pd.Series(True, index=per.index))
    assert list(a) == [1.0, 2.0, 0.0] and list(d) == [1.0, 4.0, 0.0]


def test_replicas_con_conteos():
    # Con c_h copias de cada hogar, el cociente de sumas es la media ponderada de la muestra replicada
    b = _base_sintetica(10)
    a, d = bootstrap._par(b["x"], b["PONDERA"], pd.Series(True, index=b.index))
    c = np.array([2, 0, 1, 1, 0, 3, 1, 0, 1, 1])
    rep = b.loc[np.repeat(b.index, c)]
    assert np.isclose(c @ a / (c @ d), np.average(rep["x"], weights=rep["PONDERA"]))


# ------------------------------------------------------------
# Focalización y calibración
# ------------------------------------------------------------
def test_cobertura_perfecta_y_azar():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    score = np.arange(10)[::-1].astype(float)          # los dos positivos tienen el mayor puntaje
    r = focalizacion.cobertura(y, score, [0.2, 0.5])
    assert r.loc[0.2, "Recall"] == 1 and r.loc[0.2, "Precision"] == 1
    assert np.isclose(r.loc[0.2, "Lift"], 1 / 0.2)
    assert np.isclose(r.loc[0.5, "Recall"], 1) and np.isclose(r.loc[0.5, "Precision"], 0.4)


def test_cobertura_desempata_con_semilla():
    y = np.array([1, 0] * 50)
    score = np.zeros(100)                               # todos empatados: equivale al azar
    r1 = focalizacion.cobertura(y, score, [0.3])
    r2 = focalizacion.cobertura(y, score, [0.3])
    assert r1.equals(r2)
    assert 0.2 < r1.loc[0.3, "Recall"] < 0.4


def test_regla_ipcf_prioriza_menor_ingreso():
    ipcf = np.array([10, 50, 5, 100])
    y = np.array([1, 0, 1, 0])
    r = focalizacion.cobertura(y, -ipcf, [0.5])
    assert r.loc[0.5, "Recall"] == 1


def test_umbral_prevalencia_precision_igual_recall():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=400) < 0.27).astype(int)
    score = y + rng.normal(0, 1, 400)
    r = focalizacion.umbral_prevalencia(y, score)
    assert np.isclose(r["Precision"], r["Recall"]) and np.isclose(r["F1"], r["Recall"])
    assert r["Households flagged"] == int(round(y.mean() * len(y)))


def test_calibracion_perfecta():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.02, 0.98, 20000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    pend, inter = focalizacion.pendiente_intercepto(y, p)
    assert abs(pend - 1) < 0.08 and abs(inter) < 0.06
    bins = focalizacion.curva_calibracion(y, p, 10)
    assert len(bins) == 10
    assert np.allclose(bins["Mean predicted"], bins["Observed rate"], atol=0.05)


# ------------------------------------------------------------
# Notación del paper
# ------------------------------------------------------------
@pytest.mark.parametrize("entrada,salida", [
    ("IEA", "AEA"), ("Mean IEA cohort (weighted)", "Mean AEA cohort (weighted)"),
    ("Adult education index (IEA)", "Adult Educational Attainment (AEA)"),
    ("School trajectory index (ITE)", "School Trajectory Index (STI)"),
    ("Composite index (IEH, w = 0.7)", "HEI (w = 0.7)"), ("IEH, w = 0.5", "HEI (w = 0.5)"),
    ("Mean IEH (w = 0.7)", "Mean HEI (w = 0.7)"),
    ("Adult deprivation", "ADep"), ("Child deprivation", "CDep"),
    ("Educational deprivation (union)", "ED (union)"), ("PE (union)", "ED (union)"), ("PE union", "ED (union)"),
    ("Educational deprivation (intersection)", "ED (intersection)"), ("Share PE_NUEVA_INTER", "Share ED (intersection)"),
    ("NE (legacy, corrected)", "NE (legacy)"), ("NE legacy", "NE (legacy)"), ("Mean NE legacy", "Mean NE (legacy)"),
    ("Educational poverty (IEA < 1)", "AEA < 1 (at least one adult below secondary)"),
    ("Educational poverty (mean adult years < 12)", "Mean adult years < 12"),
    ("IEAE", "IEAE"), ("ITE, continuous", "STI, continuous"), ("ITE_CONT", "STI (continuous)"),
    ("Household size", "Household size"), ("IEA_FIJA_IND", "IEA_FIJA_IND"), ("Test-retest of IEA and PE", "Test-retest of AEA and ED"),
    ("IEH_W070", "HEI (w = 0.7)"), ("PE_IEA_ABS", "AEA < 1 (at least one adult below secondary)"),
])
def test_notacion_paper(entrada, salida):
    assert notacion.a_paper(entrada) == salida


# ------------------------------------------------------------
# Comparación con los escalares de la versión anterior
# ------------------------------------------------------------
def test_comparar_version_anterior(tmp_path):
    import json
    from types import SimpleNamespace
    from nivel_educativo import pipeline
    from nivel_educativo.validacion import Registro, ValidacionError
    ruta = tmp_path / "viejo.json"
    ruta.write_text(json.dumps({"a": 0.1235, "b": 3, "tiempo_total_segundos": 10.0}), encoding="utf-8")
    ctx = SimpleNamespace(reg=Registro(), exp=SimpleNamespace(
        claves={"a": 0.12349999, "b": 3, "tiempo_total_segundos": 99.0, "nueva": 1}))
    r = pipeline.comparar_version_anterior(ctx, ruta)
    assert r["difieren"] == [] and r["faltan"] == [] and r["nuevas"] == ["nueva"]
    ctx.exp.claves["b"] = 4
    with pytest.raises(ValidacionError):
        pipeline.comparar_version_anterior(ctx, ruta)
    assert "DIFERENCIA b" in ctx.reg.texto()
