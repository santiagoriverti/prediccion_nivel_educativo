# ============================================================
# Pobreza e indigencia por ingresos (metodología INDEC)
# ============================================================
"""
Método INDEC (Metodología 22): un hogar es pobre si su ingreso total familiar
(ITF) es menor que la CBT del hogar = CBT regional por adulto equivalente x
suma de unidades de adulto equivalente de sus miembros; indigente si ITF < CBA
del hogar. Se ponderan con PONDIH (hogares) y PONDIH individual (personas).

Insumos versionados (con URL de la fuente en la cabecera de cada archivo):
  data/canastas_4T2024.csv      CBA y CBT mensuales oct-dic 2024 por región
  data/adulto_equivalente.csv   tabla oficial de equivalencias por sexo y edad
Si falta alguno, el pipeline se detiene: no se inventan valores.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .ponderados import proporcion_pond

K = config.CLAVE_HOGAR


def _leer_insumo(nombre: str) -> pd.DataFrame:
    ruta = config.DIR_DATA / nombre
    if not ruta.exists():
        raise FileNotFoundError(
            f"Falta {ruta}. Cargá los valores OFICIALES del INDEC (ver docstring de "
            f"pobreza_ingresos.py y README). El pipeline no calcula pobreza con valores inventados."
        )
    return pd.read_csv(ruta, comment="#")


def canastas_trimestrales(anio: int = config.ANIO, trimestre: int = config.TRIMESTRE) -> pd.DataFrame:
    """CBA y CBT por adulto equivalente: promedio de los tres meses del trimestre, por región."""
    c = _leer_insumo(f"canastas_{trimestre}T{anio}.csv")
    meses = c["mes"].unique()
    if len(meses) != 3:
        raise ValueError(f"Se esperaban 3 meses de canastas y hay {len(meses)}: {meses}")
    t = c.pivot_table(index="region", columns="canasta", values="valor_por_adulto_equivalente", aggfunc="mean")
    faltan = set(config.REGIONES) - set(t.index)
    if faltan:
        raise ValueError(f"Faltan canastas para las regiones {faltan}")
    return t.rename(columns={"CBA": "CBA_AE", "CBT": "CBT_AE"})


def adulto_equivalente(ind: pd.DataFrame) -> pd.Series:
    """Unidades de adulto equivalente por persona (CH04, CH06)."""
    ae = _leer_insumo("adulto_equivalente.csv")
    edad = ind["CH06"].clip(upper=ae["CH06"].max())
    m = pd.DataFrame({"CH04": ind["CH04"], "CH06": edad}).merge(ae, on=["CH04", "CH06"], how="left")
    m.index = ind.index
    if m["adequi"].isna().any():
        n = int(m["adequi"].isna().sum())
        raise ValueError(f"{n} personas sin unidad de adulto equivalente (sexo/edad fuera de la tabla).")
    return m["adequi"]


def clasificar_hogares(base: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    """Agrega a la base hogar: AE_HOGAR, CBA/CBT del hogar, POBRE_ING, INDIGENTE_ING."""
    can = canastas_trimestrales()
    aeq = ind[K].assign(AE=adulto_equivalente(ind)).groupby(K)["AE"].sum().rename("AE_HOGAR")
    b = base.drop(columns=[c for c in ["AE_HOGAR", "CBA_AE", "CBT_AE"] if c in base.columns])
    b = b.merge(aeq, left_on=K, right_index=True, how="left")
    b = b.merge(can, left_on="REGION", right_index=True, how="left")
    b["CBA_HOGAR"] = b["CBA_AE"] * b["AE_HOGAR"]
    b["CBT_HOGAR"] = b["CBT_AE"] * b["AE_HOGAR"]
    itf = b["ITF"]
    b["POBRE_ING"] = (itf < b["CBT_HOGAR"]).astype(float).where(itf.notna())
    b["INDIGENTE_ING"] = (itf < b["CBA_HOGAR"]).astype(float).where(itf.notna())
    return b


def tasas_oficiales(base: pd.DataFrame, ind: pd.DataFrame) -> dict:
    """Tasas de pobreza e indigencia de hogares y personas (PONDIH), como las publica el INDEC."""
    h = base[base["ITF"].notna()]
    res = {
        "pobreza_hogares": proporcion_pond(h["POBRE_ING"], h["PONDIH"]),
        "indigencia_hogares": proporcion_pond(h["INDIGENTE_ING"], h["PONDIH"]),
    }
    p = ind[K + ["PONDIH"]].merge(base[K + ["POBRE_ING", "INDIGENTE_ING"]], on=K, how="inner")
    p = p[p["POBRE_ING"].notna()]
    res["pobreza_personas"] = proporcion_pond(p["POBRE_ING"], p["PONDIH"])
    res["indigencia_personas"] = proporcion_pond(p["INDIGENTE_ING"], p["PONDIH"])
    return res


def cruce_ponderado(base: pd.DataFrame, fila: str, col: str, peso: str = "PONDIH") -> pd.DataFrame:
    """Tabla cruzada ponderada (% del total) entre dos indicadores 0/1."""
    d = base[[fila, col, peso]].dropna()
    d = d[d[peso] > 0]
    t = d.pivot_table(index=fila, columns=col, values=peso, aggfunc="sum").fillna(0)
    return 100 * t / t.values.sum()


def focalizacion(base: pd.DataFrame, priv: str, pobre: str = "POBRE_ING", peso: str = "PONDIH") -> dict:
    """% de hogares con privación educativa no pobres por ingresos y % de pobres sin privación."""
    d = base[[priv, pobre, peso]].dropna()
    d = d[d[peso] > 0]
    w = d[peso]
    con_priv = d[priv] == 1
    pobres = d[pobre] == 1
    return {
        f"pct_{priv}_no_pobres": 100 * w[con_priv & ~pobres].sum() / w[con_priv].sum(),
        f"pct_pobres_sin_{priv}": 100 * w[pobres & ~con_priv].sum() / w[pobres].sum(),
        f"pct_{priv}_y_pobres_del_total": 100 * w[con_priv & pobres].sum() / w.sum(),
        f"n_hogares_cruce_{priv}": int(len(d)),
    }
