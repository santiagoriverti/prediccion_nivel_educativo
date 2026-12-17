# ============================================================
# Agregados v2: notación del paper en las salidas
# ============================================================
"""
El código interno conserva los nombres del pipeline (IEA, ITE, IEH_Wxxx,
PRIV_ADULTA, ...). Al exportar tablas (.csv y .tex) y figuras, `a_paper()`
traduce las etiquetas a la notación del paper:

| Pipeline        | Paper                                          |
|-----------------|------------------------------------------------|
| IEA             | AEA (Adult Educational Attainment)             |
| ITE             | STI (School Trajectory Index)                  |
| IEH_Wxxx        | HEI (w = ...)                                  |
| PRIV_ADULTA     | ADep                                           |
| PRIV_INFANTIL   | CDep                                           |
| PE_NUEVA        | ED (union)                                     |
| PE_NUEVA_INTER  | ED (intersection)                              |
| NE_LEGACY       | NE (legacy)                                    |
| IEA < 1         | AEA < 1 (at least one adult below secondary)   |
| PE_ANIOS_PROM   | Mean adult years < 12                          |

Las CLAVES de resultados_clave.json no cambian (se arman con los nombres
internos antes de esta traducción), así no se rompe ninguna referencia.
"""
from __future__ import annotations

import re

import pandas as pd

EQUIVALENCIAS = [
    ("IEA", "AEA (Adult Educational Attainment)"),
    ("ITE", "STI (School Trajectory Index)"),
    ("IEH_Wxxx", "HEI (w = ...)"),
    ("PRIV_ADULTA", "ADep"),
    ("PRIV_INFANTIL", "CDep"),
    ("PE_NUEVA", "ED (union)"),
    ("PE_NUEVA_INTER", "ED (intersection)"),
    ("NE_LEGACY", "NE (legacy)"),
    ("IEA < 1 (PE_IEA_ABS)", "AEA < 1 (at least one adult below secondary)"),
    ("PE_ANIOS_PROM", "Mean adult years < 12"),
]

_B = r"(?<![A-Za-z0-9_])"      # borde izquierdo: no pegado a letra, dígito ni guion bajo
_E = r"(?![A-Za-z0-9_])"       # borde derecho

# ------------------------------------------------------------
# Reglas en orden: frases completas, identificadores internos, siglas sueltas
# ------------------------------------------------------------
_REGLAS = [
    # --- Frases de las etiquetas en inglés del pipeline ---
    (r"Adult education index \(IEA\)", "Adult Educational Attainment (AEA)"),
    (r"School trajectory index \(ITE\)", "School Trajectory Index (STI)"),
    (r"Composite index \(IEH, w = ([0-9.]+)\)", r"HEI (w = \1)"),
    (r"NE \(legacy, corrected\)", "NE (legacy)"),
    (r"Educational poverty \(IEA < 1\)", "AEA < 1 (at least one adult below secondary)"),
    (r"Educational poverty \(mean adult years < 12\)", "Mean adult years < 12"),
    (r"Adult deprivation", "ADep"),
    (r"Child deprivation", "CDep"),
    (r"Educational deprivation,? \(?(union|intersection)\)?", r"ED (\1)"),
    (_B + r"PE \(?(union|intersection)\)?", r"ED (\1)"),
    (_B + r"NE legacy" + _E, "NE (legacy)"),
    # --- Identificadores internos ---
    (_B + r"PE_NUEVA_INTER" + _E, "ED (intersection)"),
    (_B + r"PE_NUEVA" + _E, "ED (union)"),
    (_B + r"PE_IEA_ABS" + _E, "AEA < 1 (at least one adult below secondary)"),
    (_B + r"PE_IEA_MEDIANA" + _E, "AEA < median"),
    (_B + r"PE_ANIOS_PROM" + _E, "Mean adult years < 12"),
    (_B + r"PRIV_ADULTA_PRIM" + _E, "ADep (primary)"),
    (_B + r"PRIV_ADULTA" + _E, "ADep"),
    (_B + r"PRIV_INFANTIL" + _E, "CDep"),
    (_B + r"NE_LEGACY" + _E, "NE (legacy)"),
    (_B + r"IEH_W100" + _E, "HEI (w = 1)"),
    (_B + r"IEH_W0([0-9])([0-9])" + _E, r"HEI (w = 0.\1)"),
    (_B + r"ITE_CONT" + _E, "STI (continuous)"),
    (_B + r"IEA_COH_MEDIA" + _E, "AEA cohort"),
    # --- Siglas sueltas ---
    (_B + r"IEH,? w = ([0-9.]+)", r"HEI (w = \1)"),
    (_B + r"IEH" + _E, "HEI"),
    (_B + r"IEA" + _E, "AEA"),
    (_B + r"ITE" + _E, "STI"),
    (_B + r"PE" + _E, "ED"),
]
_COMPILADAS = [(re.compile(p), r) for p, r in _REGLAS]


def a_paper(texto):
    """Traduce una etiqueta a la notación del paper (no toca lo que no es texto)."""
    if not isinstance(texto, str):
        return texto
    for patron, reemplazo in _COMPILADAS:
        texto = patron.sub(reemplazo, texto)
    texto = texto.replace("HEI (w = 0.0)", "HEI (w = 0)")
    return texto


def _indice(ix: pd.Index) -> pd.Index:
    if isinstance(ix, pd.MultiIndex):
        return ix.set_levels([lv.map(a_paper) if lv.dtype == object else lv for lv in ix.levels],
                             verify_integrity=False).set_names([a_paper(n) for n in ix.names])
    nuevo = ix.map(a_paper) if ix.dtype == object else ix
    return nuevo.set_names(a_paper(ix.name))


def tabla_paper(df: pd.DataFrame) -> pd.DataFrame:
    """Copia de la tabla con índice, columnas y celdas de texto en la notación del paper."""
    out = df.copy()
    out.index = _indice(out.index)
    out.columns = _indice(out.columns)
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].map(a_paper)
    return out


def figura_paper(fig) -> None:
    """Traduce in situ todos los textos de una figura (títulos, ejes, leyendas, ticks)."""
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        s = t.get_text()
        if s:
            t.set_text(a_paper(s))
