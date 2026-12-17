# ============================================================
# Réplica del cálculo viejo del NE y efecto de cada corrección
# ============================================================
"""
Reproduce fielmente las celdas 8, 9 y 11 de
`scripts/legacy/prediccion_nivel_educativo.ipynb` y aplica las correcciones
de a una, para cuantificar su efecto sobre el NE medio y el N de hogares
(sección "Cambios respecto de la versión anterior del paper").

Pasos:
  0. Original (clave CODUSU, filtros de rango irrelevantes, denominador IX_TOT,
     CH14 = 98/99 como años, CH12 = 9 -> 23, EGB incompleta como secundaria,
     clip en 1 y filtro NE <= 1).
  1. + clave de hogar CODUSU + NRO_HOGAR.
  2. + CH14 = 98/99 y CH12 = 9 como faltantes.
  3. + mapeo de EGB incompleta corregido (EGB empieza en 1.er grado).
  4. + sin filtros de rango irrelevantes, denominador = miembros relevantes con dato
     y exclusión de hogares incompletos (= NE_LEGACY del pipeline nuevo).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ponderados import media_pond

_RANGOS_HOGAR_VIEJOS = {
    'IV1': (1, 5), 'IV2': (1, 10), 'IV3': (1, 3), 'IV4': (1, 9), 'IV5': (1, 2),
    'IV6': (1, 3), 'IV7': (1, 3), 'IV8': (1, 2), 'IV9': (1, 3), 'IV10': (1, 3), 'IV11': (1, 4),
    'IV12_1': (1, 2), 'IV12_2': (1, 2), 'IV12_3': (1, 2),
    'II1': (1, 10), 'II2': (1, 10), 'II3': (1, 2), 'II4_1': (1, 2), 'II4_2': (1, 2), 'II4_3': (1, 2),
    'II7': (1, 8), 'II8': (1, 3), 'II9': (1, 4),
    'V1': (1, 2), 'V2': (1, 2), 'V7': (1, 2), 'V8': (1, 2), 'V9': (1, 2), 'V10': (1, 2),
    'V19_A': (1, 2), 'V19_B': (1, 2), 'IX_TOT': (1, 20), 'IPCF': (0, 5000001),
    'VII1_1': (1, 50), 'VII1_2': (1, 50), 'VII2_1': (1, 50), 'VII2_2': (1, 50),
    'VII2_3': (1, 50), 'VII2_4': (1, 50),
}
_VII = ['VII1_1', 'VII1_2', 'VII2_1', 'VII2_2', 'VII2_3', 'VII2_4']
_RANGOS_IND_VIEJOS = {
    'COMPONENTE': (1, 20), 'CH04': (1, 2), 'CH06': (0, 105),
    'CH07': (1, 5), 'CH08': [1, 2, 3, 4, 9, 12, 13, 23, 123],
    'CH09': (1, 3), 'CH10': (1, 3), 'CH11': [1, 2, 9],
    'CH12': (1, 9), 'CH13': (0, 2), 'NIVEL_ED': (1, 7),
    'ESTADO': (1, 4), 'CAT_OCUP': (0, 4), 'CAT_INAC': (0, 7),
}


def _hogar_viejo(hog: pd.DataFrame) -> pd.DataFrame:
    h = hog.copy()
    h.columns = [c.upper() for c in h.columns]
    h['IPCF'] = pd.to_numeric(h['IPCF'].astype(str).str.replace(",", "."), errors='coerce')
    for c in h.columns:
        if c != 'CODUSU':
            h[c] = pd.to_numeric(h[c], errors='coerce')
    h[_VII] = h[_VII].replace(0, 98)
    for var, (lo, hi) in _RANGOS_HOGAR_VIEJOS.items():
        if var in _VII:
            h = h[h[var].isin(list(range(lo, hi + 1)) + [96, 97, 98])]
        else:
            h = h[(h[var] >= lo) & (h[var] <= hi)]
    return h


def _individual_viejo(ind: pd.DataFrame, filtros: bool) -> pd.DataFrame:
    d = ind.copy()
    d.columns = [c.upper() for c in d.columns]
    for c in d.columns:
        if c != 'CODUSU':
            d[c] = pd.to_numeric(d[c].astype(str).str.replace(",", "."), errors='coerce') \
                if d[c].dtype == object or str(d[c].dtype) == "string" else d[c]
    d['CH11'] = d['CH11'].replace(0, 9)
    d['CH12'] = d['CH12'].replace(0, 1)
    if filtros:
        for var, crit in _RANGOS_IND_VIEJOS.items():
            if isinstance(crit, tuple):
                d = d[(d[var] >= crit[0]) & (d[var] <= crit[1])]
            else:
                d = d[d[var].isin(crit)]
    return d


def _eda_esc_viejo(d: pd.DataFrame, especiales_nan: bool, egb_corregido: bool) -> pd.Series:
    ch14 = pd.to_numeric(d['CH14'], errors='coerce')
    if especiales_nan:
        ch14 = ch14.where(~ch14.isin([98, 99]))
    e = pd.Series(np.nan, index=d.index)
    c1 = d['CH10'] == 1
    c21 = (d['CH10'] == 2) & (d['CH13'] == 1)
    c22 = (d['CH10'] == 2) & (d['CH13'] == 2)
    ch12 = d['CH12']
    egb_off = 5 if egb_corregido else 12
    for cond in (c1, c22):
        e[cond & (ch12 == 1)] = ch14
        e[cond & (ch12 == 2)] = ch14 + 5
        e[cond & (ch12 == 3)] = ch14 + egb_off
        e[cond & (ch12 == 4)] = ch14 + 12
        e[cond & (ch12 == 5)] = ch14 + 14
        e[cond & ch12.isin([6, 7])] = ch14 + 17
        e[cond & (ch12 == 8)] = ch14 + 21
        e[cond & (ch12 == 9)] = np.nan if especiales_nan else 23
    e[c21 & (ch12 == 1)] = 5
    e[c21 & (ch12 == 2)] = 12
    e[c21 & (ch12 == 3)] = 14
    e[c21 & ch12.isin([4, 5])] = 17
    e[c21 & (ch12 == 6)] = 19
    e[c21 & (ch12 == 7)] = 21
    e[c21 & (ch12 == 8)] = 23
    e[c21 & (ch12 == 9)] = np.nan if especiales_nan else 23
    e[d['CH06'].between(2, 6)] = d['CH06']
    e[(d['CH10'] == 3) & (d['CH06'] >= 7)] = 0
    return e


def ne_viejo(ind: pd.DataFrame, hog: pd.DataFrame, clave_correcta: bool,
             especiales_nan: bool, egb_corregido: bool) -> pd.DataFrame:
    """NE con la lógica vieja (pasos 0-3). Devuelve una fila por hogar con NE y PONDERA."""
    h = _hogar_viejo(hog)
    d = _individual_viejo(ind, filtros=True)
    d['EDA_ESC'] = _eda_esc_viejo(d, especiales_nan, egb_corregido)
    d['EDA_ESP'] = np.select([d['CH06'].between(0, 1), d['CH06'].between(2, 23), d['CH06'] >= 24],
                             [1, d['CH06'], 23], default=np.nan)
    d['IEAE'] = (d['EDA_ESC'] / d['EDA_ESP']).clip(upper=1)
    clave = ['CODUSU', 'NRO_HOGAR'] if clave_correcta else ['CODUSU']
    agg = d.groupby(clave).agg(IEAE_sum=('IEAE', 'sum')).reset_index()
    hh = h[clave + ['IX_TOT', 'PONDERA']] if clave_correcta else h[['CODUSU', 'IX_TOT', 'PONDERA']]
    m = hh.merge(agg, on=clave, how='inner')
    m['NE'] = m['IEAE_sum'] / m['IX_TOT']
    return m[m['NE'] <= 1].copy()


def tabla_correcciones(ind: pd.DataFrame, hog: pd.DataFrame, base_nueva: pd.DataFrame) -> pd.DataFrame:
    """Efecto acumulado de cada corrección sobre el NE (media simple y ponderada) y el N."""
    pasos = [
        ("0. Original (versión anterior del paper)", dict(clave_correcta=False, especiales_nan=False, egb_corregido=False)),
        ("1. + Clave de hogar CODUSU + NRO_HOGAR", dict(clave_correcta=True, especiales_nan=False, egb_corregido=False)),
        ("2. + CH14 = 98/99 y CH12 = 9 como faltantes", dict(clave_correcta=True, especiales_nan=True, egb_corregido=False)),
        ("3. + EGB incompleta mapeada desde 1.er grado", dict(clave_correcta=True, especiales_nan=True, egb_corregido=True)),
    ]
    filas = []
    for nombre, kw in pasos:
        m = ne_viejo(ind, hog, **kw)
        filas.append({"paso": nombre, "N_hogares": len(m), "NE_media": m['NE'].mean(),
                      "NE_media_ponderada": media_pond(m['NE'], m['PONDERA']),
                      "NE_mediana": m['NE'].median()})
    b = base_nueva[base_nueva['NE_LEGACY'].notna()]
    filas.append({"paso": "4. + Sin filtros irrelevantes, denominador = miembros con dato, "
                          "excluye hogares incompletos (NE_legacy)",
                  "N_hogares": len(b), "NE_media": b['NE_LEGACY'].mean(),
                  "NE_media_ponderada": media_pond(b['NE_LEGACY'], b['PONDERA']),
                  "NE_mediana": b['NE_LEGACY'].median()})
    t = pd.DataFrame(filas)
    t["cambio_NE_media_vs_anterior"] = t["NE_media"].diff()
    return t
