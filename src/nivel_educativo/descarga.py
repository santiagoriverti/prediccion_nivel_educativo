# ============================================================
# Descarga de microdatos EPH con pyeph y caché local
# ============================================================
"""
Descarga las bases de la EPH (individual y hogar) con `pyeph` y las
guarda en `data_cache/` como parquet. `data_cache/` está en `.gitignore`:
los microdatos crudos nunca se versionan ni se exportan.
"""
from __future__ import annotations

import contextlib
import logging
import os

import pandas as pd

from . import config

logging.getLogger("pyeph").setLevel(logging.WARNING)


@contextlib.contextmanager
def _en_directorio(ruta):
    """pyeph guarda su caché de zips en ./pyeph/.db del directorio actual."""
    previo = os.getcwd()
    os.makedirs(ruta, exist_ok=True)
    os.chdir(ruta)
    try:
        yield
    finally:
        os.chdir(previo)


def _ruta_cache(anio: int, trimestre: int, tipo: str):
    return config.DIR_CACHE / f"eph_{tipo}_{anio}T{trimestre}.parquet"


def _a_parquet_seguro(df: pd.DataFrame) -> pd.DataFrame:
    """Columnas object con tipos mezclados se pasan a texto para que pyarrow no falle."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].astype("string")
    return out


def _obtener_pyeph(anio: int, trimestre: int, tipo: str) -> pd.DataFrame | None:
    import pyeph
    from pyeph.get.microdata import NonExistentDBError

    intentos = [{}] + [{"encoding": e} for e in ("latin1", "cp1252")]
    ultimo_error = None
    with _en_directorio(config.DIR_CACHE):
        for extra in intentos:
            try:
                return pyeph.obtener(data="eph", ano=anio, periodo=trimestre, tipo_base=tipo, **extra)
            except NonExistentDBError:
                return None
            except (UnicodeDecodeError, TypeError) as e:
                ultimo_error = e
                continue
    raise RuntimeError(f"No se pudo descargar EPH {tipo} {anio}T{trimestre}: {ultimo_error}")


def obtener_base(anio: int, trimestre: int, tipo: str, usar_cache: bool = True) -> pd.DataFrame | None:
    """
    Devuelve la base EPH (`tipo` = 'individual' u 'hogar') del trimestre pedido.
    Usa la caché parquet si existe. Devuelve None si el INDEC no publicó la base.
    """
    ruta = _ruta_cache(anio, trimestre, tipo)
    if usar_cache and ruta.exists():
        return pd.read_parquet(ruta)
    df = _obtener_pyeph(anio, trimestre, tipo)
    if df is None:
        return None
    df.columns = [str(c).upper() for c in df.columns]
    config.DIR_CACHE.mkdir(parents=True, exist_ok=True)
    _a_parquet_seguro(df).to_parquet(ruta, index=False)
    return pd.read_parquet(ruta)


def obtener_trimestre(anio: int = config.ANIO, trimestre: int = config.TRIMESTRE):
    """Bases individual y hogar de un trimestre."""
    ind = obtener_base(anio, trimestre, "individual")
    hog = obtener_base(anio, trimestre, "hogar")
    if ind is None or hog is None:
        raise RuntimeError(f"La EPH {anio}T{trimestre} no está disponible en el INDEC.")
    return ind, hog
