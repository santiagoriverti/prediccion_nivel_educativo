# ============================================================
# Registro de validaciones (se vuelca a outputs/validaciones.txt)
# ============================================================
"""
Registro acumulativo de validaciones. Cada paso del pipeline anota
conteos, motivos de pérdida de casos y chequeos. Los asserts críticos
fallan con `ValidacionError` y quedan escritos en el registro.
"""
from __future__ import annotations

import io
from datetime import datetime

import numpy as np
import pandas as pd


class ValidacionError(AssertionError):
    """Falla de un assert crítico del pipeline."""


class Registro:
    def __init__(self):
        self._lineas: list[str] = []
        self.conteos: dict = {}

    # ------------------------------------------------------------
    # Escritura
    # ------------------------------------------------------------
    def seccion(self, titulo: str):
        self._lineas += ["", "=" * 72, titulo, "=" * 72]

    def nota(self, texto: str):
        self._lineas.append(texto)

    def conteo(self, clave: str, valor, texto: str | None = None):
        self.conteos[clave] = valor
        self._lineas.append(f"{texto or clave}: {valor}")

    def tabla(self, df: pd.DataFrame, titulo: str | None = None):
        if titulo:
            self._lineas.append(f"--- {titulo}")
        buf = io.StringIO()
        buf.write(df.to_string())
        self._lineas += buf.getvalue().splitlines()

    def paso_filtrado(self, etapa: str, n_hogares: int | None, n_personas: int | None, motivo: str):
        self._lineas.append(
            f"[filtrado] {etapa}: hogares={n_hogares if n_hogares is not None else '-'}"
            f" | personas={n_personas if n_personas is not None else '-'} | {motivo}"
        )

    # ------------------------------------------------------------
    # Asserts críticos
    # ------------------------------------------------------------
    def afirmar(self, condicion: bool, mensaje: str):
        estado = "OK" if condicion else "FALLA"
        self._lineas.append(f"[assert {estado}] {mensaje}")
        if not condicion:
            raise ValidacionError(mensaje)

    def afirmar_rango(self, serie: pd.Series, nombre: str, lo: float = 0.0, hi: float = 1.0):
        s = pd.to_numeric(serie, errors="coerce").dropna()
        fuera = int(((s < lo - 1e-12) | (s > hi + 1e-12)).sum())
        mn = float(s.min()) if len(s) else np.nan
        mx = float(s.max()) if len(s) else np.nan
        self._lineas.append(
            f"[rango] {nombre}: n={len(s)} min={mn:.4f} max={mx:.4f} fuera de [{lo}, {hi}]={fuera}"
        )
        self.afirmar(fuera == 0, f"{nombre} dentro de [{lo}, {hi}]")

    def afirmar_clave_unica(self, df: pd.DataFrame, clave: list[str], nombre: str):
        dup = int(df.duplicated(clave).sum())
        self.afirmar(dup == 0, f"clave {clave} única en {nombre} (duplicados={dup}, filas={len(df)})")

    # ------------------------------------------------------------
    # Salida
    # ------------------------------------------------------------
    def texto(self) -> str:
        cab = [f"VALIDACIONES DEL PIPELINE - generado {datetime.now():%Y-%m-%d %H:%M}"]
        return "\n".join(cab + self._lineas) + "\n"

    def guardar(self, ruta):
        with open(ruta, "w", encoding="utf-8") as f:
            f.write(self.texto())
