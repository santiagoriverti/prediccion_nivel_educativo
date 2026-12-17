# ============================================================
# Exportación: tablas (.csv + .tex), figuras, JSON, manifiesto y ZIP
# ============================================================
"""
`Exportador` centraliza toda escritura en outputs/. Cada archivo se
registra con su descripción y la sección del paper a la que sirve, y ese
registro alimenta el manifiesto `00_LEEME.md`. Todo escalar citable se
guarda con `escalar()` y termina en `resultados_clave.json` (4 decimales).
"""
from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
import zipfile
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

PAQUETES = ["pyeph", "pandas", "numpy", "scikit-learn", "xgboost", "shap", "statsmodels",
            "matplotlib", "seaborn", "scipy", "openpyxl", "pyarrow", "jinja2"]


def _num(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


class Exportador:
    def __init__(self, dir_out: Path = config.DIR_OUTPUTS, limpiar: bool = True):
        self.dir = Path(dir_out)
        if limpiar and self.dir.exists():
            for hijo in self.dir.iterdir():
                if hijo.name == ".gitkeep":
                    continue
                shutil.rmtree(hijo) if hijo.is_dir() else hijo.unlink()
        for sub in ["tablas", "figuras", "datos"]:
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.archivos: list[dict] = []
        self.claves: dict = {}
        self.desc_claves: dict = {}

    # ------------------------------------------------------------
    # Registro de archivos
    # ------------------------------------------------------------
    def _registrar(self, ruta: Path, descripcion: str, seccion: str):
        self.archivos.append({"archivo": str(ruta.relative_to(self.dir)).replace("\\", "/"),
                              "descripcion": descripcion, "seccion": seccion})

    def tabla(self, df: pd.DataFrame, nombre: str, caption: str, descripcion: str, seccion: str,
              index: bool = True, decimales: int = 3):
        """
        CSV sin redondear + .tex (booktabs, etiquetas en inglés, 3 decimales). Las etiquetas
        se traducen a la notación del paper (notacion.a_paper: AEA, STI, HEI, ADep, ...).
        """
        from .notacion import a_paper, tabla_paper
        salida = tabla_paper(df)
        caption = re.sub(r"(?<!\\)%", r"\\%", a_paper(caption))   # % sin escapar comentaría el resto del caption
        ruta_csv = self.dir / "tablas" / f"{nombre}.csv"
        salida.to_csv(ruta_csv, index=index, encoding="utf-8")
        ruta_tex = self.dir / "tablas" / f"{nombre}.tex"
        tex = salida.to_latex(index=index, float_format=lambda x: f"{x:.{decimales}f}", escape=True,
                          caption=caption, label=f"tab:{nombre}", position="htbp", na_rep="--")
        ruta_tex.write_text(tex, encoding="utf-8")
        self._registrar(ruta_csv, descripcion + " (CSV sin redondear; .tex con el mismo nombre)", seccion)
        return df

    def figura(self, fig, nombre: str, descripcion: str, seccion: str):
        import matplotlib.pyplot as plt
        from .notacion import figura_paper
        figura_paper(fig)                       # notación del paper en todos los textos
        ruta = self.dir / "figuras" / f"{nombre}.png"
        fig.savefig(ruta, dpi=300, bbox_inches="tight")
        plt.close(fig)
        self._registrar(ruta, descripcion, seccion)

    def datos(self, df: pd.DataFrame, nombre: str, descripcion: str, seccion: str):
        ruta = self.dir / "datos" / f"{nombre}.parquet"
        out = df.copy()
        for c in out.columns:
            if out[c].dtype == object:
                out[c] = out[c].astype("string")
        out.to_parquet(ruta, index=False)
        self._registrar(ruta, descripcion, seccion)

    def texto(self, contenido: str, nombre: str, descripcion: str, seccion: str):
        ruta = self.dir / nombre
        ruta.write_text(contenido, encoding="utf-8")
        self._registrar(ruta, descripcion, seccion)

    def escalar(self, clave: str, valor, descripcion: str | None = None):
        self.claves[clave] = _num(valor)
        if descripcion:
            self.desc_claves[clave] = descripcion

    def escalares(self, d: dict, prefijo: str = "", descripcion: str | None = None):
        for k, v in d.items():
            self.escalar(f"{prefijo}{k}", v, descripcion)

    # ------------------------------------------------------------
    # Archivos finales
    # ------------------------------------------------------------
    def escribir_json(self):
        ruta = self.dir / "resultados_clave.json"
        datos = {k: self.claves[k] for k in sorted(self.claves)}
        ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")
        self._registrar(ruta, "Todos los escalares citables (4 decimales); ver descripciones en 00_LEEME.md",
                        "Todo el paper")

    def escribir_config(self, extra: dict):
        versiones = {}
        for p in PAQUETES:
            try:
                versiones[p] = metadata.version(p)
            except metadata.PackageNotFoundError:
                versiones[p] = None
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=config.RAIZ,
                                             text=True, stderr=subprocess.DEVNULL).strip()
            sucio = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                                 cwd=config.RAIZ, text=True).strip())
        except Exception:
            commit, sucio = None, None
        p = config.PARAMETROS
        cfg = {
            "periodo": f"{config.TRIMESTRE}T{config.ANIO}", "seed": config.SEED,
            "parametros": {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.__dict__.items()},
            "normas_cohorte": config.NORMAS_COHORTE,
            "grilla_umbrales_iea": config.GRILLA_UMBRALES_IEA,
            "modelos": {"test_size": config.TEST_SIZE, "n_folds": config.N_FOLDS,
                        "n_folds_internos": config.N_FOLDS_INTERNOS, "grilla_rf": config.GRILLA_RF,
                        "grilla_xgb": config.GRILLA_XGB, "n_arboles_rf": config.N_ARBOLES_RF,
                        "n_arboles_xgb": config.N_ARBOLES_XGB, "k_vecinos": config.K_VECINOS},
            "run_panel": config.RUN_PANEL, "run_serie": config.RUN_SERIE,
            "versiones": versiones, "python": platform.python_version(),
            "commit": commit, "arbol_con_cambios_sin_commitear": sucio,
            "fecha_hora": datetime.now().isoformat(timespec="seconds"),
        }
        cfg.update(extra)
        ruta = self.dir / "config_ejecucion.json"
        ruta.write_text(json.dumps(cfg, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        self._registrar(ruta, "Período, SEED, parámetros, versiones de paquetes, commit y fecha de ejecución",
                        "Reproducibilidad")

    def comprimir(self) -> Path:
        nombre = f"resultados_paper_{datetime.now():%Y%m%d}.zip"
        ruta_zip = config.RAIZ / nombre
        with zipfile.ZipFile(ruta_zip, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(self.dir.rglob("*")):
                if f.is_file() and f.name != ".gitkeep":
                    z.write(f, Path("outputs") / f.relative_to(self.dir))
        return ruta_zip
