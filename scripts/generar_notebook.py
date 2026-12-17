# ============================================================
# Genera scripts/pipeline_paper.ipynb (notebook orquestador corto)
# ============================================================
"""Ejecutar: python scripts/generar_notebook.py"""
import json
from pathlib import Path

RUTA = Path(__file__).resolve().parent / "pipeline_paper.ipynb"
REPO = "https://github.com/santiagoriverti/prediccion_nivel_educativo"


def md(texto):
    return {"cell_type": "markdown", "metadata": {}, "source": texto.strip("\n").splitlines(keepends=True)}


def code(texto):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": texto.strip("\n").splitlines(keepends=True)}


CELDAS = [
    md(f"""
# Educational attainment and educational poverty in Argentine households — pipeline del paper

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/santiagoriverti/prediccion_nivel_educativo/blob/main/scripts/pipeline_paper.ipynb)

Notebook orquestador: solo llama funciones del paquete `src/nivel_educativo/`.
**Runtime → Run all.** Al final se genera `resultados_paper_AAAAMMDD.zip` (carpeta `outputs/` completa
con manifiesto `00_LEEME.md`) y, en Colab, se descarga automáticamente.
"""),
    code("""
# ============================================================
# 0. Entorno: Colab (clona el repo e instala) o local
# ============================================================
import os, sys, subprocess
from pathlib import Path

EN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/santiagoriverti/prediccion_nivel_educativo.git"

if EN_COLAB:
    raiz = Path("/content/prediccion_nivel_educativo")
    if not raiz.exists():
        !git clone --depth 1 -b main {REPO_URL} {raiz}
    else:
        # Sesión reutilizada: traer la última versión de main
        !git -C {raiz} fetch --depth 1 origin main && git -C {raiz} reset --hard origin/main
    %cd {raiz}
    !pip install -q -r requirements.txt
else:
    raiz = Path.cwd().resolve()
    while not (raiz / "src" / "nivel_educativo").exists():
        if raiz.parent == raiz:
            raise RuntimeError("No se encontró la raíz del repo (carpeta con src/nivel_educativo)")
        raiz = raiz.parent
    os.chdir(raiz)

sys.path.insert(0, str(raiz / "src"))
# Purga de módulos del paquete por si la sesión se reutiliza
for m in [m for m in sys.modules if m.startswith("nivel_educativo")]:
    del sys.modules[m]
print("Raíz del repo:", raiz, "| Colab:", EN_COLAB)
"""),
    code("""
# ============================================================
# Configuración (todos los parámetros viven en src/nivel_educativo/config.py)
# ============================================================
import warnings
warnings.filterwarnings("ignore")
from nivel_educativo import config, pipeline as P

config.RUN_PANEL = True    # 4.5 validación con el panel rotativo (descarga 3T2024 y 1T2025)
config.RUN_SERIE = True    # 4.6 serie 2004-2024 (descarga ~80 trimestres la primera vez, con caché)
print(f"Período {config.TRIMESTRE}T{config.ANIO} | SEED = {config.SEED} | panel = {config.RUN_PANEL} | serie = {config.RUN_SERIE}")
"""),
    md("## 1. Datos EPH (descarga con caché en `data_cache/`, limpieza y claves)"),
    code("ctx = P.seccion_datos()"),
    md("## 2. Índices: NE_legacy corregido, IEA, ITE, IEH, privación y pobreza por ingresos; efecto de cada corrección; ejemplo ilustrativo"),
    code("ctx = P.seccion_indices(ctx)"),
    md("## 3. Estadística descriptiva ponderada y descomposición de composición (4.1)"),
    code("ctx = P.seccion_descriptivos(ctx)"),
    md("## 4. Sensibilidad de la agregación, la normalización y los parámetros (4.2)"),
    code("ctx = P.seccion_sensibilidad(ctx)"),
    md("## 5. Valor agregado frente a la pobreza por ingresos (4.3)"),
    code("ctx = P.seccion_pobreza_ingresos(ctx)"),
    md("## 5b. Intervalos de confianza por bootstrap de hogares (aproximados: no reflejan conglomerados ni estratos)"),
    code("ctx = P.seccion_bootstrap(ctx)"),
    md("## 6. Modelos predictivos: regresión de IEA, clasificación de PE, statsmodels, SHAP y robustez (4.4)"),
    code("ctx = P.seccion_modelos(ctx)"),
    md("## 6b. Focalización por cobertura, umbral de prevalencia y calibración (clasificación de PE, test set)"),
    code("ctx = P.seccion_focalizacion(ctx)"),
    md("## 7. Validación con el panel rotativo (4.5, opcional)"),
    code("ctx = P.seccion_panel(ctx)"),
    md("## 8. Serie 2004-2024 (4.6, opcional)"),
    code("ctx = P.seccion_serie(ctx)"),
    md("## 9. Tests (pytest) y validaciones"),
    code("ctx = P.seccion_tests(ctx)"),
    md("## 10. Exportación: manifiesto, JSON, bases parquet y ZIP de resultados"),
    code("""
ruta_zip = P.seccion_exportar(ctx)
if EN_COLAB:
    from google.colab import files
    files.download(str(ruta_zip))
"""),
    md("### (Opcional) Copiar el ZIP a Google Drive"),
    code("""
COPIAR_A_DRIVE = False
if EN_COLAB and COPIAR_A_DRIVE:
    import shutil
    from google.colab import drive
    drive.mount("/content/drive")
    destino = Path("/content/drive/MyDrive/resultados_paper_NE")
    destino.mkdir(parents=True, exist_ok=True)
    shutil.copy(ruta_zip, destino / Path(ruta_zip).name)
    print("Copiado a", destino)
"""),
]

nb = {"cells": CELDAS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}, "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"celda-{i:02d}"
RUTA.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("Escrito", RUTA)
