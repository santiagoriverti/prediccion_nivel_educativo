# Instrucciones del proyecto — prediccion_nivel_educativo

Código del paper "Educational Attainment and Educational Poverty in Argentine
Households: An Age-Adjusted Index and Machine Learning Approach" (EPH, INDEC).
Rechazado en Education Economics; se rediseñó el índice (componente adulto IEA,
componente infantil ITE, privación estilo Alkire-Foster) para reenviarlo a una
revista de medición (p. ej. Social Indicators Research).

## Convenciones

- **Comentarios y commits en español.** Banners `# ====` / `# ----`.
- **NUNCA agregar `Co-Authored-By: Claude`** ni otra atribución de Claude en
  commits o PRs. Todos los commits van solo con el usuario Santiago Riverti.
- Todo número que vaya al paper sale del ZIP de resultados
  (`resultados_paper_AAAAMMDD.zip`, carpeta `outputs/`). Nada se tipea a mano.
- No inventar valores oficiales (canastas, códigos): si falta un insumo, el
  pipeline falla con un mensaje claro.
- Este archivo y `.claude/memoria.md` están versionados. Los scripts
  operativos de `.claude/` (push.ps1, runner, logs) son solo locales,
  excluidos vía `.git/info/exclude`.

## Estructura

- `src/nivel_educativo/` — paquete con módulos chicos y testeables:
  `config` (todos los parámetros y supuestos), `descarga` (pyeph + caché
  parquet en `data_cache/`), `limpieza`, `escolaridad`, `agregacion`,
  `privacion`, `construccion` (arma bases persona y hogar), `legacy` (réplica
  del NE viejo y efecto de cada corrección), `pobreza_ingresos`, `ponderados`,
  `descriptivos`, `sensibilidad`, `modelos`, `panel`, `serie`, `ejemplo`,
  `reportes` (Exportador), `manifiesto`, `validacion`, `pipeline`
  (una función por sección del notebook). Agregados v2: `bootstrap` (IC por
  bootstrap de hogares), `focalizacion` (cobertura, umbral de prevalencia y
  calibración de los clasificadores ya entrenados) y `notacion` (traduce
  etiquetas a la notación del paper —AEA, STI, HEI, ADep, CDep, ED— al
  exportar tablas y figuras; las claves del JSON no cambian).
- Regla de los agregados: no cambiar índices, muestra, SEED ni modelos. El
  pipeline compara todos los escalares contra
  `scripts/legacy/resultados_clave_20261217.json` y lo anota en `validaciones.txt`.
- `scripts/pipeline_paper.ipynb` — notebook orquestador corto (Colab-ready).
  Se genera con `python scripts/generar_notebook.py` (no editar el .ipynb a mano).
- `scripts/legacy/` — notebooks y outputs de la versión anterior (no se borran).
- `tests/` — pytest (mapeo de escolaridad y agregaciones sobre casos sintéticos).
- `data/` — insumos oficiales versionados: `canastas_4T2024.csv` (CBA/CBT
  INDEC vía SSPM) y `adulto_equivalente.csv` (Metodología INDEC 22).
- `document/` — diseños de registro EPH 4T2023 y 4T2024 y notas metodológicas.
- `outputs/` y `data_cache/` — generados, no versionados.

## Cómo correr

- Tests: `python -m pytest -q tests`
- Pipeline completo local: ejecutar `scripts/pipeline_paper.ipynb` (Run all) o
  con nbclient. Escribe `outputs/` y `resultados_paper_AAAAMMDD.zip` en la raíz.
- En Windows usar `$env:PYTHONUTF8='1'`.

## Cómo pushear desde esta máquina

Ejecutar el script local `.claude/push.ps1` (no versionado; es
autodocumentado). El push directo con `git push` falla por una
credencial vencida del Credential Manager.

## Estado y pendientes

Ver `.claude/memoria.md`.
