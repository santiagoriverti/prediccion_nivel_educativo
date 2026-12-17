# Memoria del proyecto — prediccion_nivel_educativo

Última actualización: 2026-12-17 (rediseño completo del índice y del pipeline
en la rama `rediseno-indice`, para el reenvío del paper a una revista de
medición tras el rechazo en Education Economics).

---

## ⭐ ESTADO ACTUAL / HANDOFF (leer esto primero)

**Qué es:** repo del paper "Educational Attainment and Educational Poverty in
Argentine Households: An Age-Adjusted Index and Machine Learning Approach",
con datos EPH (INDEC). Repo público:
https://github.com/santiagoriverti/prediccion_nivel_educativo.
Local: `C:\Users\sriverti\Desktop\INECO\Repositorios\prediccion_nivel_educativo`.

**Estructura nueva (desde 2026-12-17):**
- Paquete `src/nivel_educativo/`: `config` (parámetros, SEED, supuestos,
  tablas de duración, normas por cohorte), `descarga` (pyeph + caché parquet
  en `data_cache/`, con fallback latin-1 para 2011–2013), `limpieza`,
  `escolaridad` (años de escolaridad, IEA individual, ITE, IEAE legacy),
  `agregacion`, `privacion`, `construccion`, `legacy` (réplica exacta del NE
  viejo + tabla de correcciones paso a paso), `ponderados`, `validacion`,
  `pobreza_ingresos` (metodología INDEC, canastas en `data/`), `descriptivos`,
  `sensibilidad`, `modelos`, `panel`, `serie`, `ejemplo`, `manifiesto`,
  `reportes`, `pipeline` (funciones por sección).
- Notebook orquestador: `scripts/pipeline_paper.ipynb` (generado por
  `scripts/generar_notebook.py`; editar el generador, no el .ipynb a mano).
  Notebooks viejos en `scripts/legacy/` y sus outputs en
  `scripts/legacy/outputs_version_anterior/`.
- Tests: `tests/` (pytest, hogares sintéticos). El pipeline corre pytest y
  falla si algo no pasa.
- Salidas: `outputs/` (no versionado) + ZIP `resultados_paper_AAAAMMDD.zip`
  en la raíz (no versionado). El ZIP trae `00_LEEME.md` con la lista de
  SUPUESTOS A VALIDAR y los cambios cuantificados respecto de la versión vieja.
- Insumos oficiales versionados: `data/canastas_4T2024.csv` (CBA/CBT por
  región, datos.gob.ar SSPM), `data/adulto_equivalente.csv` (Metodología
  INDEC 22), `document/EPH_registro_4T2023.pdf` y `EPH_registro_4T2024.pdf`.

**Índices:** NE_LEGACY (corregido), IEA (adultos 25+, norma fija
min(1, años/12); variantes de cohorte, años, mediana, geométrica, máx, mín,
jefe/cónyuge, OCDE), ITE (niños 6–17, rezago ≥ 2), IEH (w ∈ {1, .7, .5}),
privaciones Alkire–Foster (PRIV_ADULTA, PRIV_INFANTIL, PE_NUEVA unión /
intersección).

**Valores de verificación (4T2024, SEED 42, corrida local 2026-12-17, ~34 min):**
- 16.511 hogares; muestra principal 15.572; NE_LEGACY 15.948 (media 0.7549).
- IEA medio ponderado 0.8780; PE_NUEVA 0.2442; PRIV_ADULTA 0.2297.
- XGB regresión IEA (con ingreso): R² CV 0.2797 ± 0.0167, test 0.2916.
- XGB clasificación PE_NUEVA (con ingreso): accuracy CV 0.7683, AUC test 0.7890.
- Pobreza por ingresos: personas 37.8 %, hogares 28.2 %.
- Serie: faltan solo 2007T3, 2015T3, 2015T4, 2016T1 (2012T2 tenía un hogar
  con dos jefes; ahora variables del jefe = NaN y se cuenta en validaciones).

**Agregados v2 (rama `agregados-v2`, 2026-12-17):** hogares C y D en el
ejemplo (IEA 7/12 ambos; NE legacy 0.5217 vs 0.7698), sensibilidad de cortes de
cohorte (±1-2 años: reclasifica 0.8-1.4 %), IC por bootstrap de hogares (1.000
réplicas, aproximados: sin conglomerados/estratos), focalización por cobertura
y calibración de PE_NUEVA (recall XGB al 25 %: 0.516 con ingreso, 0.482 sin
ingreso, regla IPCF 0.351) y notación del paper en tablas/figuras. Escalares
de v1 comparados contra `scripts/legacy/resultados_clave_20261217.json`.

**Hallazgos de diseño a discutir con el autor:**
- Con la norma fija, "IEA medio < 1" equivale a "al menos un adulto sin
  secundaria completa", no a "en promedio no completaron". Por eso se agregó
  PE_ANIOS_PROM (años medios < 12) y un test que fija la equivalencia.
- La mediana ponderada del IEA es 1.0 → umbral mediana = umbral absoluto.
- Terciario de 3 años no cambia el IEA (la norma fija topea en 12).
- No respuesta de ingresos (4.213 hogares, PONDIH = 0) → NaN, no cero.

**Operativa:** push con `.claude/push.ps1` (git push directo falla por
credencial vencida). Commits SIEMPRE sin Co-Authored-By. `.claude/push.ps1`,
`_run_nb.py`, `run_log.txt` y `pyeph/` excluidos vía `.git/info/exclude`;
`CLAUDE.md` y `.claude/memoria.md` sí versionados. Python local 3.14; usar
`PYTHONUTF8=1` y `MPLBACKEND=Agg` para correr el notebook headless (nbclient).
pyeph guarda su caché de zips dentro de site-packages (`pyeph/.db`).

---

## Historia anterior (versión rechazada del paper, hasta 2026-06-11)

- Notebook único `scripts/prediccion_nivel_educativo.ipynb` (hoy en
  `scripts/legacy/`). 8 predictores + FE de región; NE = IEAE promedio del
  hogar; PE = NE < mediana (τ = 0.783); n = 15.906 hogares (2024T4).
- Valores de referencia viejos: XGB regresión R² test 0.3665, CV 10-fold
  0.3490 ± 0.0284; clasificación XGB accuracy test 0.7053, CV 0.7293;
  AUC XGB 0.7812; Logit OR ANALFABET 0.91.
- Problemas que motivaron el rediseño: clave de hogar sin NRO_HOGAR,
  denominadores inconsistentes, CH14 98/99 y CH12 = 9 tratados como valores,
  clip y filtro NE ≤ 1 que ocultaban errores, ingresos con no respuesta como
  cero, NE mecánicamente sesgado por la composición etaria (niños con IEAE = 1).
- Historia git purgada de atribución de Claude (2026-06-11).
