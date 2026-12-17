# Educational Attainment and Educational Poverty in Argentine Households

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/santiagoriverti/prediccion_nivel_educativo/blob/main/scripts/pipeline_paper.ipynb)

Code for the paper *"Educational Attainment and Educational Poverty in Argentine
Households: An Age-Adjusted Index and Machine Learning Approach"*. It uses
microdata from INDEC's **Permanent Household Survey (EPH), 2024 Q4**, downloaded
automatically with [`pyeph`](https://pyeph.readthedocs.io/).

The whole analysis runs end to end from a single notebook and exports **one ZIP
file with every table, figure and number cited in the paper**, plus a manifest.

---

## ▶️ Quick start (Google Colab)

1. Click the **Open in Colab** badge above.
2. Choose **Runtime → Run all**. The first cell clones this repository
   (branch `main`), installs the pinned dependencies from `requirements.txt`
   and adds `src/` to the Python path.
3. When the run finishes, the last cell builds
   **`resultados_paper_YYYYMMDD.zip`** in the repository root
   (`/content/prediccion_nivel_educativo/`) and downloads it automatically.
   An optional cell copies it to Google Drive (`COPIAR_A_DRIVE = True`).

**Approximate run time:** about 35 minutes on a 4-core laptop with the EPH
files already cached (models ≈ 31 min, 2004–2024 series ≈ 2.5 min, everything
else < 1 min). On a free Colab runtime (2 vCPUs) expect roughly 70–90 minutes,
including about 10 minutes to download the ~80 EPH quarters for the series.
Most of the time goes to the nested cross-validation of Random Forest and
XGBoost.

The two optional modules can be switched off in the configuration cell:
`config.RUN_PANEL` (rotating-panel validation) and `config.RUN_SERIE`
(2004–2024 series, which downloads ~80 quarters the first time).

---

## 🧮 The redesigned index

The previous version averaged an age-adjusted ratio over **all** household
members, so children (whose ratio is close to 1) mechanically pushed the index
up and contaminated its age gradient. The new index separates the two
populations and makes every aggregation choice explicit:

| Component | Population | Definition |
|---|---|---|
| Years of schooling (`ANIOS_ESC`) | every person | Formal years from grade 1, built from `CH10`, `CH12`, `CH13`, `CH14` with level durations set in `config.py` |
| **Adult education index (`IEA`, main)** | adults 25+ (robustness: 30+) | `min(1, years / 12)` (fixed norm) or `min(1, years / cohort norm)` (compulsory schooling by birth cohort: Laws 1420, 24.195 and 26.206), averaged over the adults of the household. Alternatives: median, geometric mean, max, min, head & spouse, OECD-modified weights |
| **School trajectory index (`ITE`)** | children 6–17 | 1 if the child attends school without being 2+ grades behind, 0 otherwise; household mean |
| Composite (`IEH`) | household | `w·IEA + (1−w)·ITE`, `w ∈ {1, 0.7, 0.5}`; `IEA` when there are no children |
| **Educational deprivation (`PE_NUEVA`)** | household | Alkire–Foster style union of *no adult 25+ completed secondary school* and *some child 6–17 does not attend or is 2+ grades behind* |
| `NE_LEGACY` | members aged 2+ | the previous index, with all coding errors fixed, kept for comparison |

Note: with the fixed norm, `IEA < 1` means that **at least one** adult has not
completed secondary school. The literal "on average adults did not complete
secondary school" is reported as `PE_ANIOS_PROM` (mean adult years < 12).

Coding errors fixed with respect to the previous version: the household key is
now `CODUSU + NRO_HOGAR`; the denominator counts only members with valid data;
`CH14 = 98/99` and `CH12 = 9` are missing instead of being given maximal
schooling; no `clip`, but range asserts; no data leakage; a single `SEED`;
survey weights (`PONDERA`, `PONDIH`) in every descriptive statistic; income
non-response treated as missing instead of zero income. The effect of each fix
is quantified in `tablas/cambios_ne_por_correccion`.

---

## 📦 Contents of the results ZIP (`outputs/`)

| Path | Content |
|---|---|
| `00_LEEME.md` | Manifest (Spanish): every file, the paper section it feeds, exact index definitions, methodological decisions, **assumptions to be validated by the author** and the changes with respect to the previous version |
| `resultados_clave.json` | Every citable scalar (N, means, shares, metrics, correlations, reclassification rates, income-poverty cross-tabs…), 4 decimals |
| `config_ejecucion.json` | Period, SEED, all parameters, package versions, commit hash, date and time |
| `validaciones.txt` | N of households and persons at every step, key uniqueness, special-code counts, years-of-schooling × `NIVEL_ED` cross-tab, index ranges, pytest result |
| `diccionario_variables.csv` | Variable, definition, EPH source and construction |
| `tablas/` | Every table as `.csv` (unrounded) and `.tex` (booktabs, English labels, 3 decimals, suggested `\caption` and `\label`) |
| `figuras/` | PNG figures at 300 dpi with English labels |
| `datos/base_hogar_final.parquet` | One row per household with all indices, flags and predictors |
| `datos/base_persona_final.parquet` | One row per person with years of schooling, individual IEA/ITE and flags |

Main analyses: weighted descriptives and a composition decomposition of the old
age gradient (4.1); sensitivity of the aggregation (Spearman/Kendall matrices,
reclassification rates, agglomerate-ranking stability, adult age cut-off,
tertiary duration, incomplete-household rule) (4.2); value added with respect to
INDEC income poverty (4.3); predictive models with and without income — Ridge,
LASSO, Elastic Net, Random Forest, SVR/SVM, XGBoost, KNN, Logit — with nested CV,
HC1 inference, odds ratios per SD, average marginal effects, SHAP and ROC/PR
curves (4.4); test–retest stability in the rotating panel (4.5); and the
2004–2024 series flagged for INDEC's 2007–2015 caution note (4.6).

Additions (v2): two more synthetic households (C and D) that isolate the
composition bias of the old index; sensitivity of the cohort-norm variant to
shifting the birth-year cut-offs by ±1–2 years; approximate 95% confidence
intervals from a household bootstrap (1,000 replicates; the public EPH files do
not include the design's clusters and strata, so they likely understate the
variance); and targeting metrics for the deprivation classifiers (recall,
precision and lift at 10–40% coverage, compared with targeting by lowest per
capita income), the prevalence-matching threshold and calibration curves.

**Notation.** Tables and figures use the paper's notation: AEA (adult educational
attainment, `IEA` in the code), STI (school trajectory index, `ITE`), HEI
(composite, `IEH`), ADep / CDep (adult / child deprivation), ED (educational
deprivation, union or intersection) and NE (legacy). The keys of
`resultados_clave.json` keep the internal names; the full mapping is in
`00_LEEME.md`.

---

## 📁 Project structure

```text
├── scripts/
│   ├── pipeline_paper.ipynb        # orchestrator notebook (Colab-ready)
│   ├── generar_notebook.py         # regenerates the notebook
│   └── legacy/                     # notebooks and outputs of the previous version
├── src/nivel_educativo/            # package: config, descarga, limpieza, escolaridad,
│                                   # agregacion, privacion, pobreza_ingresos, modelos,
│                                   # sensibilidad, reportes, ... (one small module each)
├── tests/                          # pytest: schooling mapping and household aggregation
├── data/                           # official inputs (INDEC baskets, adult-equivalent table)
├── document/                       # EPH record layouts (2023Q4, 2024Q4) and notes
└── requirements.txt                # pinned versions
```

---

## 💻 Run locally

```bash
git clone https://github.com/santiagoriverti/prediccion_nivel_educativo.git
cd prediccion_nivel_educativo
python -m venv .venv            # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
python -m pytest -q tests
jupyter notebook scripts/pipeline_paper.ipynb   # then Run all
```

EPH microdata are cached in `data_cache/` (git-ignored) and are never exported.
Results go to `outputs/` and `resultados_paper_YYYYMMDD.zip`.
