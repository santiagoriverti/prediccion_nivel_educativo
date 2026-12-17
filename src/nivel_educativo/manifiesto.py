# ============================================================
# Manifiesto (00_LEEME.md) y diccionario de variables
# ============================================================
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd

from . import config

# ------------------------------------------------------------
# Diccionario de variables construidas
# ------------------------------------------------------------
_DIC = {
    # --- persona ---
    "ANIOS_ESC": ("persona", "Años de educación formal desde 1.er grado (el jardín no suma)",
                  "CH10, CH12, CH13, CH14", "Inicio del nivel + min(CH14, duración - 1) si asiste o no completó; "
                  "inicio + duración si completó; 0 si nunca asistió o es menor de 2; NaN en 98/99/CH12 = 9/inconsistentes"),
    "GRADO_CURSA": ("persona", "Grado acumulado que cursa (solo asistentes)", "CH10, CH12, CH14",
                    "Inicio del nivel + min(CH14, duración - 1) + 1; jardín = 0"),
    "SEC_COMPLETA": ("persona", "Completó la secundaria (1/0)", "CH12, CH13",
                     "Secundario o polimodal completo, o cursa/cursó nivel superior"),
    "PRIM_COMPLETA": ("persona", "Completó la primaria (1/0)", "CH12, CH13, CH14",
                      "Primario completo, EGB con 7+ años aprobados o cualquier nivel posterior"),
    "IEA_FIJA_IND": ("persona", "IEA individual, norma fija", "CH06 y ANIOS_ESC", "min(1, ANIOS_ESC / 12)"),
    "IEA_COHORTE_IND": ("persona", "IEA individual, norma por cohorte", "ANO4, CH06, ANIOS_ESC",
                        "min(1, ANIOS_ESC / norma obligatoria de la cohorte de nacimiento ANO4 - CH06)"),
    "NORMA_COHORTE": ("persona", "Años obligatorios de la cohorte (7, 9 o 12)", "ANO4 - CH06", "config.NORMAS_COHORTE"),
    "ANIO_NAC": ("persona", "Año de nacimiento aproximado", "ANO4, CH06", "ANO4 - CH06"),
    "ES_NINO": ("persona", "Chico de 6 a 17 años (1/0)", "CH06", "6 <= CH06 <= 17"),
    "GRADO_ESPERADO": ("persona", "Grado esperado por edad", "CH06", "CH06 - 5"),
    "ATRASO": ("persona", "Atraso escolar en años", "CH06, CH10, CH12, CH14", "GRADO_ESPERADO - GRADO_CURSA"),
    "REZAGO": ("persona", "Rezago (atraso >= 2) entre asistentes", "idem", "ATRASO >= 2"),
    "ITE_BIN_IND": ("persona", "Trayectoria escolar binaria", "CH10 y GRADO_CURSA",
                    "1 si asiste sin rezago o completó la secundaria; 0 si no asiste o tiene rezago"),
    "ITE_CONT_IND": ("persona", "Trayectoria escolar continua", "idem",
                     "Asistentes: min(1, (grado + 1) / esperado); no asistentes: min(1, años / esperado)"),
    "EDA_ESC": ("persona", "Escolaridad alcanzada del índice viejo", "CH06, CH10, ANIOS_ESC",
                "5 + ANIOS_ESC; 2-6 años: CH06; nunca asistió con 7+: 0"),
    "EDA_ESP": ("persona", "Escolaridad esperada del índice viejo", "CH06", "min(CH06, 23)"),
    "IEAE": ("persona", "Índice educativo ajustado por edad (viejo, corregido)", "EDA_ESC, EDA_ESP",
             "min(1, EDA_ESC / EDA_ESP); solo personas de 2+ años"),
    "LEG_RELEVANTE": ("persona", "Persona relevante para NE_legacy (2+ años)", "CH06", "CH06 >= 2"),
    "ES_ADULTO": ("persona", "Adulto de la población objetivo (25+)", "CH06", "CH06 >= 25"),
    # --- hogar ---
    "IEA": ("hogar", "Índice Educativo Adulto (PRINCIPAL)", "Adultos 25+", "Media aritmética de IEA_FIJA_IND"),
    "ITE": ("hogar", "Índice de Trayectoria Escolar", "Chicos 6-17", "Media de ITE_BIN_IND; NaN si no hay chicos"),
    "ITE_CONT": ("hogar", "ITE continuo", "Chicos 6-17", "Media de ITE_CONT_IND"),
    "NE_LEGACY": ("hogar", "NE de la versión anterior, corregido", "Miembros 2+", "Media de IEAE de los miembros relevantes con dato"),
    "IEH_W100": ("hogar", "Índice compuesto, w = 1", "IEA, ITE", "w IEA + (1 - w) ITE; IEA si no hay chicos"),
    "IEH_W070": ("hogar", "Índice compuesto, w = 0,7", "IEA, ITE", "idem"),
    "IEH_W050": ("hogar", "Índice compuesto, w = 0,5", "IEA, ITE", "idem"),
    "PRIV_ADULTA": ("hogar", "Privación adulta: ningún adulto 25+ completó la secundaria", "SEC_COMPLETA", "1 - max(SEC_COMPLETA)"),
    "PRIV_ADULTA_PRIM": ("hogar", "Privación adulta (variante): ningún adulto completó la primaria", "PRIM_COMPLETA", "1 - max(PRIM_COMPLETA)"),
    "PRIV_INFANTIL": ("hogar", "Privación infantil: algún chico 6-17 no asiste o tiene rezago", "ITE_BIN_IND", "min(ITE_BIN_IND) == 0"),
    "PE_NUEVA": ("hogar", "Privación educativa (unión, PRINCIPAL)", "PRIV_ADULTA, PRIV_INFANTIL", "max(PRIV_ADULTA, PRIV_INFANTIL); sin chicos = PRIV_ADULTA"),
    "PE_NUEVA_INTER": ("hogar", "Privación educativa (intersección)", "idem", "min(...); sin chicos = 0"),
    "PE_NUEVA_PRIM": ("hogar", "Unión con la variante de primaria", "idem", "max(PRIV_ADULTA_PRIM, PRIV_INFANTIL)"),
    "PE_IEA_ABS": ("hogar", "Pobreza educativa por umbral absoluto (principal): al menos un adulto 25+ sin secundaria completa",
                   "IEA", "IEA < 1"),
    "PE_IEA_MEDIANA": ("hogar", "Pobreza educativa por umbral de mediana", "IEA", "IEA < mediana ponderada de IEA"),
    "PE_IEA": ("hogar", "Pobreza educativa por umbral continuo (principal = absoluto)", "IEA", "= PE_IEA_ABS"),
    "PE_ANIOS_PROM": ("hogar", "Pobreza educativa literal: en promedio los adultos 25+ no completaron la secundaria",
                      "ANIOS_AD_MEDIA", "ANIOS_AD_MEDIA < 12"),
    "MUESTRA_PRINCIPAL": ("hogar", "Hogar en la muestra analítica principal", "-",
                          "Tiene adultos 25+ y componentes adulto e infantil completos"),
    "N_ADULTOS": ("hogar", "Adultos 25+", "CH06", "conteo"), "N_ADULTOS_VALIDOS": ("hogar", "Adultos 25+ con dato", "", "conteo"),
    "ADULTOS_INCOMPLETO": ("hogar", "Falta el dato educativo de algún adulto", "", "flag"),
    "N_NINOS": ("hogar", "Chicos 6-17", "CH06", "conteo"), "N_NINOS_VALIDOS": ("hogar", "Chicos 6-17 con dato", "", "conteo"),
    "NINOS_INCOMPLETO": ("hogar", "Falta el dato de trayectoria de algún chico", "", "flag"),
    "N_LEG": ("hogar", "Miembros de 2+ años", "CH06", "conteo"),
    "N_LEG_VALIDOS": ("hogar", "Miembros de 2+ años con dato (denominador de NE_legacy)", "", "conteo"),
    "n_miembros_validos": ("hogar", "Miembros relevantes con dato educativo (= N_LEG_VALIDOS)", "", "conteo"),
    "LEG_INCOMPLETO": ("hogar", "Falta el dato de algún miembro de 2+ años", "", "flag"),
    "SIN_ADULTOS": ("hogar", "Hogar sin adultos 25+", "", "flag"), "SIN_NINOS": ("hogar", "Hogar sin chicos 6-17", "", "flag"),
    "EDAD_MEDIA_ADULTOS": ("hogar", "Edad media de los miembros de 18+", "CH06", "media"),
    "PROP_MENORES18": ("hogar", "Proporción de menores de 18", "CH06", "sobre IX_TOT"),
    "PROP_MENORES6": ("hogar", "Proporción de menores de 6", "CH06", "sobre IX_TOT"),
    "PROP_65MAS": ("hogar", "Proporción de 65+", "CH06", "sobre IX_TOT"),
    "JEFE_MUJER": ("hogar", "Jefa de hogar mujer", "CH03 = 1, CH04", "1/0"),
    "JEFE_EDAD": ("hogar", "Edad del jefe/a", "CH03 = 1, CH06", ""),
    "HAC": ("hogar", "Personas por habitación para dormir", "IX_TOT, II2", "IX_TOT / II2 (NaN si II2 fuera de 1-50)"),
    "PERSONAS_TAREAS": ("hogar", "Miembros distintos que hacen o ayudan en tareas domésticas", "VII1_*, VII2_*", "valores 1-50 distintos"),
    "INDICE_CARGA_COMPARTIDA": ("hogar", "Proporción de miembros que colaboran en tareas", "VII*, IX_TOT", "PERSONAS_TAREAS / IX_TOT"),
    "FEM": ("hogar", "Proporción de mujeres entre los de 18+", "CH04", ""),
    "DESOCUP": ("hogar", "Proporción de desocupados entre los de 18+", "ESTADO = 2", ""),
    "PROP_JUBILADOS": ("hogar", "Proporción de jubilados/pensionados entre los de 18+", "CAT_INAC = 1", ""),
    "PROP_ESTUDIANTES": ("hogar", "Proporción de estudiantes (inactivos) entre los de 18+", "CAT_INAC = 3", ""),
    "PROP_EXTRANJEROS": ("hogar", "Proporción de nacidos en otro país entre los de 18+", "CH15 en 4 o 5", ""),
    "ANALFABET": ("hogar", "Proporción que no sabe leer y escribir entre los de 10+ (solo robustez)", "CH09 = 2", ""),
    "EDA": ("hogar", "Edad media de todos los miembros (predictor viejo; solo descriptivos)", "CH06", ""),
    "N_NINOS_6_17": ("hogar", "Chicos 6-17", "CH06", "conteo"),
    "N_MIEMBROS_REG": ("hogar", "Registros individuales del hogar", "", "conteo"),
    "NR_INGRESO": ("hogar", "No respuesta de ingresos", "DECIFR/DECCFR = 12 o ITF/IPCF = -9", "ingresos = NaN"),
    "AE_HOGAR": ("hogar", "Unidades de adulto equivalente del hogar", "CH04, CH06", "suma de la tabla INDEC"),
    "CBA_AE": ("hogar", "CBA regional por adulto equivalente (promedio oct-dic 2024)", "data/canastas_4T2024.csv", ""),
    "CBT_AE": ("hogar", "CBT regional por adulto equivalente (promedio oct-dic 2024)", "data/canastas_4T2024.csv", ""),
    "CBA_HOGAR": ("hogar", "Línea de indigencia del hogar", "", "CBA_AE x AE_HOGAR"),
    "CBT_HOGAR": ("hogar", "Línea de pobreza del hogar", "", "CBT_AE x AE_HOGAR"),
    "POBRE_ING": ("hogar", "Pobre por ingresos", "ITF", "ITF < CBT_HOGAR (NaN si no respuesta)"),
    "INDIGENTE_ING": ("hogar", "Indigente por ingresos", "ITF", "ITF < CBA_HOGAR"),
    "IDHOGAR": ("hogar", "Identificador de hogar", "CODUSU, NRO_HOGAR", "CODUSU_NRO_HOGAR"),
}
for _pref, _nom in [("IEA_FIJA", "IEA norma fija"), ("IEA_COH", "IEA norma por cohorte"), ("ANIOS_AD", "Años de escolaridad de adultos")]:
    for _a, _d in [("MEDIA", "media aritmética"), ("MEDIANA", "mediana"),
                   ("GEOM", f"media geométrica: exp(mean(log(x + eps))) - eps, eps = {config.PARAMETROS.eps_geometrica}"),
                   ("MAX", "máximo (adulto más educado, Basu y Foster 1998)"), ("MIN", "mínimo"),
                   ("JEFECONY", "media de jefe/a y cónyuge (CH03 en 1 y 2) si son 25+"),
                   ("OCDE", "media ponderada OCDE modificada: 1 al primer adulto (jefe/a si es 25+), 0,5 al resto")]:
        _DIC.setdefault(f"{_pref}_{_a}", ("hogar", f"{_nom}, agregación {_a.lower()}", "Adultos 25+", _d))
_FIELD_FLAGS = {
    "FLAG_CH14_98": "CH14 = 98 (educación especial)", "FLAG_CH14_99": "CH14 = 99 (Ns./Nr.)",
    "FLAG_CH12_ESPECIAL": "CH12 = 9 (educación especial)", "FLAG_CH12_NSNR": "CH12 = 99",
    "FLAG_CH13_NSNR": "No asiste y CH13 Ns./Nr.", "FLAG_CH10_NSNR": "CH10 Ns./Nr.",
    "FLAG_INCONSISTENTE": "Combinación inconsistente CH10/CH12/CH13/CH14",
    "FLAG_CH14_EXCEDE_DURACION": "Nivel incompleto con CH14 >= duración (se acota)",
    "FLAG_FINALIZO_Y_ASISTE": "Asiste con CH14 vacío y CH13 = 1", "FLAG_ESC_FALTANTE": "ANIOS_ESC faltante",
    "FLAG_IEAE_TOPE": "EDA_ESC > EDA_ESP (tope en 1 del índice viejo)",
}
for _f, _d in _FIELD_FLAGS.items():
    _DIC[_f] = ("persona", f"Flag: {_d}", "CH10-CH14", "1/0")


def diccionario(base: pd.DataFrame, per: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for nivel, df in [("hogar", base), ("persona", per)]:
        for c in df.columns:
            if c in _DIC:
                n, d, f, k = _DIC[c]
            else:
                n, d, f, k = nivel, "Variable original de la EPH", c, "Ver diseño de registro EPH 4T2024 (document/)"
            filas.append({"base": nivel, "variable": c, "definicion": d, "fuente_EPH": f, "construccion": k})
    return pd.DataFrame(filas)


# ------------------------------------------------------------
# Manifiesto
# ------------------------------------------------------------
VERSION_ANTERIOR = OrderedDict([
    ("N hogares", "15.906"), ("NE medio (sin ponderar)", "0,7535 (paso 0 de la tabla de correcciones)"),
    ("Mediana NE / umbral tau", "0,783"),
    ("XGBoost regresión NE: R2 test / CV 10 folds", "0,3665 / 0,3490 ± 0,0284"),
    ("XGBoost clasificación (NE < 0,783): accuracy / F1 test", "0,7053 / 0,7069"),
    ("AUC XGB / RF / SVM / Logit / KNN", "0,7812 / 0,7706 / 0,7544 / 0,7307 / 0,6980"),
])


def _v(exp, clave, fmt="{:.4f}"):
    v = exp.claves.get(clave)
    if v is None:
        return "n/d"
    return fmt.format(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def _rango(exp, prefijo, sufijo):
    v = [x for k, x in exp.claves.items() if k.startswith(prefijo) and k.endswith(sufijo)
         and not k.startswith(prefijo + "0_") and isinstance(x, (int, float))]   # excluye el caso base
    return (min(v), max(v)) if v else (float("nan"), float("nan"))


def _agregados_v2(a, exp, ctx):
    """Sección 'Agregados v2' y tabla de equivalencias de notación."""
    from .notacion import EQUIVALENCIAS
    a("## 3b. Notación del paper (tablas y figuras)\n")
    a("Todas las tablas (.csv y .tex) y figuras usan la notación del paper. Las **claves** de `resultados_clave.json` "
      "y los nombres de columnas de las bases parquet conservan los nombres internos del pipeline.\n")
    a("| Pipeline (código, claves JSON, parquet) | Paper (tablas y figuras) |")
    a("|---|---|")
    for i, e in EQUIVALENCIAS:
        a(f"| `{i}` | {e} |")
    a("")

    a("## 3c. Agregados v2\n")
    a("Agregados sobre el pipeline sin cambiar ningún índice, la muestra, la SEED ni los modelos: todos los escalares "
      "de la versión anterior se comparan contra `scripts/legacy/resultados_clave_20261217.json` en `validaciones.txt`.\n")

    a("### 1. Hogares C y D del ejemplo ilustrativo (sección de medición)\n")
    a("C: dos adultos de 38 y 40 años con primaria completa, sin hijos. D: los mismos adultos más tres hijos de 6, 9 y "
      "12 años en 1.er, 4.º y 7.º grado sin rezago (CH14 = 0, 3 y 6; no hizo falta ajustar CH14). Se calculan con el "
      "mismo código que A y B (`tablas/ejemplo_ilustrativo`, `tablas/ejemplo_ilustrativo_personas`, claves "
      "`ejemplo_hogarC_*` / `ejemplo_hogarD_*`).\n")
    a("| | Hogar C | Hogar D |")
    a("|---|---:|---:|")
    for et, k in [("IEA (AEA)", "IEA (main: fixed norm, mean)"), ("NE legacy", "NE legacy"),
                  ("ITE (STI)", "School trajectory index (ITE)"), ("IEH w = 0,7 (HEI)", "IEH, w = 0.7"),
                  ("PRIV_ADULTA (ADep)", "Adult deprivation"), ("PE_NUEVA (ED union)", "Educational deprivation (union)")]:
        a(f"| {et} | {_v(exp, f'ejemplo_hogarC_{k}')} | {_v(exp, f'ejemplo_hogarD_{k}')} |")
    a("\nCómo leerlo: los dos hogares tienen exactamente los mismos adultos, así que su logro educativo adulto es "
      "idéntico (IEA = 7/12). El NE viejo de D es mucho más alto solo porque los chicos con trayectoria normal tienen "
      "IEAE cercano a 1 y suben el promedio del hogar: es el sesgo de composición que motiva el índice nuevo. El ITE "
      "separa la trayectoria de los chicos (D = 1; C no tiene componente infantil).\n")

    a("### 2. Sensibilidad de los cortes de cohorte (4.2)\n")
    lo, hi = _rango(exp, "sens_cohorte_desplaz_", "_pct_reclasificados")
    sp_lo, sp_hi = _rango(exp, "sens_cohorte_desplaz_", "_spearman_vs_cohorte_base")
    a("Se recalcula `IEA_COH_MEDIA` desplazando los dos cortes internos de año de nacimiento (1983/1984 y 1993/1994) "
      "en −2, −1, +1 y +2 años (`tablas/sensibilidad_cortes_cohorte`, claves `sens_cohorte_desplaz_<m|p><k>_*`; "
      "`m` = negativo, `p` = positivo). Para cada desplazamiento: media ponderada, Spearman con la cohorte base y con "
      "el IEA principal, % de hogares con IEA_COH < 1, % reclasificados frente a la base (ponderado) y la media por "
      "tramo de edad de las personas. Un assert verifica que el IEA principal y la muestra no cambian.\n")
    a(f"Resultado (desplazamientos distintos de 0): la reclasificación frente a la cohorte base va de {lo:.2f} % a {hi:.2f} % y el Spearman con la base "
      f"de {sp_lo:.4f} a {sp_hi:.4f}. Cómo leerlo: si es baja, la elección exacta del año de corte no condiciona las "
      "conclusiones de la variante por cohorte; los cambios se concentran en los tramos 25-34 y 35-44, que son los "
      "nacidos cerca de los cortes.\n")

    a("### 3. Intervalos de confianza por bootstrap (4.1-4.3)\n")
    a(f"Bootstrap de hogares con {config.N_BOOTSTRAP} réplicas (SEED = {config.SEED}; `config.N_BOOTSTRAP`): se "
      "remuestrean hogares con reposición (cada hogar con todos sus miembros) y se recalcula cada estadístico ponderado "
      "(PONDERA; PONDIH para ingresos). IC del 95 % por percentiles y error estándar = desvío de las réplicas "
      "(`tablas/intervalos_confianza_bootstrap`, claves `ic95_<estadístico>_inf` / `_sup` / `_ee`). Un control "
      "verifica que la estimación puntual de cada estadístico reproduce la del pipeline.\n")
    a("**Advertencia:** la base pública de la EPH no trae los conglomerados ni los estratos del diseño muestral, así que "
      "estos intervalos son **aproximados**: no reflejan la correlación dentro de los conglomerados ni la "
      "estratificación y **probablemente subestiman la varianza** (los IC reales son más anchos). Conviene "
      "presentarlos como tales en el paper.\n")
    for et, k in [("IEA medio", "media_IEA"), ("PE_NUEVA", "prop_PE_NUEVA"), ("Pobreza por ingresos, personas (%)", "pobreza_personas"),
                  ("% de hogares con PE_NUEVA no pobres", "focal_PE_NUEVA_no_pobres"), ("Spearman IEA-IPCF", "spearman_IEA_IPCF")]:
        a(f"- {et}: IC 95 % [{_v(exp, f'ic95_{k}_inf')}, {_v(exp, f'ic95_{k}_sup')}]")
    a("")

    a("### 4. Focalización y calibración de la clasificación de PE_NUEVA (4.4)\n")
    a("Con prevalencia ≈ 27 % y umbral 0,5 los clasificadores tienen recall bajo, lo que no dice cuán útiles son para "
      "focalizar. Sobre el conjunto de test y con los modelos ya entrenados (sin reentrenar):\n")
    a("- **Cobertura** (`tablas/focalizacion_cobertura_con_ingreso`, `..._sin_ingreso`; figura "
      "`figuras/curva_focalizacion_pe_nueva.png`): se ordenan los hogares por riesgo predicho (SVM: puntaje de decisión) "
      "y se cubre el 10, 20, 25, 30 y 40 % de mayor riesgo. Recall = % de los privados cubiertos; precisión = % de "
      "privados entre los cubiertos; lift = precisión / prevalencia (1 = azar). La **regla de IPCF** cubre primero a los "
      "hogares de menor ingreso per cápita: compara directamente con focalizar por ingreso. Claves "
      "`focal_<especificación>_<modelo>_cob<k>_recall|precision|lift` y `focal_regla_ipcf_cob<k>_*`.")
    a("- **Umbral de prevalencia** (`tablas/umbral_prevalencia`): se marcan tantos hogares como privados hay; por "
      "construcción precisión = recall = F1. Claves `umbral_prev_<especificación>_<modelo>_*`.")
    a("- **Calibración** (`tablas/calibracion`, `tablas/calibracion_bins`, `figuras/calibracion_pe_nueva.png`): curva con "
      "10 bins por deciles de la probabilidad predicha (Logit, RF, XGBoost); pendiente (1 = calibrado; < 1 = "
      "predicciones demasiado extremas; > 1 = demasiado moderadas) e intercepto (0 = calibrado en promedio). Claves "
      "`calib_<especificación>_<modelo>_pendiente|intercepto`.\n")
    a(f"Resultado clave: al 25 % de cobertura, el recall de XGBoost es "
      f"{_v(exp, 'focal_con_ingreso_XGBoost_cob25_recall')} con ingreso y {_v(exp, 'focal_sin_ingreso_XGBoost_cob25_recall')} "
      f"sin ingreso, frente a {_v(exp, 'focal_regla_ipcf_cob25_recall')} con la regla de IPCF. Cómo leerlo: un modelo con "
      "variables sociodemográficas encuentra más hogares privados que focalizar por ingreso con la misma cobertura, "
      "aun sin usar el ingreso.\n")

    a("### 5. Notación del paper\n")
    a("Ver la sección 3b: tablas y figuras usan AEA, STI, HEI, ADep, CDep, ED y NE (legacy).\n")


def escribir_leeme(exp, ctx):
    p = config.PARAMETROS
    L = []
    a = L.append
    a(f"# Resultados del paper: índice educativo de hogares (EPH {config.TRIMESTRE}T{config.ANIO})\n")
    a("Esta carpeta es la **única fuente de números** para reescribir el artículo. Todo escalar citable está en "
      "`resultados_clave.json` (4 decimales); las tablas están en `tablas/` (.csv sin redondear y .tex con booktabs, "
      "etiquetas en inglés y 3 decimales) y las figuras en `figuras/` (PNG, 300 dpi). Las bases finales están en "
      "`datos/` (parquet). No se incluyen microdatos crudos de la EPH.\n")
    a(f"- Generado: ver `config_ejecucion.json` (commit, fecha, versiones de paquetes, SEED = {config.SEED}).")
    a(f"- Hogares EPH: {_v(exp, 'n_hogares_base_hogar', '{}')}; muestra analítica principal: "
      f"{_v(exp, 'n_hogares_muestra_principal', '{}')} hogares.")
    a(f"- Validaciones y N en cada paso de filtrado: `validaciones.txt`. Diccionario: `diccionario_variables.csv`.\n")

    a("## 1. Definiciones exactas de los índices\n")
    a("**Años de escolaridad por persona (`ANIOS_ESC`).** Años de educación formal desde 1.er grado (el jardín no suma). "
      f"Duraciones: primario {p.dur_primario}, EGB {p.dur_egb}, secundario {p.dur_secundario}, polimodal "
      f"{p.dur_polimodal}, terciario {p.dur_terciario}, universitario {p.dur_universitario}, posgrado {p.dur_posgrado}. "
      "Si asiste o no completó el nivel: años al inicio del nivel + min(CH14, duración − 1). Si completó: años al final "
      "del nivel. Nunca asistió: 0. CH14 = 98/99, CH12 = 9/99 y combinaciones inconsistentes: NaN con flag.\n")
    a(f"**Componente adulto (`IEA`, principal).** Población objetivo: adultos de {p.edad_adulto}+ (robustez: 30+). "
      f"Por persona: (a) norma fija `min(1, ANIOS_ESC / {p.norma_fija:g})` (12 = secundaria completa, esquema 7+5); "
      "(b) norma por cohorte `min(1, ANIOS_ESC / norma_cohorte)`, con año de nacimiento ANO4 − CH06; (c) años continuos. "
      "Al hogar, solo sobre los adultos: media aritmética (**principal**, `IEA`), mediana, geométrica "
      f"(`exp(mean(log(x + {p.eps_geometrica})) − {p.eps_geometrica}`), máximo (Basu y Foster, 1998), mínimo, "
      "jefe/cónyuge (CH03 en 1 y 2) y media ponderada con pesos OCDE modificados (1 al primer adulto, 0,5 al resto).\n")
    a(f"**Componente infantil (`ITE`).** Chicos de {p.edad_nino_min} a {p.edad_nino_max} años. Grado que cursa = inicio "
      "del nivel + CH14 + 1; grado esperado = CH06 − 5. Rezago si el atraso es ≥ "
      f"{p.umbral_rezago} años. Indicador por chico: 1 si asiste sin rezago (o ya completó la secundaria); 0 si no asiste "
      "o tiene rezago. Hogar: media entre los chicos; NaN si no hay chicos (hogar \"sin componente infantil\").\n")
    a("**Compuesto (`IEH_Wxxx`).** `IEH = w · IEA + (1 − w) · ITE`, w ∈ {1; 0,7; 0,5}; si no hay chicos, IEH = IEA.\n")
    a("**Privación (estilo Alkire-Foster, binaria).** `PRIV_ADULTA` = ningún adulto 25+ completó la secundaria "
      "(variante: primaria); `PRIV_INFANTIL` = al menos un chico 6-17 no asiste o tiene rezago ≥ 2; `PE_NUEVA` = unión "
      "(**principal**); `PE_NUEVA_INTER` = intersección (robustez).\n")
    a(f"**Pobreza educativa por umbral continuo.** Principal: `IEA < {p.umbral_absoluto_iea:g}`. Como cada adulto aporta "
      "min(1, años / 12), la media es < 1 **si y solo si al menos un adulto de 25+ no completó la secundaria** (no "
      "\"en promedio no la completaron\"); por la misma razón, con umbral absoluto la media, la geométrica, el mínimo y "
      "la ponderación OCDE clasifican igual. La lectura literal \"en promedio los adultos no completaron la "
      "secundaria\" es `PE_ANIOS_PROM` = años promedio de los adultos < 12. `PRIV_ADULTA` equivale a máximo < 1. "
      f"Mediana ponderada de IEA = {_v(exp, 'umbral_mediana_iea')}"
      + (" → **coincide con el umbral absoluto** (más de la mitad de los hogares tiene IEA = 1), así que la "
         "clasificación por mediana es idéntica a `IEA < 1`." if exp.claves.get("umbral_mediana_coincide_con_absoluto")
         else ".") + "\n")
    a("**Índice viejo corregido (`NE_LEGACY`).** Media en el hogar de `IEAE = min(1, EDA_ESC / EDA_ESP)` con "
      "`EDA_ESC = 5 + ANIOS_ESC` (2-6 años: CH06; nunca asistió con 7+: 0) y `EDA_ESP = min(CH06, 23)`, sobre los "
      "miembros de 2+ años con dato. El tope en 1 es parte de la definición del índice; se cuentan los casos "
      "(`validaciones.txt`).\n")

    a("## 2. Decisiones metodológicas\n")
    for d in [
        "Clave de hogar CODUSU + NRO_HOGAR en todas las agregaciones y merges (asserts de unicidad).",
        "Especificación principal: se excluyen los hogares donde falta el dato educativo de algún miembro relevante "
        "(adultos 25+ para IEA, chicos 6-17 para ITE, miembros 2+ para NE_legacy). Robustez: promedio sobre los válidos "
        "(`sensibilidad_parametros`).",
        "Estadísticas descriptivas ponderadas con PONDERA; todo lo que involucra ingreso (IPCF, deciles, pobreza) con "
        "PONDIH. Funciones propias en `ponderados.py` (pesos de frecuencia; cuantil = inversa de la FDA ponderada).",
        "Modelos sin ponderar en la especificación principal (el objetivo es predictivo y la estratificación muestral no "
        "define la relación a aprender); robustez con sample_weight = PONDERA (`robustez_modelos`).",
        "Ingresos con no respuesta (DECIFR/DECCFR = 12, -9) como faltantes. Los modelos con y sin ingreso se estiman sobre "
        "la misma muestra de respondentes de ingresos para que la diferencia mida el aporte del ingreso; robustez sin "
        "ingreso en la muestra completa.",
        "Sin fuga de información: imputación (mediana) y escalado dentro de pipelines ajustados solo con train. "
        f"SEED = {config.SEED} única. Mismos folds para todos los modelos. RF y XGBoost con CV anidada "
        f"(GridSearchCV, CV interna de {config.N_FOLDS_INTERNOS} folds dentro de cada uno de los {config.N_FOLDS} folds externos).",
        "Predictores: edad media de los adultos (18+), proporción de menores de 18 y de 65+, tamaño del hogar, sexo y "
        "edad del jefe, HAC, índice de carga compartida, FEM, DESOCUP, proporción de jubilados y de estudiantes "
        "(CAT_INAC), proporción de nacidos en otro país, log(1 + IPCF) (solo en la especificación con ingreso) y efectos "
        "fijos de región (GBA = referencia). `EDA` y `ANALFABET` salen de la especificación principal; ANALFABET entra "
        "solo como robustez.",
        "Pobreza por ingresos con la metodología del INDEC (ITF vs CBT/CBA regionales x adulto equivalente). "
        "Canastas oficiales en `data/canastas_4T2024.csv` (fuente en la cabecera).",
        "SVM: AUC y AP con el puntaje de decisión; sin Brier (no estima probabilidades).",
        "Con la norma fija (tope en 12 años) la duración del terciario no afecta a IEA ni a la privación: solo a los años "
        "continuos y a NE_legacy (ver `sensibilidad_parametros`).",
    ]:
        a(f"- {d}")
    a("")

    a("## 3. Cambios respecto de la versión anterior del paper\n")
    a("Errores corregidos (verificados en `scripts/legacy/prediccion_nivel_educativo.ipynb`, celdas 8, 9 y 11, y "
      "`analisis_NE.ipynb`):\n")
    for e in [
        f"**Clave de hogar.** Se agregaba y mergeaba solo por CODUSU (vivienda). Hay "
        f"{_v(exp, 'n_viviendas_con_mas_de_un_hogar', '{}')} viviendas con más de un hogar.",
        "**Denominador.** `NE = IEAE_sum / IX_TOT` con filtros de rango sobre variables irrelevantes (CH07, CH08, "
        "CAT_OCUP, ESTADO = 0, CH06 = -1 de los menores de 1 año, CH13 Ns./Nr.) y menores de 2 sin dato que "
        "seguían en el denominador. Ahora el denominador son los miembros relevantes con dato.",
        f"**CH14 = 98/99** entraban como 98 + 12 y el clip las volvía IEAE = 1: {_v(exp, 'n_flag_ch14_98', '{}')} "
        f"casos 98 y {_v(exp, 'n_flag_ch14_99', '{}')} casos 99.",
        f"**CH12 = 9** (educación especial) recibía 23 años (el máximo): {_v(exp, 'n_flag_ch12_especial', '{}')} casos.",
        "**clip(upper = 1) y filtro NE <= 1** reemplazados por asserts de rango (todos los índices en [0, 1]).",
        "**Fuga de información**: imputadores ajustados sobre toda la muestra antes del split (RF de regresión). "
        "Ahora todo va en pipelines.",
        "**Semillas** 0 y 42 mezcladas → una sola SEED.",
        "**Ponderadores** no se usaban → descriptivos ponderados (PONDERA / PONDIH).",
        f"**No respuesta de ingresos** tratada como ingreso cero: {_v(exp, 'n_hogares_no_respuesta_ingresos', '{}')} hogares "
        "(DECCFR = 12) tenían IPCF = 0.",
        "**EGB incompleta** se mapeaba como secundaria (CH14 + 12); ahora empieza en 1.er grado (error adicional "
        "detectado al hacer la tabla ANIOS_ESC x NIVEL_ED).",
    ]:
        a(f"- {e}")
    tc = ctx.info.get("tabla_correcciones")
    if tc is not None:
        a("\nEfecto acumulado sobre el NE (tabla `tablas/cambios_ne_por_correccion`):\n")
        a("| Paso | N hogares | NE medio | NE medio ponderado | Mediana |")
        a("|---|---:|---:|---:|---:|")
        for _, r in tc.iterrows():
            a(f"| {r['paso']} | {int(r['N_hogares'])} | {r['NE_media']:.4f} | {r['NE_media_ponderada']:.4f} | "
              f"{r['NE_mediana']:.4f} |")
    a("\nNúmeros clave, versión anterior vs nueva (los viejos provienen de `scripts/legacy/outputs_version_anterior/`):\n")
    a("| Indicador | Versión anterior | Versión nueva |")
    a("|---|---|---|")
    a(f"| N hogares | 15.906 (NE) | {_v(exp, 'n_hogares_muestra_principal', '{}')} (muestra principal IEA/ITE); "
      f"{_v(exp, 'n_hogares_ne_legacy', '{}')} (NE_legacy) |")
    a(f"| Índice medio | NE = 0,7535 | NE_legacy = {_v(exp, 'media_simple_NE_LEGACY_todos')} (simple); "
      f"IEA = {_v(exp, 'media_pond_IEA')} (ponderado) |")
    a(f"| XGBoost regresión: R2 CV | 0,3490 (NE) | {_v(exp, 'reg_IEA_con_ingreso_XGBoost_cv_R2_mean')} (IEA, con ingreso) |")
    a(f"| XGBoost clasificación: accuracy CV | 0,7293 (NE < mediana) | "
      f"{_v(exp, 'clf_PE_NUEVA_con_ingreso_XGBoost_cv_Accuracy_mean')} (PE_NUEVA, con ingreso) |")
    a(f"| XGBoost clasificación: AUC test | 0,7812 | {_v(exp, 'clf_PE_NUEVA_con_ingreso_XGBoost_test_AUC')} |")
    a("")

    _agregados_v2(a, exp, ctx)

    a("## 4. SUPUESTOS A VALIDAR POR EL AUTOR\n")
    for s in config.SUPUESTOS:
        a(f"- [ ] {s}")
    a("- [ ] **Agregados v2:**")
    for s in config.SUPUESTOS_V2:
        a(f"    - [ ] {s}")
    a("- [ ] Cortes de cohorte (detalle):")
    for d, h, n, ley in config.NORMAS_COHORTE:
        a(f"    - nacidos {d if d > 1800 else '...'}–{h if h < 2100 else '...'}: {n} años — {ley}")
    a(f"- [ ] Nota del INDEC sobre 2007-2015: {config.NOTA_RESERVAS}")
    a("")

    a("## 5. Archivos\n")
    secciones = OrderedDict()
    for f in exp.archivos:
        secciones.setdefault(f["seccion"], []).append(f)
    a("| Archivo | Contenido | Sección del paper |")
    a("|---|---|---|")
    a("| `00_LEEME.md` | Este manifiesto | Todo |")
    for s, fs in secciones.items():
        for f in fs:
            a(f"| `{f['archivo']}` | {f['descripcion']} | {s} |")
    a("")
    a("## 6. Claves de `resultados_clave.json`\n")
    a("Prefijos: `n_*` conteos y validaciones; `media_pond_*` / `media_simple_*` medias de la muestra principal; "
      "`legacy_paso*` efecto de cada corrección; `ejemplo_*` ejemplo ilustrativo; `prop_hogares_*` / `prop_personas_*` "
      "proporciones de privación; `comp_reg_*` regresión de composición; `spearman_*` / `kendall_*` correlaciones entre "
      "variantes; `reclasif_*` tasas de reclasificación (%); `ranking_aglo_*` estabilidad de rankings; `sens_*` "
      "sensibilidad a parámetros; `pct_pobreza_*` pobreza por ingresos (%); `pct_*_no_pobres` / `pct_pobres_sin_*` "
      "focalización; `reg_*` / `clf_*` métricas de modelos (`_test_` o `_cv_..._mean/_std`); `aporte_ingreso_*` "
      "diferencias con y sin ingreso; `ols_*`, `logit_*` inferencia (OR por desvío, AME); `shap_*` ranking de |SHAP|; "
      "`robustez_*`, `umbral_*` robustez; `panel_*` estabilidad test-retest; `serie_*` variaciones 2004-2024. "
      "Agregados v2: `ejemplo_hogarC_*` / `ejemplo_hogarD_*`; `sens_cohorte_desplaz_*` sensibilidad de cortes de "
      "cohorte; `ic95_*_inf|_sup|_ee` IC bootstrap; `focal_*` focalización por cobertura; `umbral_prev_*` umbral de "
      "prevalencia; `calib_*` calibración.\n")
    if exp.desc_claves:
        a("Descripciones adicionales:\n")
        for k, d in sorted(exp.desc_claves.items()):
            a(f"- `{k}`: {d}")
    (exp.dir / "00_LEEME.md").write_text("\n".join(L) + "\n", encoding="utf-8")
