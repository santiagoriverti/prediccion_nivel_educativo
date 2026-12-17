# ============================================================
# Configuración central del pipeline (un solo lugar para todo)
# ============================================================
"""
Todos los parámetros metodológicos del índice y del pipeline viven acá.
Los análisis de sensibilidad crean variantes con `dataclasses.replace`
sobre `PARAMETROS` en lugar de tocar constantes sueltas.

Los ítems marcados con [SUPUESTO] se listan automáticamente en el
manifiesto (`00_LEEME.md`) como supuestos a validar por el autor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ------------------------------------------------------------
# Rutas
# ------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[2]
DIR_DATA = RAIZ / "data"                 # insumos versionados (canastas, equivalencias)
DIR_CACHE = RAIZ / "data_cache"          # microdatos EPH descargados (no versionado)
DIR_OUTPUTS = RAIZ / "outputs"           # resultados (se comprimen en el ZIP final)

# ------------------------------------------------------------
# Período principal y reproducibilidad
# ------------------------------------------------------------
ANIO = 2024
TRIMESTRE = 4
SEED = 42                                # única semilla de todo el pipeline

# Módulos opcionales
RUN_PANEL = True                         # validación con panel rotativo (3T2024 y 1T2025)
RUN_SERIE = True                         # serie 2004-2024 (descarga ~80 trimestres, con caché)
SERIE_ANIOS = (2004, 2024)
# Trimestres que el INDEC no publicó (EPH continua)
TRIMESTRES_FALTANTES_CONOCIDOS = {(2007, 3), (2015, 3), (2015, 4), (2016, 1)}
# Nota INDEC sobre el período de emergencia estadística. Hay dos redacciones oficiales:
#  (1) Advertencia de las bases EPH (anexo_informe_eph_23_08_16.pdf): series "publicadas con
#      posterioridad a enero del 2007 y hasta diciembre 2015 deben ser consideradas con reservas,
#      excepto las que ya hayan sido revisadas en 2016 y su difusión lo consigne expresamente".
#  (2) Metodología INDEC 22 (2016, p. 14): "con posterioridad al primer trimestre de 2007 y hasta
#      el cuarto trimestre de 2015".
# Criterio conservador: se marcan todos los trimestres 2007T1-2015T4 (años 2007-2015).
RESERVAS_DESDE = (2007, 1)
RESERVAS_HASTA = (2015, 4)
NOTA_RESERVAS = (
    "INDEC, advertencia sobre el uso de series estadísticas (bases EPH; "
    "https://www.indec.gob.ar/ftp/cuadros/sociedad/anexo_informe_eph_23_08_16.pdf): las series publicadas "
    "con posterioridad a enero de 2007 y hasta diciembre de 2015 deben ser consideradas con reservas, "
    "excepto las revisadas en 2016 que lo consignen expresamente (decretos 181/15 y 55/16). Metodología "
    "INDEC N.º 22 (2016, p. 14) lo expresa como 'con posterioridad al primer trimestre de 2007 y hasta el "
    "cuarto trimestre de 2015'. El pipeline marca 2007T1-2015T4."
)

# ------------------------------------------------------------
# Códigos del diseño de registro EPH (4T2023 y 4T2024)
# ------------------------------------------------------------
CLAVE_HOGAR = ["CODUSU", "NRO_HOGAR"]
CLAVE_PERSONA = ["CODUSU", "NRO_HOGAR", "COMPONENTE"]

# CH12: nivel más alto que cursa o cursó
NIVELES_CH12 = {
    1: "jardin", 2: "primario", 3: "egb", 4: "secundario", 5: "polimodal",
    6: "terciario", 7: "universitario", 8: "posgrado", 9: "especial",
}
CH12_ESPECIAL = 9            # Educación especial (discapacidad) -> NaN + flag
CH14_ESPECIAL = 98           # Educación especial -> NaN + flag
CH14_NSNR = 99               # Ns./Nr. -> NaN + flag
CH15_EXTRANJERO = (4, 5)     # nacido en país limítrofe u otro país
CAT_INAC_JUBILADO = 1
CAT_INAC_ESTUDIANTE = 3
ESTADO_DESOCUPADO = 2
INGRESO_NO_RESPUESTA = -9    # montos de ingreso
DECIL_NO_RESPUESTA = 12      # DECCFR / DECIFR
DECIL_SIN_ENTREVISTA = 13

# ------------------------------------------------------------
# Regiones
# ------------------------------------------------------------
REGIONES = {1: "Gran Buenos Aires", 40: "Northwest", 41: "Northeast",
            42: "Cuyo", 43: "Pampeana", 44: "Patagonia"}

# ------------------------------------------------------------
# Normas de escolaridad obligatoria por cohorte de nacimiento
# (años de educación formal contados desde 1.er grado)
# [SUPUESTO] los cortes de cohorte son aproximaciones del autor del código
# ------------------------------------------------------------
NORMAS_COHORTE = [
    # (nacido_desde, nacido_hasta, norma_anios, marco_legal)
    (1800, 1983, 7, "Ley 1420 (1884): primaria obligatoria de 7 grados"),
    (1984, 1993, 9, "Ley Federal de Educación 24.195 (1993): EGB obligatoria de 9 años "
                    "(implementación desde 1996; nacidos desde 1984 tenían <=12 años)"),
    (1994, 2100, 12, "Ley de Educación Nacional 26.206 (2006): secundaria obligatoria "
                     "(nacidos desde 1994 tenían <=12 años en 2007)"),
]


@dataclass(frozen=True)
class Parametros:
    """Parámetros metodológicos del índice (las variantes de sensibilidad los reemplazan)."""

    # --- Duraciones teóricas de cada nivel (años) ---
    dur_primario: int = 7
    dur_egb: int = 9
    dur_secundario: int = 5
    dur_polimodal: int = 3
    dur_terciario: int = 2          # sensibilidad: 3
    dur_universitario: int = 4
    dur_posgrado: int = 2

    # --- Componente adulto (IEA) ---
    edad_adulto: int = 25           # robustez: 30
    norma_fija: float = 12.0        # 12 años = secundaria completa (esquema 7+5)
    eps_geometrica: float = 0.01    # media geométrica de (x + eps), luego - eps

    # Desplazamiento (en años) de TODOS los cortes internos de año de nacimiento de
    # NORMAS_COHORTE; 0 en la especificación principal (sensibilidad: -2 a +2).
    desplazamiento_cohorte: int = 0

    # --- Componente infantil (ITE) ---
    edad_nino_min: int = 6
    edad_nino_max: int = 17
    edad_inicio_primaria: int = 6   # grado esperado = CH06 - (edad_inicio - 1)
    umbral_rezago: int = 2          # rezago si atraso >= 2 años

    # --- Índice compuesto ---
    pesos_ieh: tuple = (1.0, 0.7, 0.5)

    # --- Regla de hogares incompletos ---
    # True: se excluyen hogares donde falte el dato educativo de algún miembro
    # relevante (especificación principal). False: se promedia sobre los válidos.
    excluir_incompletos: bool = True

    # --- Pobreza educativa por umbral continuo sobre IEA ---
    umbral_absoluto_iea: float = 1.0      # IEA < 1: no todos los adultos completaron la secundaria
    anios_secundaria: float = 12.0        # variante literal: años promedio de los adultos < 12
    umbral_principal: str = "absoluto"     # 'absoluto' (principal) o 'mediana'

    def duraciones(self) -> dict:
        return {
            "jardin": 0, "primario": self.dur_primario, "egb": self.dur_egb,
            "secundario": self.dur_secundario, "polimodal": self.dur_polimodal,
            "terciario": self.dur_terciario, "universitario": self.dur_universitario,
            "posgrado": self.dur_posgrado,
        }

    def inicios(self) -> dict:
        """Años acumulados al iniciar cada nivel (contados desde 1.er grado)."""
        fin_sec = self.dur_primario + self.dur_secundario
        return {
            "jardin": 0, "primario": 0, "egb": 0,
            "secundario": self.dur_primario, "polimodal": self.dur_egb,
            "terciario": fin_sec, "universitario": fin_sec,
            "posgrado": fin_sec + self.dur_universitario,
        }


PARAMETROS = Parametros()

# ------------------------------------------------------------
# Agregados v2: sensibilidad de cohorte, bootstrap y focalización
# ------------------------------------------------------------
DESPLAZAMIENTOS_COHORTE = [-2, -1, 0, 1, 2]   # años sumados a los cortes de nacimiento
N_BOOTSTRAP = 1000                            # réplicas del bootstrap de hogares
COBERTURAS_FOCALIZACION = [0.10, 0.20, 0.25, 0.30, 0.40]
N_BINS_CALIBRACION = 10                       # bins por cuantiles de la probabilidad predicha

# ------------------------------------------------------------
# Umbrales para la robustez de la clasificación sobre IEA
# ------------------------------------------------------------
GRILLA_UMBRALES_IEA = [0.70, 0.80, 0.90, 1.00]

# ------------------------------------------------------------
# Modelos predictivos
# ------------------------------------------------------------
TEST_SIZE = 0.25
N_FOLDS = 10
N_FOLDS_INTERNOS = 3                      # CV interna (tuning anidado y CV de lineales)
GRILLA_RF = {"modelo__max_depth": [10, None], "modelo__min_samples_leaf": [2, 10]}
GRILLA_XGB = {"modelo__max_depth": [3, 5], "modelo__learning_rate": [0.05, 0.1]}
N_ARBOLES_RF = 200
N_ARBOLES_XGB = 300
K_VECINOS = 15

# ------------------------------------------------------------
# Tramos de edad para descriptivos
# ------------------------------------------------------------
TRAMOS_EDAD_ADULTOS = [(25, 34), (35, 44), (45, 54), (55, 64), (65, 200)]
ETIQUETAS_TRAMOS = ["25-34", "35-44", "45-54", "55-64", "65+"]

# ------------------------------------------------------------
# Supuestos a validar por el autor (se copian al manifiesto)
# ------------------------------------------------------------
SUPUESTOS = [
    "Cortes de cohorte de la norma de escolaridad obligatoria (año de nacimiento aproximado "
    "como ANO4 - CH06): <=1983 -> 7 años (Ley 1420); 1984-1993 -> 9 años (Ley 24.195); "
    ">=1994 -> 12 años (Ley 26.206). Ver config.NORMAS_COHORTE.",
    "Duraciones teóricas: primario 7, EGB 9, secundario 5, polimodal 3, terciario 2 "
    "(sensibilidad: 3), universitario 4, posgrado 2. Se usa el esquema 7+5 para todo el país; "
    "en jurisdicciones 6+6 el año de secundaria cursado se sobreestima en 1 (los totales al "
    "completar el nivel coinciden: 12 años).",
    "Para quien no completó el nivel (o lo cursa), los años aprobados (CH14) se acotan a la duración "
    "teórica menos 1: un nivel incompleto no acumula sus años completos (p. ej. secundario incompleto con "
    "CH14 = 5 -debe materias o técnica de 6 años- cuenta 7 + 4 = 11; universitario incompleto con CH14 = 5 "
    "cuenta 12 + 3 = 15). Así IEA < 1 equivale exactamente a no haber completado la secundaria. Se reportan los casos.",
    "Quien asiste a un nivel con CH14 vacío y declara haberlo finalizado (CH13 = 1) recibe los años "
    "al final del nivel.",
    "Grado esperado por edad = CH06 - 5 (1.er grado a los 6 años); rezago si el atraso es >= 2 años "
    "porque CH06 es la edad a la fecha de la encuesta y no a la fecha de corte escolar.",
    "Un chico de 6-17 años que no asiste pero ya completó la secundaria no se considera privado.",
    "Variante continua del ITE: asistentes min(1, (grado que cursa + umbral - 1) / grado esperado) -la misma "
    "tolerancia de 1 año que la versión binaria, así un chico de 6 años en sala de 5 no queda en 0-; no "
    "asistentes min(1, años aprobados / grado esperado).",
    "Los chicos en educación especial (CH12 = 9 o CH14 = 98) no tienen trayectoria evaluable: ITE = NaN "
    "con flag; el hogar queda incompleto en la especificación principal.",
    "Pobreza por ingresos trimestral: ITF frente a CBT/CBA regionales promedio oct-dic 2024 por adulto "
    "equivalente (la base pública no trae el mes de entrevista). El INDEC publica tasas semestrales.",
    "Hogares sin respuesta de ingresos (DECIFR/DECCFR = 12): ingresos faltantes (no cero); "
    "los modelos con y sin ingreso se estiman sobre los hogares con respuesta de ingresos.",
    "Proporciones del hogar (FEM, DESOCUP, jubilados, estudiantes, nacidos en el exterior) se calculan "
    "sobre los miembros de 18 años y más; ANALFABET (robustez) sobre los de 10 años y más.",
    "Umbral principal de pobreza educativa continua: IEA < 1 (norma fija). OJO: como cada adulto aporta "
    "min(1, años/12), la MEDIA es < 1 si y solo si AL MENOS UN adulto 25+ no completó la secundaria (no "
    "'en promedio no completaron'). La lectura literal 'en promedio no completaron la secundaria' se reporta como "
    "variante PE_ANIOS_PROM (años promedio de los adultos < 12). El umbral de mediana se reporta para comparar "
    "con la versión anterior (en 4T2024 la mediana ponderada de IEA es 1 y coincide con el absoluto).",
    "Ejemplo ilustrativo: el hijo de 15 años del hogar B cursa 3.er año de secundaria sin rezago "
    "(CH14 = 2); el chico de 8 años del hogar A cursa 3.er grado (CH14 = 2).",
]

# ------------------------------------------------------------
# Supuestos de los agregados v2 (se listan en 00_LEEME.md, sección 4)
# ------------------------------------------------------------
SUPUESTOS_V2 = [
    "Ejemplo C/D: los chicos de D cursan 1.er, 4.º y 7.º grado con CH14 = 0, 3 y 6 años aprobados; con la "
    "codificación del pipeline (grado que cursa = CH14 + 1, grado esperado = CH06 - 5) quedan sin rezago, así que no "
    "hizo falta ajustar CH14.",
    "Sensibilidad de cohorte: se desplazan los dos cortes internos (1983/1984 y 1993/1994) en la misma cantidad de "
    "años; los extremos de la tabla no cambian. La reclasificación se mide con el umbral IEA_COH < 1 y es ponderada "
    "(PONDERA) sobre la muestra principal.",
    "Bootstrap: se remuestrean hogares con reposición en toda la base (no dentro de estratos ni conglomerados, que la "
    "base pública no trae). Los IC son aproximados y probablemente subestiman la varianza del diseño.",
    "Focalización: la cobertura se cuenta en hogares del conjunto de test sin ponderar (como el entrenamiento); los "
    "empates de puntaje se rompen con una permutación aleatoria fija (SEED). La regla de referencia ordena por IPCF "
    "ascendente (los hogares del test tienen ingreso declarado).",
    "Umbral de prevalencia: se marcan tantos hogares como privados hay en test (prevalencia de test = de train por la "
    "estratificación); por construcción precisión = recall = F1.",
    "Calibración: pendiente = coeficiente de logit(p) en una logística de y sobre logit(p); intercepto = constante de "
    "una logística con offset logit(p) (calibración en promedio). Bins = deciles de la probabilidad predicha. Claves "
    "calib_<especificación>_<modelo>_* (se agregó la especificación porque se calibra con y sin ingreso).",
]
