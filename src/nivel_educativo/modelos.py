# ============================================================
# Modelos predictivos (sin fuga de información, una sola SEED)
# ============================================================
"""
Protocolo:
* Todo preprocesamiento (imputación, escalado) va dentro de pipelines de
  sklearn que se ajustan solo con datos de entrenamiento.
* Una sola semilla (config.SEED) y los mismos folds para todos los modelos.
* Split 75/25 (estratificado en clasificación) para métricas de test y curvas.
* CV de 10 folds (estratificada en clasificación) sobre la muestra completa,
  media ± desvío. RF y XGBoost se ajustan con CV anidada (GridSearchCV con
  CV interna de 3 folds dentro de cada fold externo) y grilla chica.
* Modelos sin ponderar (especificación principal); robustez con
  sample_weight = PONDERA donde el estimador lo admite.
"""
from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, LassoCV, LogisticRegression, RidgeCV
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             mean_absolute_error, mean_squared_error, precision_recall_curve,
                             precision_score, r2_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor

from . import config
from .descriptivos import ETIQUETAS_EN

warnings.filterwarnings("ignore", category=UserWarning)

PREDICTORES = ["EDAD_MEDIA_ADULTOS", "PROP_MENORES18", "PROP_65MAS", "IX_TOT", "JEFE_MUJER", "JEFE_EDAD",
               "HAC", "INDICE_CARGA_COMPARTIDA", "FEM", "DESOCUP", "PROP_JUBILADOS", "PROP_ESTUDIANTES",
               "PROP_EXTRANJEROS"]
REGION_REF = 1   # Gran Buenos Aires como categoría de referencia


def etiqueta(c: str) -> str:
    if c.startswith("REGION_"):
        return f"Region: {config.REGIONES.get(int(c.split('_')[1]), c)}"
    return ETIQUETAS_EN.get(c, c)


# ============================================================
# Matriz de diseño
# ============================================================
def matriz(base: pd.DataFrame, con_ingreso: bool, extra: list[str] | None = None) -> pd.DataFrame:
    X = base[PREDICTORES + (extra or [])].astype(float).copy()
    if con_ingreso:
        X["LOG_IPCF"] = np.log1p(base["IPCF"])
    for r in sorted(config.REGIONES):
        if r != REGION_REF:
            X[f"REGION_{r}"] = (base["REGION"] == r).astype(float)
    return X


def muestra_modelos(base: pd.DataFrame, objetivo: str, solo_respondentes: bool = True) -> pd.DataFrame:
    m = (base["MUESTRA_PRINCIPAL"] == 1) & base[objetivo].notna()
    if solo_respondentes:
        m &= base["IPCF"].notna()
    return base[m].reset_index(drop=True)


# ============================================================
# Estimadores
# ============================================================
def _prep(escalar=True):
    pasos = [("imputar", SimpleImputer(strategy="median"))]
    if escalar:
        pasos.append(("escalar", StandardScaler()))
    return pasos


def modelos_regresion() -> dict:
    s, kin = config.SEED, KFold(config.N_FOLDS_INTERNOS, shuffle=True, random_state=config.SEED)
    return {
        "Ridge": Pipeline(_prep() + [("modelo", RidgeCV(alphas=np.logspace(-3, 3, 13), cv=kin))]),
        "LASSO": Pipeline(_prep() + [("modelo", LassoCV(cv=kin, random_state=s, alphas=50))]),
        "Elastic Net": Pipeline(_prep() + [("modelo", ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=kin,
                                                                   random_state=s, alphas=50))]),
        "Random Forest": GridSearchCV(
            Pipeline(_prep(False) + [("modelo", RandomForestRegressor(
                n_estimators=config.N_ARBOLES_RF, max_features=0.5, max_samples=0.7,
                random_state=s, n_jobs=-1))]),
            config.GRILLA_RF, cv=kin, scoring="r2", n_jobs=1),
        "SVR": Pipeline(_prep() + [("modelo", SVR(kernel="rbf", C=1.0, epsilon=0.05))]),
        "XGBoost": GridSearchCV(
            Pipeline(_prep(False) + [("modelo", XGBRegressor(
                n_estimators=config.N_ARBOLES_XGB, subsample=0.8, colsample_bytree=0.8,
                random_state=s, n_jobs=-1, tree_method="hist"))]),
            config.GRILLA_XGB, cv=kin, scoring="r2", n_jobs=1),
        "KNN": Pipeline(_prep() + [("modelo", KNeighborsRegressor(n_neighbors=config.K_VECINOS))]),
    }


def modelos_clasificacion() -> dict:
    s = config.SEED
    kin = StratifiedKFold(config.N_FOLDS_INTERNOS, shuffle=True, random_state=s)
    return {
        "Logit": Pipeline(_prep() + [("modelo", LogisticRegression(max_iter=5000))]),
        "Random Forest": GridSearchCV(
            Pipeline(_prep(False) + [("modelo", RandomForestClassifier(
                n_estimators=config.N_ARBOLES_RF, max_samples=0.7, random_state=s, n_jobs=-1))]),
            config.GRILLA_RF, cv=kin, scoring="roc_auc", n_jobs=1),
        "SVM": Pipeline(_prep() + [("modelo", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=s))]),
        "XGBoost": GridSearchCV(
            Pipeline(_prep(False) + [("modelo", XGBClassifier(
                n_estimators=config.N_ARBOLES_XGB, subsample=0.8, colsample_bytree=0.8,
                random_state=s, n_jobs=-1, tree_method="hist", eval_metric="logloss"))]),
            config.GRILLA_XGB, cv=kin, scoring="roc_auc", n_jobs=1),
        "KNN": Pipeline(_prep() + [("modelo", KNeighborsClassifier(n_neighbors=config.K_VECINOS))]),
    }


# ============================================================
# Métricas
# ============================================================
def metricas_reg(y, pred) -> dict:
    return {"R2": r2_score(y, pred), "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "MAE": mean_absolute_error(y, pred)}


def _puntajes(modelo, X):
    """Probabilidad (o puntaje de decisión si el estimador no la ofrece)."""
    if hasattr(modelo, "predict_proba"):
        try:
            return modelo.predict_proba(X)[:, 1], True
        except AttributeError:
            pass
    return modelo.decision_function(X), False


def metricas_clf(y, pred, score, es_prob: bool) -> dict:
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred), "AUC": roc_auc_score(y, score),
            "AP": average_precision_score(y, score),
            "Brier": brier_score_loss(y, score) if es_prob else np.nan}


def _ajustar(modelo, X, y, w=None):
    if w is None:
        return modelo.fit(X, y)
    try:
        return modelo.fit(X, y, modelo__sample_weight=w)
    except (TypeError, ValueError):
        return modelo.fit(X, y, **{"estimator__modelo__sample_weight": w}) if isinstance(modelo, GridSearchCV) else None


def _mejores(modelo) -> dict | None:
    if isinstance(modelo, GridSearchCV):
        return {k.replace("modelo__", ""): v for k, v in modelo.best_params_.items()}
    return None


# ============================================================
# Ejecución completa de una tarea (test + CV de 10 folds)
# ============================================================
def evaluar(base: pd.DataFrame, objetivo: str, tarea: str, con_ingreso: bool, extra=None,
            nombres: list[str] | None = None, cv: bool = True, pesos: bool = False) -> dict:
    """
    tarea: 'reg' o 'clf'. Devuelve dict con tablas de test, CV, hiperparámetros, modelos
    ajustados en train y datos de test (para curvas y SHAP).
    """
    X = matriz(base, con_ingreso, extra)
    y = base[objetivo].astype(float if tarea == "reg" else int).to_numpy()
    w = base["PONDERA"].to_numpy(dtype=float) if pesos else None
    estimadores = modelos_regresion() if tarea == "reg" else modelos_clasificacion()
    if nombres:
        estimadores = {k: v for k, v in estimadores.items() if k in nombres}
    strat = y if tarea == "clf" else None
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=config.TEST_SIZE,
                                      random_state=config.SEED, stratify=strat)
    Xtr, Xte, ytr, yte = X.iloc[idx_tr], X.iloc[idx_te], y[idx_tr], y[idx_te]
    wtr = w[idx_tr] if w is not None else None

    test, ajustados, hiper, puntajes = [], {}, [], {}
    for nombre, est in estimadores.items():
        m = clone(est)
        if _ajustar(m, Xtr, ytr, wtr) is None:          # el estimador no admite pesos
            continue
        pred = m.predict(Xte)
        if tarea == "reg":
            fila = metricas_reg(yte, pred)
        else:
            sc, es_prob = _puntajes(m, Xte)
            fila = metricas_clf(yte, pred, sc, es_prob)
            puntajes[nombre] = sc
        test.append({"Model": nombre, **fila})
        ajustados[nombre] = m
        bp = _mejores(m)
        if bp:
            hiper.append({"Model": nombre, "Selected on": "training split (75%)", **bp})

    res = {"test": pd.DataFrame(test).set_index("Model"), "modelos": ajustados, "X_test": Xte,
           "y_test": yte, "X_train": Xtr, "puntajes_test": puntajes, "n": len(y), "n_train": len(ytr),
           "n_test": len(yte), "prevalencia": float(y.mean()) if tarea == "clf" else None,
           "columnas": list(X.columns)}

    if cv:
        if tarea == "reg":
            folds = list(KFold(config.N_FOLDS, shuffle=True, random_state=config.SEED).split(X))
        else:
            folds = list(StratifiedKFold(config.N_FOLDS, shuffle=True, random_state=config.SEED).split(X, y))
        filas = []
        for nombre, est in estimadores.items():
            for k, (tr, te) in enumerate(folds):
                m = clone(est)
                if _ajustar(m, X.iloc[tr], y[tr], w[tr] if w is not None else None) is None:
                    break
                pred = m.predict(X.iloc[te])
                if tarea == "reg":
                    met = metricas_reg(y[te], pred)
                else:
                    sc, es_prob = _puntajes(m, X.iloc[te])
                    met = metricas_clf(y[te], pred, sc, es_prob)
                filas.append({"Model": nombre, "fold": k + 1, **met})
                bp = _mejores(m)
                if bp:
                    hiper.append({"Model": nombre, "Selected on": f"outer fold {k + 1}", **bp})
        cvdf = pd.DataFrame(filas)
        agg = cvdf.drop(columns="fold").groupby("Model").agg(["mean", "std"])
        agg.columns = [f"{a} {b}" for a, b in agg.columns]
        res["cv_folds"] = cvdf
        res["cv"] = agg
    res["hiper"] = pd.DataFrame(hiper)
    return res


# ============================================================
# Inferencia con statsmodels (OLS y Logit, HC1)
# ============================================================
def _diseno_sm(base, con_ingreso, extra=None):
    # statsmodels no acepta columnas object/bool/nullable: todo a float64
    X = matriz(base, con_ingreso, extra)
    return X.astype("float64")


def ols_hc1(base: pd.DataFrame, objetivo: str, con_ingreso: bool, extra=None) -> tuple[pd.DataFrame, dict]:
    X = _diseno_sm(base, con_ingreso, extra)
    d = pd.concat([X, base[objetivo].astype("float64")], axis=1).dropna()
    r = sm.OLS(d[objetivo], sm.add_constant(d[X.columns])).fit(cov_type="HC1")
    ci = r.conf_int()
    t = pd.DataFrame({"Coef.": r.params, "Robust SE (HC1)": r.bse, "p-value": r.pvalues,
                      "CI 2.5%": ci[0], "CI 97.5%": ci[1]})
    t.index = ["Constant" if i == "const" else etiqueta(i) for i in t.index]
    t.index.name = "Variable"
    info = {"N": int(r.nobs), "R2": r.rsquared, "R2_ajustado": r.rsquared_adj,
            "N_excluidos_por_faltantes": int(len(base) - r.nobs)}
    return t, info


def logit_hc1(base: pd.DataFrame, objetivo: str, con_ingreso: bool, extra=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Devuelve (tabla de coeficientes con OR por desvío estándar, tabla de AME en unidades
    originales, info). Las variables continuas se estandarizan para los OR; las dummies
    (región, jefe mujer) quedan en 0/1 y su OR es el de pasar de 0 a 1.
    """
    X = _diseno_sm(base, con_ingreso, extra)
    d = pd.concat([X, base[objetivo].astype("float64")], axis=1).dropna()
    y = d[objetivo].astype(int)
    dummies = [c for c in X.columns if c.startswith("REGION_") or c == "JEFE_MUJER"]
    cont = [c for c in X.columns if c not in dummies]
    Xs = d[X.columns].copy()
    Xs[cont] = (Xs[cont] - Xs[cont].mean()) / Xs[cont].std(ddof=0)
    rs = sm.Logit(y, sm.add_constant(Xs)).fit(disp=0, cov_type="HC1", maxiter=200)
    ci = rs.conf_int()
    t = pd.DataFrame({"Coef. (standardized)": rs.params, "Robust SE (HC1)": rs.bse, "p-value": rs.pvalues,
                      "Odds ratio per SD": np.exp(rs.params), "OR CI 2.5%": np.exp(ci[0]),
                      "OR CI 97.5%": np.exp(ci[1])})
    t.index = ["Constant" if i == "const" else etiqueta(i) + (" (0/1)" if i in dummies else "") for i in t.index]
    t.index.name = "Variable"
    ro = sm.Logit(y, sm.add_constant(d[X.columns])).fit(disp=0, cov_type="HC1", maxiter=200)
    me = ro.get_margeff(at="overall").summary_frame()
    me.columns = ["AME (dy/dx)", "SE", "z", "p-value", "CI 2.5%", "CI 97.5%"]
    me.index = [etiqueta(i) for i in me.index]
    me.index.name = "Variable (original units)"
    info = {"N": int(rs.nobs), "pseudo_R2_McFadden": rs.prsquared, "prevalencia": float(y.mean()),
            "N_excluidos_por_faltantes": int(len(base) - rs.nobs)}
    return t, me, info


# ============================================================
# SHAP (TreeExplainer sobre XGBoost)
# ============================================================
def shap_xgb(res: dict, nombre_fig: str):
    import shap
    gs = res["modelos"]["XGBoost"]
    pipe = gs.best_estimator_ if isinstance(gs, GridSearchCV) else gs
    Xte = res["X_test"]
    Xi = pd.DataFrame(pipe.named_steps["imputar"].transform(Xte), columns=Xte.columns)
    Xi.columns = [etiqueta(c) for c in Xi.columns]
    explainer = shap.TreeExplainer(pipe.named_steps["modelo"])
    sv = explainer(Xi)
    imp = pd.DataFrame({"Mean |SHAP|": np.abs(sv.values).mean(axis=0)}, index=Xi.columns)
    imp = imp.sort_values("Mean |SHAP|", ascending=False)
    imp.index.name = "Variable"
    figs = {}
    plt.figure()
    shap.plots.beeswarm(sv, max_display=len(Xi.columns), show=False)
    figs[f"{nombre_fig}_beeswarm"] = plt.gcf()
    for i, var in enumerate(imp.index[:3], start=1):
        plt.figure()
        shap.plots.scatter(sv[:, var], color=sv, show=False)
        figs[f"{nombre_fig}_dependence_{i}"] = plt.gcf()
    return imp, figs


# ============================================================
# Curvas ROC y PR
# ============================================================
def fig_roc(res: dict):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    y = res["y_test"]
    for nombre, sc in res["puntajes_test"].items():
        fpr, tpr, _ = roc_curve(y, sc)
        ax.plot(fpr, tpr, lw=1.5, label=f"{nombre} (AUC = {roc_auc_score(y, sc):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def fig_pr(res: dict):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    y = res["y_test"]
    for nombre, sc in res["puntajes_test"].items():
        p, r, _ = precision_recall_curve(y, sc)
        ax.plot(r, p, lw=1.5, label=f"{nombre} (AP = {average_precision_score(y, sc):.3f})")
    ax.axhline(y.mean(), color="k", ls="--", lw=1, label=f"Prevalence = {y.mean():.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


# ============================================================
# Robustez al umbral sobre IEA
# ============================================================
def robustez_umbral(base: pd.DataFrame, con_ingreso: bool = True) -> pd.DataFrame:
    filas = []
    for tau in config.GRILLA_UMBRALES_IEA:
        b = base.assign(_PE=(base["IEA"] < tau).astype(float).where(base["IEA"].notna()))
        if b["_PE"].sum() < 50:
            continue
        r = evaluar(b, "_PE", "clf", con_ingreso, nombres=["Logit", "XGBoost"], cv=False)
        for modelo, fila in r["test"].iterrows():
            filas.append({"Threshold (IEA <)": tau, "Model": modelo, "Prevalence": r["prevalencia"], **fila})
    return pd.DataFrame(filas).set_index(["Threshold (IEA <)", "Model"])
