"""
Sklearn training helpers mirroring ``marketing-and-product-analysis.ipynb``.

- Task 1 / 4: ``train_test_split`` (test_size=0.2, random_state=42, stratify=y),
  ``StandardScaler``, ``StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`` + CV on train.
- Task 2: same split/scaler; smaller **binary_clfs** dict (no CV loop in notebook — fit on train only).
- Task 3: ``run_regression_experiment``-style regressors on ``base`` / ``full`` / ``aug`` feature sets.

Requires: ``pandas``, ``numpy``, ``scikit-learn``. Use on a DataFrame with **notebook df_ml** columns
(see ``gold_ml_contract.notebook_df_ml_columns`` — e.g. Gold minus metadata, or ``toPandas()`` subset).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, learning_curve, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from pipelines.gold_ml_contract import (
    notebook_revenue_feature_columns,
    notebook_task_feature_columns,
)

NOTEBOOK_RANDOM_STATE: int = 42
NOTEBOOK_TEST_SIZE: float = 0.2
NOTEBOOK_CV: StratifiedKFold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def classifiers_notebook_task1() -> dict[str, Any]:
    """10-model tournament from the notebook (ROI tier multiclass)."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=NOTEBOOK_RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=7, random_state=NOTEBOOK_RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=NOTEBOOK_RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, random_state=NOTEBOOK_RANDOM_STATE
        ),
        "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=NOTEBOOK_RANDOM_STATE),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=NOTEBOOK_RANDOM_STATE),
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, probability=True, random_state=NOTEBOOK_RANDOM_STATE),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32), max_iter=600, alpha=0.001, random_state=NOTEBOOK_RANDOM_STATE
        ),
        "KNN (k=7)": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "Naive Bayes": GaussianNB(),
    }


def classifiers_notebook_task2() -> dict[str, Any]:
    """Binary Success models from the notebook."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=NOTEBOOK_RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=NOTEBOOK_RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, random_state=NOTEBOOK_RANDOM_STATE
        ),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(100, 50), max_iter=500, random_state=NOTEBOOK_RANDOM_STATE
        ),
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, probability=True, random_state=NOTEBOOK_RANDOM_STATE),
    }


def classifiers_notebook_task4() -> dict[str, Any]:
    """Customer satisfaction (ordinal / multiclass) models from the notebook."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=NOTEBOOK_RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=NOTEBOOK_RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, random_state=NOTEBOOK_RANDOM_STATE
        ),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(100, 50), max_iter=500, random_state=NOTEBOOK_RANDOM_STATE
        ),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    }


def regressors_notebook_task3() -> dict[str, Any]:
    """Regressors used in Task 3 ``run_regression_experiment``."""
    return {
        "Linear Reg": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=NOTEBOOK_RANDOM_STATE),
        "Grad Boosting": GradientBoostingRegressor(n_estimators=100, random_state=NOTEBOOK_RANDOM_STATE),
    }


def _train_test_scaled(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    stratify: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    strat = y if stratify else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=NOTEBOOK_TEST_SIZE,
        random_state=NOTEBOOK_RANDOM_STATE,
        stratify=strat,
    )
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    return X_tr_s, X_te_s, y_tr.to_numpy(), y_te.to_numpy(), scaler


def get_scaled_splits_task1(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    feats = list(notebook_task_feature_columns(1))
    target = "ROI_Tier_Enc"
    _require_columns(df, feats + [target])
    return _train_test_scaled(df[feats], df[target], stratify=True)


def get_scaled_splits_task2(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    feats = list(notebook_task_feature_columns(2))
    target = "Success"
    _require_columns(df, feats + [target])
    return _train_test_scaled(df[feats], df[target], stratify=True)


def get_scaled_splits_task4(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    feats = list(notebook_task_feature_columns(4))
    target = "Customer_Satisfaction_Post_Refund"
    _require_columns(df, feats + [target])
    return _train_test_scaled(df[feats], df[target], stratify=True)


def get_scaled_splits_task3(
    df: pd.DataFrame, variant: Literal["base", "full", "aug"]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    feats = list(notebook_revenue_feature_columns(variant))
    target = "Revenue_Generated"
    _require_columns(df, feats + [target])
    return _train_test_scaled(df[feats], df[target], stratify=False)


def dummy_baselines_task1(df: pd.DataFrame) -> pd.DataFrame:
    """Naive baselines on the same train/test split as Task 1."""
    X_tr_s, X_te_s, y_tr, y_te, _ = get_scaled_splits_task1(df)
    rows: dict[str, dict[str, float]] = {}
    mf = DummyClassifier(strategy="most_frequent")
    mf.fit(X_tr_s, y_tr)
    rows["Dummy (most_frequent)"] = {"Test Acc": float(mf.score(X_te_s, y_te))}
    st = DummyClassifier(strategy="stratified", random_state=NOTEBOOK_RANDOM_STATE)
    st.fit(X_tr_s, y_tr)
    rows["Dummy (stratified)"] = {"Test Acc": float(st.score(X_te_s, y_te))}
    rows["Uniform random (3-class)"] = {"Test Acc": 1.0 / 3.0}
    return pd.DataFrame(rows).T


def dummy_baselines_task2(df: pd.DataFrame) -> pd.DataFrame:
    X_tr_s, X_te_s, y_tr, y_te, _ = get_scaled_splits_task2(df)
    rows: dict[str, dict[str, float]] = {}
    mf = DummyClassifier(strategy="most_frequent")
    mf.fit(X_tr_s, y_tr)
    y_mf = mf.predict(X_te_s)
    rows["Dummy (most_frequent)"] = {
        "Accuracy": float(mf.score(X_te_s, y_te)),
        "F1": float(f1_score(y_te, y_mf, zero_division=0)),
    }
    st = DummyClassifier(strategy="stratified", random_state=NOTEBOOK_RANDOM_STATE)
    st.fit(X_tr_s, y_tr)
    y_st = st.predict(X_te_s)
    rows["Dummy (stratified)"] = {
        "Accuracy": float(st.score(X_te_s, y_te)),
        "F1": float(f1_score(y_te, y_st, zero_division=0)),
    }
    maj_rate = max(float(np.mean(y_te)), 1.0 - float(np.mean(y_te)))
    rows["Majority-class accuracy ceiling"] = {"Accuracy": maj_rate, "F1": float("nan")}
    return pd.DataFrame(rows).T


def dummy_baselines_task4(df: pd.DataFrame) -> pd.DataFrame:
    X_tr_s, X_te_s, y_tr, y_te, _ = get_scaled_splits_task4(df)
    rows: dict[str, dict[str, float]] = {}
    mf = DummyClassifier(strategy="most_frequent")
    mf.fit(X_tr_s, y_tr)
    rows["Dummy (most_frequent)"] = {"Test Acc": float(mf.score(X_te_s, y_te))}
    st = DummyClassifier(strategy="stratified", random_state=NOTEBOOK_RANDOM_STATE)
    st.fit(X_tr_s, y_tr)
    rows["Dummy (stratified)"] = {"Test Acc": float(st.score(X_te_s, y_te))}
    rows["Uniform random (4-class)"] = {"Test Acc": 0.25}
    return pd.DataFrame(rows).T


def dummy_baselines_task3(
    df: pd.DataFrame, variant: Literal["base", "full", "aug"] = "aug"
) -> pd.DataFrame:
    X_tr_s, X_te_s, y_tr, y_te, _ = get_scaled_splits_task3(df, variant)
    mean_reg = DummyRegressor(strategy="mean")
    mean_reg.fit(X_tr_s, y_tr)
    pred_mean = mean_reg.predict(X_te_s)
    med_reg = DummyRegressor(strategy="median")
    med_reg.fit(X_tr_s, y_tr)
    pred_med = med_reg.predict(X_te_s)
    rows = {
        "Dummy (mean)": {
            "R2": float(r2_score(y_te, pred_mean)),
            "MAE": float(mean_absolute_error(y_te, pred_mean)),
            "RMSE": float(np.sqrt(mean_squared_error(y_te, pred_mean))),
        },
        "Dummy (median)": {
            "R2": float(r2_score(y_te, pred_med)),
            "MAE": float(mean_absolute_error(y_te, pred_med)),
            "RMSE": float(np.sqrt(mean_squared_error(y_te, pred_med))),
        },
    }
    return pd.DataFrame(rows).T


NOTEBOOK_CV_LEARNING_CURVE = StratifiedKFold(n_splits=3, shuffle=True, random_state=NOTEBOOK_RANDOM_STATE)


def learning_curve_task1_random_forest(
    df: pd.DataFrame,
    *,
    max_train_samples: int = 12000,
    train_sizes_points: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """
    Notebook-style ``learning_curve`` on Task 1 (RandomForest, stratified 3-fold CV).

    If the training split exceeds ``max_train_samples``, a stratified subsample is used
    so the diagnostic stays tractable on large CSVs.
    """
    X_tr_s, _, y_tr, _, _ = get_scaled_splits_task1(df)
    X_lc = X_tr_s
    y_lc = y_tr
    if len(y_lc) > max_train_samples:
        X_lc, _, y_lc, _ = train_test_split(
            X_tr_s,
            y_tr,
            train_size=max_train_samples,
            stratify=y_tr,
            random_state=NOTEBOOK_RANDOM_STATE,
        )
    clf = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=NOTEBOOK_RANDOM_STATE
    )
    train_sizes, train_scores, val_scores = learning_curve(
        clf,
        X_lc,
        y_lc,
        cv=NOTEBOOK_CV_LEARNING_CURVE,
        train_sizes=np.linspace(0.1, 1.0, train_sizes_points),
        scoring="accuracy",
        n_jobs=-1,
    )
    tr_m = train_scores.mean(axis=1)
    val_m = val_scores.mean(axis=1)
    summary = {
        "final_train_acc": float(tr_m[-1]),
        "final_cv_val_acc": float(val_m[-1]),
        "train_val_gap": float(tr_m[-1] - val_m[-1]),
    }
    return train_sizes, train_scores, val_scores, summary


def run_task1_tournament(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    ROI tier multiclass: same feature/target and CV + test metrics pattern as the notebook.
    """
    X_tr_s, X_te_s, y_tr, y_te, _ = get_scaled_splits_task1(df)

    results: dict[str, dict[str, float]] = {}
    models: dict[str, Any] = {}
    for name, clf in classifiers_notebook_task1().items():
        cv_scores = cross_val_score(
            clf, X_tr_s, y_tr, cv=NOTEBOOK_CV, scoring="accuracy", n_jobs=-1
        )
        clf.fit(X_tr_s, y_tr)
        y_pred = clf.predict(X_te_s)
        y_prob = clf.predict_proba(X_te_s) if hasattr(clf, "predict_proba") else None
        acc = accuracy_score(y_te, y_pred)
        f1w = f1_score(y_te, y_pred, average="weighted")
        auc = (
            roc_auc_score(y_te, y_prob, multi_class="ovr", average="weighted")
            if y_prob is not None
            else float("nan")
        )
        results[name] = {
            "CV Mean": float(cv_scores.mean()),
            "CV Std": float(cv_scores.std()),
            "Test Acc": float(acc),
            "F1-W": float(f1w),
            "AUC": float(auc),
        }
        models[name] = clf
    return pd.DataFrame(results).T, models


def run_task2_binary_success(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Binary Success: train/test + scaler; no CV (matches notebook Task 2 loop)."""
    X_tr_s, X_te_s, y_tr, y_te, _ = get_scaled_splits_task2(df)

    rows: dict[str, dict[str, float]] = {}
    models: dict[str, Any] = {}
    for name, clf in classifiers_notebook_task2().items():
        clf.fit(X_tr_s, y_tr)
        y_pred = clf.predict(X_te_s)
        y_prob = clf.predict_proba(X_te_s)[:, 1]
        rows[name] = {
            "Accuracy": float(accuracy_score(y_te, y_pred)),
            "F1": float(f1_score(y_te, y_pred)),
            "AUC": float(roc_auc_score(y_te, y_prob)),
            "Precision": float(precision_score(y_te, y_pred, zero_division=0)),
            "Recall": float(recall_score(y_te, y_pred, zero_division=0)),
        }
        models[name] = clf
    return pd.DataFrame(rows).T, models


def run_task4_satisfaction(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Customer satisfaction multiclass (stratified split + scaler), notebook Task 4."""
    X_tr_s, X_te_s, y_tr, y_te, _ = get_scaled_splits_task4(df)

    rows: dict[str, dict[str, float]] = {}
    models: dict[str, Any] = {}
    for name, clf in classifiers_notebook_task4().items():
        clf.fit(X_tr_s, y_tr)
        y_pred = clf.predict(X_te_s)
        rows[name] = {
            "Test Acc": float(accuracy_score(y_te, y_pred)),
            "F1-W": float(f1_score(y_te, y_pred, average="weighted")),
            "F1-Mac": float(f1_score(y_te, y_pred, average="macro")),
        }
        models[name] = clf
    return pd.DataFrame(rows).T, models


def run_task3_revenue_regression(
    df: pd.DataFrame,
    variant: Literal["base", "full", "aug"] = "aug",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Revenue regression: same feature bundle + regressors + metrics as notebook ``run_regression_experiment``.
    """
    X_tr_s, X_te_s, y_tr, y_te, _ = get_scaled_splits_task3(df, variant)

    rows: dict[str, dict[str, float]] = {}
    models: dict[str, Any] = {}
    for name, reg in regressors_notebook_task3().items():
        reg.fit(X_tr_s, y_tr)
        pred = reg.predict(X_te_s)
        rows[name] = {
            "R2": float(r2_score(y_te, pred)),
            "MAE": float(mean_absolute_error(y_te, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
        }
        models[name] = reg
    return pd.DataFrame(rows).T, models


def _require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")
