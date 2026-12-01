"""Model catalogue. Each model has a complexity rank used by the Occam rule."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, LogisticRegression, RidgeCV
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.svm import SVC, SVR


@dataclass
class ModelSpec:
    name: str
    complexity: int          # lower = simpler (Occam prefers lower)
    family: str
    build: Callable[[], object]
    description: str


def preprocessor() -> ColumnTransformer:
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    return ColumnTransformer([
        ("num", num, make_column_selector(dtype_include="number")),
        ("cat", cat, make_column_selector(dtype_exclude="number")),
    ])


def _pipe(*steps) -> Pipeline:
    return make_pipeline(preprocessor(), *steps)


# GAM is built as an additive spline basis + penalised linear model (no interactions).
# Baseline (complexity 0): a model with no signal. Always tested, never chosen.
BASELINE = "baseline"
REGRESSION_BASELINE = ModelSpec(BASELINE, 0, "baseline", lambda: _pipe(DummyRegressor(strategy="mean")),
                                "Predicts the training mean")
CLASSIFICATION_BASELINE = ModelSpec(BASELINE, 0, "baseline",
                                    lambda: _pipe(DummyClassifier(strategy="prior")),
                                    "Expected score of random guessing in training class proportions (chance)")

REGRESSION: list[ModelSpec] = [
    ModelSpec("linear", 1, "linear", lambda: _pipe(RidgeCV()), "Ridge linear regression"),
    ModelSpec("lasso", 1, "linear", lambda: _pipe(LassoCV(max_iter=5000)), "Sparse linear (L1)"),
    ModelSpec("polynomial", 2, "linear", lambda: _pipe(PolynomialFeatures(2), RidgeCV()),
              "Degree-2 polynomial with ridge penalty"),
    ModelSpec("gam", 3, "additive", lambda: _pipe(SplineTransformer(n_knots=5, knots="uniform"), RidgeCV()),
              "Additive spline model (GAM-style)"),
    ModelSpec("svm", 4, "kernel", lambda: _pipe(SVR(C=1.0)), "RBF support vector regression"),
    ModelSpec("random_forest", 5, "ensemble", lambda: _pipe(RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=0)),
              "Bagged trees"),
    ModelSpec("gradient_boosting", 5, "ensemble", lambda: _pipe(HistGradientBoostingRegressor(random_state=0)),
              "Histogram gradient boosting"),
    ModelSpec("neural_net", 6, "neural", lambda: _pipe(MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=800, early_stopping=True,
                                                                   random_state=0)),
              "2-layer MLP"),
]

CLASSIFICATION: list[ModelSpec] = [
    ModelSpec("linear", 1, "linear", lambda: _pipe(LogisticRegression(max_iter=2000)), "Logistic regression"),
    ModelSpec("polynomial", 2, "linear", lambda: _pipe(PolynomialFeatures(2), LogisticRegression(max_iter=3000)),
              "Degree-2 polynomial logistic"),
    ModelSpec("gam", 3, "additive", lambda: _pipe(SplineTransformer(n_knots=5, knots="uniform"),
                                                  LogisticRegression(max_iter=3000)),
              "Additive spline logistic (GAM-style)"),
    ModelSpec("svm", 4, "kernel", lambda: _pipe(CalibratedClassifierCV(SVC(random_state=0), ensemble=False)), "RBF SVM"),
    ModelSpec("random_forest", 5, "ensemble", lambda: _pipe(RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0)),
              "Bagged trees"),
    ModelSpec("gradient_boosting", 5, "ensemble", lambda: _pipe(HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0,
        early_stopping=False, random_state=0)),
              "Histogram gradient boosting"),
    ModelSpec("neural_net", 6, "neural", lambda: _pipe(MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800, early_stopping=True,
                                                                    random_state=0)),
              "2-layer MLP"),
]


def catalogue(task: str) -> dict[str, ModelSpec]:
    specs = REGRESSION if task == "regression" else CLASSIFICATION
    base = REGRESSION_BASELINE if task == "regression" else CLASSIFICATION_BASELINE
    return {s.name: s for s in [base, *specs]}


def catalogue_for_prompt(task: str) -> list[dict]:
    """Models the agents may choose (the baseline is added automatically)."""
    return [{"name": s.name, "complexity": s.complexity, "description": s.description}
            for s in catalogue(task).values() if s.name != BASELINE]
