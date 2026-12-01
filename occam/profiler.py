"""Profiler: deterministic data profiling. The Profiler agent's facts come from here."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import roc_auc_score

MAX_COLUMNS_LISTED = 120   # keeps the agents' prompt small on very wide data
_ID_NAME = re.compile(r"(?i)(id|index|row_?(num|number|id)|.*_id|uuid|guid)")


def detect_task(y: pd.Series, max_classes: int = 15) -> str:
    """Return 'regression' or 'classification'."""
    if y.dtype == object or str(y.dtype) in ("category", "bool"):
        return "classification"
    return "classification" if y.nunique() <= max_classes else "regression"


def _id_like(name: str, s: pd.Series, n: int) -> bool:
    """A column that identifies rows rather than describing them.

    Flagged by name (Id, customer_id, CustomerID, index...), or by values:
    - integers that are all unique AND consecutive (1, 2, 3...), like a row counter;
    - text that is all unique (codes, UUIDs, names).
    Continuous measurements (e.g. viral loads stored as integers) are all unique but not
    consecutive, so they are not flagged.
    """
    by_name = bool(_ID_NAME.fullmatch(name)) or name.endswith("ID") or (name.endswith("Id") and len(name) > 2)
    v = s.dropna()
    nun = v.nunique()
    all_unique = len(v) > 0 and nun >= 0.95 * n
    if pd.api.types.is_integer_dtype(s) and all_unique:
        span = int(v.max()) - int(v.min()) + 1
        return by_name or span <= 1.05 * nun          # consecutive, like 1..n
    is_text = pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)
    if is_text and all_unique:
        return True
    return by_name


def column_summary(X: pd.DataFrame) -> list[dict]:
    """Name, type, unique count and ID flag for every column (ID-like first, then capped)."""
    n = len(X)
    cols = []
    for c in X.columns:
        s = X[c]
        cols.append({
            "name": str(c),
            "type": "numeric" if pd.api.types.is_numeric_dtype(s) else "categorical",
            "n_unique": int(s.nunique(dropna=True)),
            "missing_pct": round(float(s.isna().mean() * 100), 1),
            "id_like": _id_like(str(c), s, n),
        })
    cols.sort(key=lambda d: not d["id_like"])  # stable: ID-like columns first
    return cols[:MAX_COLUMNS_LISTED]


def profile_data(df: pd.DataFrame, target: str) -> dict:
    """Build a JSON-serialisable profile the agents can reason about."""
    y = df[target]
    X = df.drop(columns=[target])
    task = detect_task(y)

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    n, p = X.shape
    columns = column_summary(X)

    prof: dict = {
        "task": task,
        "target": target,
        "n_rows": int(n),
        "n_features": int(p),
        "n_numeric": len(num_cols),
        "n_categorical": len(cat_cols),
        "n_over_p": round(n / max(p, 1), 2),
        "missing_pct": round(float(X.isna().mean().mean() * 100), 2),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "id_like_columns": [c["name"] for c in columns if c["id_like"]],
    }

    # Target description
    if task == "classification":
        counts = y.value_counts(normalize=True)
        prof["n_classes"] = int(y.nunique())
        prof["minority_class_pct"] = round(float(counts.min() * 100), 2)
        prof["imbalanced"] = bool(counts.min() < 0.2)
    else:
        prof["target_skew"] = round(float(y.skew()), 3)
        prof["target_min"] = float(y.min())

    if num_cols:
        Xn = X[num_cols].fillna(X[num_cols].median())

        # Multicollinearity: largest absolute off-diagonal correlation
        if len(num_cols) > 1:
            c = Xn.corr().abs().to_numpy(copy=True)
            np.fill_diagonal(c, 0)
            prof["max_feature_corr"] = round(float(np.nanmax(c)), 3)

        # Outliers: share of values beyond 3 IQR
        q1, q3 = Xn.quantile(0.25), Xn.quantile(0.75)
        iqr = (q3 - q1).replace(0, np.nan)
        out = ((Xn < q1 - 3 * iqr) | (Xn > q3 + 3 * iqr)).mean().mean()
        prof["outlier_pct"] = round(float(np.nan_to_num(out) * 100), 2)

        prof["skewed_features"] = int((Xn.skew().abs() > 1).sum())

        # Nonlinearity hint: Spearman much stronger than Pearson means monotone curvature
        if task == "regression":
            pear = Xn.corrwith(y).abs()
            spear = Xn.corrwith(y, method="spearman").abs()
            prof["nonlinearity_gap"] = round(float((spear - pear).clip(lower=0).mean()), 3)

        # Mutual information: top informative features
        mi_fn = mutual_info_classif if task == "classification" else mutual_info_regression
        mi = pd.Series(mi_fn(Xn, y, random_state=0), index=num_cols).sort_values(ascending=False)
        prof["top_features_mi"] = {k: round(float(v), 4) for k, v in mi.head(5).items()}

        # Binary classification: single-feature ROC-AUC (direction-free). MI is a weak
        # signal measure when one class is rare, AUC shows how well one feature alone separates.
        if task == "classification" and y.nunique() == 2:
            yb = (y == y.value_counts().idxmin()).astype(int)   # minority class = positive
            auc = {c: roc_auc_score(yb, Xn[c]) for c in num_cols if Xn[c].nunique() > 1}
            auc = pd.Series({c: max(v, 1 - v) for c, v in auc.items()}).sort_values(ascending=False)
            prof["top_features_auc"] = {k: round(float(v), 3) for k, v in auc.head(5).items()}

    prof["columns"] = columns
    return prof
