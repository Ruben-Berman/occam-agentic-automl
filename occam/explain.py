"""Explainer: SHAP values for the chosen model.

Model-agnostic (permutation SHAP on the raw input columns), so it works for every model in the
catalogue, including pipelines with one-hot encoding. Cost is kept small by explaining a sample
of rows against a small background sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import LogTargetRegressor, _binary_target
from .models import catalogue

N_EXPLAIN = 200      # rows explained (dots in the beeswarm)
N_BACKGROUND = 50    # rows used as the "average" reference
TOP_K = 10           # features shown
RARE_CLASS = 0.2     # below this minority share, the explained rows are stratified


def _explain_rows(X: pd.DataFrame, yy: pd.Series, task: str) -> tuple[pd.DataFrame, str | None]:
    """Choose the rows to explain.

    Normally a random sample. For a rare positive class a random sample contains almost no positives
    (0.17% of 200 rows is about 0.3), so the beeswarm would only explain the boring "negative" case.
    Then we take all positives up to half the sample, and fill the rest with random negatives.
    The model itself is still trained on all rows with the real class mix.
    """
    n = min(N_EXPLAIN, len(X))
    if task == "classification":
        is_pos = (yy.to_numpy() == 1)
        if 0 < is_pos.mean() < RARE_CLASS:
            pos, neg = X[is_pos], X[~is_pos]
            k = min(len(pos), n // 2)
            rows = pd.concat([pos.sample(k, random_state=0), neg.sample(min(n - k, len(neg)), random_state=0)])
            note = (f"Explained rows are stratified: {k} minority and {len(rows) - k} majority rows, "
                    f"not the real mix ({is_pos.mean():.2%} minority). Feature rankings reflect this mix.")
            return rows, note
    return X.sample(n, random_state=0), None


def explain(X: pd.DataFrame, y: pd.Series, task: str, model_name: str,
            target_transform: str = "none") -> dict:
    """Fit the chosen model on all rows and compute SHAP values for a sample.

    Returns a dict with a long-format table for plotting and a per-feature summary.
    Units: probability of the positive (minority) class for binary classification,
    the target's own units for regression.
    """
    import shap  # imported here so the rest of Occam runs without it

    if task == "classification" and y.nunique() != 2:
        return {"skipped": "SHAP beeswarm is only shown for regression and binary classification."}

    est = catalogue(task)[model_name].build()
    if task == "regression" and target_transform == "log":
        est = LogTargetRegressor(est)
    yy = _binary_target(y) if task == "classification" else y
    est.fit(X, yy)

    cols = list(X.columns)
    Xs, sample_note = _explain_rows(X, yy, task)
    bg = X.sample(min(N_BACKGROUND, len(X)), random_state=1)   # background stays a random sample

    # SHAP needs a numeric matrix: encode categorical columns as integer codes, decode before predicting
    cats = {c: pd.Index(X[c].dropna().unique()) for c in cols if not pd.api.types.is_numeric_dtype(X[c])}

    def encode(df: pd.DataFrame) -> np.ndarray:
        out = df.copy()
        for c, levels in cats.items():
            out[c] = levels.get_indexer(df[c]).astype(float)   # unseen or missing -> -1
            out.loc[df[c].isna(), c] = np.nan
        return out.to_numpy(dtype=float)

    def decode(arr: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame(arr, columns=cols)
        for c, levels in cats.items():
            codes = df[c].to_numpy()
            df[c] = pd.Series([levels[int(v)] if v == v and v >= 0 else np.nan for v in codes], dtype=object)
        for c in cols:
            if c not in cats:
                df[c] = df[c].astype(X[c].dtype) if X[c].notna().all() and pd.api.types.is_integer_dtype(X[c]) \
                    else df[c].astype(float)
        return df

    def f(arr):
        df = decode(arr)
        return est.predict_proba(df)[:, 1] if task == "classification" else est.predict(df)

    explainer = shap.PermutationExplainer(f, shap.maskers.Independent(encode(bg), max_samples=N_BACKGROUND))
    sv = explainer(encode(Xs), max_evals=2 * len(cols) + 1, silent=True).values

    imp = pd.Series(np.abs(sv).mean(axis=0), index=cols).sort_values(ascending=False)
    top = list(imp.index[:TOP_K])

    rows, summary = [], []
    for c in top:
        j = cols.index(c)
        vals = Xs[c]
        numeric = pd.api.types.is_numeric_dtype(vals)
        # Colour = the row's feature value as a percentile within the sample (0 = low, 1 = high)
        pct = vals.rank(pct=True).to_numpy() if numeric else np.full(len(vals), np.nan)
        for k in range(len(Xs)):
            rows.append({"feature": c, "shap": float(sv[k, j]),
                         "value_pct": None if np.isnan(pct[k]) else float(pct[k]),
                         "value": str(vals.iloc[k])})
        # Direction: correlation between feature value and its SHAP value
        direction = None
        ok = vals.notna().to_numpy()
        if numeric and vals[ok].nunique() > 1:
            r = np.corrcoef(vals[ok].rank().to_numpy(), sv[ok, j])[0, 1]
            direction = "higher value raises prediction" if r > 0.3 else \
                        "higher value lowers prediction" if r < -0.3 else "mixed or nonlinear"
        summary.append({"feature": c, "mean_abs_shap": round(float(imp[c]), 5), "direction": direction})

    unit = ("probability of the positive (minority) class" if task == "classification"
            else "target units")
    return {"model": model_name, "unit": unit, "n_rows": len(Xs), "order": top, "sample_note": sample_note,
            "points": pd.DataFrame(rows), "summary": summary}
