"""Modeler tools: cross-validated fitting, paired comparison and the Occam (one-standard-error) rule."""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, cross_validate

from .models import BASELINE, catalogue

CV_REPEATS = int(os.getenv("OCCAM_CV_REPEATS", "3"))
FOLDS = 5
LOSS_METRICS = {"rmse", "mae", "brier"}  # sklearn reports these negated


class LogTargetRegressor(RegressorMixin, BaseEstimator):
    """Fit on log1p(y); predict expm1(clipped prediction).

    Clipping the log-scale prediction to the training range (plus a margin) stops a model that
    extrapolates wildly (e.g. linear on extreme feature values) from producing huge prices after expm1.
    """

    def __init__(self, regressor, margin: float = 0.1):
        self.regressor = regressor
        self.margin = margin

    def fit(self, X, y):
        z = np.log1p(np.asarray(y, dtype=float))
        r = z.max() - z.min()
        self.lo_, self.hi_ = z.min() - self.margin * r, z.max() + self.margin * r
        self.regressor_ = clone(self.regressor).fit(X, z)
        return self

    def predict(self, X):
        return np.expm1(np.clip(self.regressor_.predict(X), self.lo_, self.hi_))


def _pos_rate(y_true, y_pred):
    """Share of rows predicted as the positive class (at the 0.5 threshold)."""
    return float(np.mean(y_pred == 1))


def scoring_for(task: str, y: pd.Series) -> tuple[str, dict]:
    """Primary metric (higher is better) plus extra reported metrics."""
    if task == "regression":
        return "rmse", {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
    if y.nunique() == 2:
        return "pr_auc", {
            "pr_auc": "average_precision", "f1": "f1", "brier": "neg_brier_score",
            "precision": make_scorer(precision_score, zero_division=0),
            "recall": make_scorer(recall_score, zero_division=0),
            "pred_pos_rate": make_scorer(_pos_rate),
        }
    return "f1_macro", {"f1_macro": "f1_macro", "accuracy": "accuracy"}


def _chance_scores(y_tr: np.ndarray, y_te: np.ndarray, metric: str) -> float:
    """Exact expected score of guessing at random in training class proportions (no randomness).

    With test proportions p_k and guessing proportions q_k: precision_k = p_k, recall_k = q_k,
    F1_k = 2 p_k q_k / (p_k + q_k), accuracy = sum p_k q_k, average precision = prevalence.
    Brier uses the constant prior prediction q.
    """
    classes = np.union1d(y_tr, y_te)
    q = np.array([np.mean(y_tr == c) for c in classes])
    p = np.array([np.mean(y_te == c) for c in classes])
    f1_k = np.where(p + q > 0, 2 * p * q / np.maximum(p + q, 1e-12), 0.0)
    if metric == "f1_macro":
        return float(f1_k.mean())
    if metric == "accuracy":
        return float((p * q).sum())
    # Binary metrics: positive class is 1
    i = int(np.where(classes == 1)[0][0]) if 1 in classes else -1
    pp, qq = (p[i], q[i]) if i >= 0 else (0.0, 0.0)
    return {"pr_auc": pp, "f1": f1_k[i] if i >= 0 else 0.0, "precision": pp, "recall": qq,
            "pred_pos_rate": qq, "brier": -(pp * (1 - qq) ** 2 + (1 - pp) * qq ** 2)}[metric]


def _chance_cv(X, y, cv, scoring) -> dict:
    """cross_validate-shaped results for the analytic chance baseline."""
    ya = np.asarray(y)
    res = {f"test_{m}": [] for m in scoring}
    for tr, te in cv.split(X, ya):
        for m in scoring:
            res[f"test_{m}"].append(_chance_scores(ya[tr], ya[te], m))
    return {k: np.array(v) for k, v in res.items()}


def _binary_target(y: pd.Series) -> pd.Series:
    """Encode a binary target as 0/1 with the minority class as 1, so precision/recall refer to it."""
    if y.nunique() != 2:
        return y
    return (y == y.value_counts().idxmin()).astype(int)


def fit_models(X: pd.DataFrame, y: pd.Series, task: str, names: list[str],
               target_transform: str = "none") -> pd.DataFrame:
    """Cross-validate the named models. Returns a leaderboard with per-fold scores."""
    cat = catalogue(task)
    if task == "classification":
        y = _binary_target(y)
    primary, scoring = scoring_for(task, y)
    # Fixed random_state: every model sees exactly the same folds, so paired comparison is valid
    cv = (RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=CV_REPEATS, random_state=0)
          if task == "classification"
          else RepeatedKFold(n_splits=FOLDS, n_repeats=CV_REPEATS, random_state=0))
    use_log = task == "regression" and target_transform == "log"

    rows = []
    for name in names:
        spec = cat[name]
        est = spec.build()
        if use_log:  # fit on log scale, predict back on the original scale, so metrics stay comparable
            est = LogTargetRegressor(est)
        t0 = time.time()
        try:
            if name == BASELINE and task == "classification":
                res = _chance_cv(X, y, cv, scoring)   # exact chance level, no sampling noise
            else:
                res = cross_validate(est, X, y, cv=cv, scoring=scoring, n_jobs=1, error_score="raise")
        except Exception as exc:  # keep the run alive, report the failure to the Critic
            rows.append({"model": name, "complexity": spec.complexity, "error": str(exc)[:200]})
            continue
        row = {"model": name, "complexity": spec.complexity, "fit_seconds": round(time.time() - t0, 2)}
        for metric in scoring:
            s = res[f"test_{metric}"]
            neg = isinstance(scoring[metric], str) and scoring[metric].startswith("neg_")
            row[metric] = float(np.mean(s) * (-1 if neg else 1))   # flip losses back for display
            if metric == primary:
                row["score"] = float(np.mean(s))                    # higher is better
                # Divide by sqrt(folds), not sqrt(all fits): repeated folds overlap, so they are
                # not independent. This keeps the one-SE rule conservative.
                row["se"] = float(np.std(s, ddof=1) / np.sqrt(FOLDS))
                row["fold_scores"] = [float(v) for v in s]
        rows.append(row)

    board = pd.DataFrame(rows)
    board.attrs["primary_metric"] = primary
    board.attrs["cv"] = f"{FOLDS} folds × {CV_REPEATS} repeat{'s' if CV_REPEATS > 1 else ''}"
    board.attrs["target_transform"] = "log" if use_log else "none"
    return finalize(board)


def merge(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Combine two leaderboards (e.g. after the Critic adds models), keeping attrs."""
    attrs = dict(a.attrs)
    out = pd.concat([a, b], ignore_index=True)
    out.attrs.update(attrs)
    return finalize(out)


def finalize(board: pd.DataFrame) -> pd.DataFrame:
    """Sort, then add a paired comparison against the best model on identical folds.

    gap     = mean over folds of (best - model), in the primary metric's units; 0 for the best model,
              positive means worse.
    gap_se  = std of those fold differences / sqrt(folds). Pairing removes the fold-to-fold noise
              both models share, so gap_se is usually much smaller than either model's own SE.
    """
    attrs = dict(board.attrs)
    if "score" in board:
        board = board.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)
        ok = board["score"].notna() & (board["model"] != BASELINE)   # best real model, never the baseline
        if ok.any():
            best = np.array(board.loc[ok].iloc[0]["fold_scores"])
            gaps, gap_ses = [], []
            for fs in board["fold_scores"]:
                if not isinstance(fs, list):
                    gaps.append(np.nan); gap_ses.append(np.nan); continue
                d = best - np.array(fs)
                gaps.append(float(d.mean()))
                gap_ses.append(float(d.std(ddof=1) / np.sqrt(FOLDS)) if d.any() else 0.0)
            board["gap"] = gaps
            board["gap_se"] = gap_ses
    board.attrs.update(attrs)
    return board


def _signal_check(board: pd.DataFrame, model: pd.Series) -> dict:
    """Does the chosen model reliably beat the no-signal baseline on the same folds?

    Tested on the Occam choice, not the top scorer: the top scorer is the maximum of several
    models, so it beats the baseline partly by luck (winner's curse).
    """
    base = board[board["model"] == BASELINE]
    if base.empty or not isinstance(base.iloc[0].get("fold_scores"), list):
        return {"signal": True}
    d = np.array(model["fold_scores"]) - np.array(base.iloc[0]["fold_scores"])
    gap, gap_se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(FOLDS))
    return {"signal": bool(gap > 2 * gap_se), "baseline_score": float(base.iloc[0]["score"]),
            "signal_gap": gap, "signal_gap_se": gap_se}


def occam_select(board: pd.DataFrame) -> dict:
    """One-SE rule: simplest model whose score is within one SE of the best (baseline excluded).

    Also reports whether the best model reliably beats the baseline (gap > 2 x paired SE).
    If not, there is no detectable signal and the chosen model should not be trusted.
    """
    ok = board.dropna(subset=["score"])
    ok = ok[ok["model"] != BASELINE]
    best = ok.iloc[0]
    threshold = best["score"] - best["se"]
    eligible = ok[ok["score"] >= threshold].sort_values(["complexity", "score"], ascending=[True, False])
    chosen = eligible.iloc[0]
    metric = board.attrs.get("primary_metric", "score")
    sign = -1 if metric in LOSS_METRICS else 1   # internal scores are negated for losses (e.g. RMSE)
    return {
        **_signal_check(board, chosen),
        "metric": metric,
        "lower_is_better": sign == -1,
        "best_model": best["model"],
        "best_score": float(best["score"] * sign),        # in metric units, e.g. RMSE 27417
        "threshold": float(threshold * sign),             # eligibility cutoff, in metric units
        "eligible": eligible["model"].tolist(),
        "chosen": chosen["model"],
        "chosen_score": float(chosen["score"] * sign),
    }
