"""Runs the agent team in order and yields events, so the UI can stream them."""
from __future__ import annotations

from typing import Iterator

import pandas as pd

from . import agents
from .evaluate import fit_models, merge, occam_select
from .explain import explain
from .models import BASELINE, catalogue, catalogue_for_prompt
from .profiler import profile_data

ALL_AGENTS = {"strategist", "critic", "judge"}
SVM_MAX_ROWS = 20_000   # kernel SVM training time grows with n squared
MAX_DROPPED_COLUMNS = 5  # guardrail on the Strategist's column drops


def _offline_shortlist(profile: dict, cat: list[dict]) -> dict:
    """Fallback when agents are off: test everything, drop ID-like columns, no target transform."""
    return {"data_summary": "Offline mode, testing the full catalogue.",
            "models": [{"name": m["name"], "reason": "offline default"} for m in cat],
            "target_transform": "none",
            "drop_columns": profile.get("id_like_columns", [])}


def _safe(fn, fallback, *args, **kwargs):
    """Call an agent; if it fails (no auth, limit hit, bad output) keep going with the fallback."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        out = dict(fallback)
        out["agent_error"] = f"{fn.__name__} failed: {str(exc)[:200]}"
        return out


def _apply_decisions(shortlist: dict, profile: dict, X: pd.DataFrame) -> tuple[list[str], str, list[str]]:
    """Validate the Strategist's column drops and target transform. Returns (drops, transform, notes)."""
    notes = []
    target = profile["target"]
    drops = [c for c in shortlist.get("drop_columns", []) if c in X.columns and c != target]
    if len(drops) > MAX_DROPPED_COLUMNS:
        notes.append(f"Only the first {MAX_DROPPED_COLUMNS} column drops were applied.")
        drops = drops[:MAX_DROPPED_COLUMNS]
    if len(drops) >= X.shape[1]:
        drops = []
        notes.append("Column drops ignored: they would remove every feature.")

    transform = shortlist.get("target_transform", "none")
    if transform == "log" and (profile["task"] != "regression" or profile.get("target_min", -1) < 0):
        notes.append("Log transform ignored: it needs a regression target with no negative values.")
        transform = "none"
    return drops, transform, notes


def run(df: pd.DataFrame, target: str, use_llm: bool = True, agents_on: set[str] | None = None,
        use_cache: bool = True, drop_duplicates: bool = True,
        explain_model: bool = True) -> Iterator[tuple[str, object]]:
    """agents_on limits which LLM agents run, e.g. {"strategist"} while tuning one prompt."""
    live = (agents_on or ALL_AGENTS) if (use_llm and agents.llm_available()) else set()

    # 1. Profiler
    profile = profile_data(df, target)
    if drop_duplicates and profile["n_duplicate_rows"]:
        df = df.drop_duplicates()
        profile["duplicates_dropped"] = True
    yield "profile", profile

    task = profile["task"]
    cat = catalogue_for_prompt(task)
    valid = set(catalogue(task))
    notes = []
    if len(df) > SVM_MAX_ROWS:
        valid.discard("svm")
        cat = [m for m in cat if m["name"] != "svm"]
        notes.append(f"SVM skipped: {len(df):,} rows is above the {SVM_MAX_ROWS:,}-row limit.")
    X, y = df.drop(columns=[target]), df[target]

    # 2. Strategist: models, columns to drop, target transform
    shortlist = _offline_shortlist(profile, cat)
    if "strategist" in live:
        shortlist = _safe(agents.strategist, shortlist, profile, cat, use_cache=use_cache)
    names = [m["name"] for m in shortlist["models"] if m["name"] in valid]
    if "linear" not in names:
        names.insert(0, "linear")  # simplest real model always present
    names = [BASELINE] + [n for n in names if n != BASELINE]   # no-signal reference, always present
    drops, transform, more_notes = _apply_decisions(shortlist, profile, X)
    notes += more_notes
    if drops:
        X = X.drop(columns=drops)
    shortlist = {**shortlist, "applied": {"drop_columns": drops, "target_transform": transform},
                 "notes": notes}
    yield "shortlist", shortlist

    # 3. Modeler
    board = fit_models(X, y, task, names, target_transform=transform)
    yield "leaderboard", board

    # 4. Critic (one extra round at most)
    critique = {"concerns": [], "add_models": [], "verdict": "accept", "skipped": True}
    if "critic" in live:
        critique = _safe(agents.critic, critique, profile, shortlist, board.to_dict("records"), cat,
                         use_cache=use_cache)
        extra = [m for m in critique["add_models"] if m in valid and m not in names][:2]
        if critique["verdict"] == "test_more" and extra:
            board = merge(board, fit_models(X, y, task, extra, target_transform=transform))
            critique["tested_extra"] = extra
    yield "critique", critique

    # 5. Occam rule
    selection = occam_select(board)
    selection["primary_metric"] = board.attrs.get("primary_metric")
    yield "selection", (selection, board)

    # 6. Explainer: SHAP values for the chosen model
    shap_info = None
    if explain_model:
        try:
            shap_info = explain(X, y, task, selection["chosen"], transform)
        except Exception as exc:  # e.g. shap not installed; never break the run
            shap_info = {"skipped": f"SHAP failed: {str(exc)[:200]}"}
        yield "explain", shap_info
    shap_summary = None
    if shap_info and "summary" in shap_info:
        shap_summary = {"model": shap_info["model"], "unit": shap_info["unit"], "top_features": shap_info["summary"],
                        "sample_note": shap_info.get("sample_note")}

    # 7. Judge
    fallback = {"headline": f"Chose {selection['chosen']} by the one-SE rule",
                "why_this_model": "Simplest model within one standard error of the best.",
                "trade_off": f"Best raw score was {selection['best_model']}.", "caveats": [],
                "agrees_with_rule": True}
    report = fallback
    if "judge" in live:
        report = _safe(agents.judge, fallback, profile, board.to_dict("records"), selection, critique,
                       applied=shortlist.get("applied"), shap_summary=shap_summary, use_cache=use_cache)
    yield "report", report
