"""Claude agents running on your Claude Pro/Max subscription via the Claude Agent SDK.

Auth (one-time, pick one):
    claude login                      # interactive, stores credentials locally
    claude setup-token                # prints a token; put it in .env as CLAUDE_CODE_OAUTH_TOKEN

Do NOT set ANTHROPIC_API_KEY, it would switch billing to pay-as-you-go.

Features:
    - Per-agent models via OCCAM_PROFILE (dev | normal | demo) or OCCAM_MODEL_<AGENT>
    - JSON-schema validated replies, retried on failure
    - Disk cache: identical input = free rerun (delete .occam_cache/ to reset)
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path

from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

HAIKU, SONNET, OPUS = "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"

PROFILES = {
    "dev":    {"strategist": HAIKU, "critic": HAIKU,  "judge": HAIKU},
    "normal": {"strategist": HAIKU, "critic": SONNET, "judge": HAIKU},
    "demo":   {"strategist": HAIKU, "critic": OPUS,   "judge": HAIKU},
}
EFFORT = os.getenv("OCCAM_EFFORT", "medium")       # low | medium | high
MAX_RETRIES = int(os.getenv("OCCAM_RETRIES", "1"))
CACHE_DIR = Path(os.getenv("OCCAM_CACHE_DIR", ".occam_cache"))

# An API key in the environment would shadow the subscription login.
os.environ.pop("ANTHROPIC_API_KEY", None)


class AgentError(RuntimeError):
    pass


def profile_name() -> str:
    return os.getenv("OCCAM_PROFILE", "dev")


def model_for(agent: str) -> str:
    """Explicit OCCAM_MODEL_<AGENT> wins, else the active profile."""
    return os.getenv(f"OCCAM_MODEL_{agent.upper()}") or PROFILES[profile_name()][agent]


def llm_available() -> bool:
    """True if a subscription login is configured."""
    flag = os.getenv("OCCAM_LLM", "").lower()
    if flag in ("off", "0", "false"):
        return False
    return (bool(os.getenv("CLAUDE_CODE_OAUTH_TOKEN"))
            or (Path.home() / ".claude" / ".credentials.json").exists()
            or flag in ("on", "1", "true"))  # e.g. macOS keychain login


async def _ask(system: str, payload: dict, schema: dict, model: str) -> dict:
    options = ClaudeAgentOptions(
        system_prompt=system,
        model=model,
        effort=EFFORT,
        tools=[],                 # pure reasoning agent, no file or shell access
        max_turns=4,
        output_format={"type": "json_schema", "schema": schema},
    )
    prompt = json.dumps(payload, default=str, indent=2)
    result = None
    # Read the stream to the end (no early return), so the SDK closes cleanly
    async for msg in query(prompt=prompt, options=options):
        if isinstance(msg, ResultMessage):
            result = msg
    if result is None:
        raise AgentError("no result returned")
    if result.is_error or result.structured_output is None:
        raise AgentError(f"{result.subtype}: {result.errors or result.result}")
    return result.structured_output


def _call(agent: str, system: str, payload: dict, schema: dict, use_cache: bool = True) -> dict:
    """Cached, retried, synchronous agent call."""
    model = model_for(agent)
    key = hashlib.sha256(json.dumps([model, system, payload, schema], sort_keys=True,
                                    default=str).encode()).hexdigest()[:16]
    path = CACHE_DIR / f"{agent}_{key}.json"
    if use_cache and path.exists():
        out = json.loads(path.read_text())
        out["_cached"] = True
        return out

    last: Exception | None = None
    for _ in range(MAX_RETRIES + 1):
        try:
            out = asyncio.run(_ask(system, payload, schema, model))
            CACHE_DIR.mkdir(exist_ok=True)
            path.write_text(json.dumps(out, indent=2))
            out["_model"] = model
            return out
        except Exception as exc:  # noqa: BLE001, retry any SDK or validation failure
            last = exc
    raise AgentError(f"{agent} failed after {MAX_RETRIES + 1} attempts: {last}")


_REPEATS = int(os.getenv("OCCAM_CV_REPEATS", "3"))
PIPELINE_FACTS = [
    # Preprocessing
    "Preprocessing runs inside an sklearn Pipeline that is refit on each training fold, so it cannot leak: "
    "numeric columns get median imputation and standard scaling; categorical columns get most-frequent "
    "imputation and one-hot encoding with handle_unknown='ignore' (a category unseen in training becomes "
    "all zeros in validation).",
    "No resampling (no SMOTE, no undersampling), no outlier clipping and no class weighting.",
    "Exact duplicate rows are dropped before CV when the profile shows duplicates_dropped=true.",
    "Columns listed in shortlist.applied.drop_columns are removed before modelling.",
    "If shortlist.applied.target_transform is 'log', regression models are fit on log1p(target); "
    "log-scale predictions are clipped to the training range plus a 10% margin, then converted back "
    "with expm1, so all metrics are on the original target scale and wild extrapolations are capped.",
    "A 'baseline' model (complexity 0) is always tested: the training mean for regression, and the exact "
    "expected score of random guessing in class proportions for classification (chance level). It is never "
    "chosen. occam_selection.signal is true only if the chosen model beats the baseline by more than "
    "2 x the paired SE on the same folds; if false, there is no detectable signal.",
    # Models
    "Model settings: linear = RidgeCV (alpha chosen by internal CV from 0.1, 1, 10) for regression, "
    "LogisticRegression C=1 for classification; lasso = LassoCV (alpha path chosen by internal CV); "
    "polynomial = degree-2 features + the same linear model; gam = per-feature splines (5 uniform knots, "
    "no interactions) + the same linear model; svm = RBF kernel C=1 (probabilities via calibration); "
    "random_forest = 300 trees, defaults; gradient_boosting = HistGradientBoosting learning_rate=0.05, "
    "max_iter=300, max_leaf_nodes=15, l2_regularization=1.0; neural_net = MLP (64, 32) with early stopping. "
    "No other hyperparameter tuning.",
    # Evaluation
    (f"CV is shuffled 5-fold repeated {_REPEATS} times" if _REPEATS > 1 else "CV is a single shuffled 5-fold")
    + " (stratified for classification), not a temporal split. Every model uses exactly the same folds.",
    "Binary classification: the minority class is the positive class. F1, precision, recall and "
    "pred_pos_rate use the default 0.5 probability threshold; there is no threshold tuning.",
    "se = std of a model's fold scores / sqrt(5). gap = mean fold-wise (best minus model) in the primary "
    "metric's units (positive = worse than the best). gap_se = std of those paired differences / sqrt(5). "
    "A gap smaller than about 2 x gap_se is not a reliable difference.",
    "Final selection uses the classic one-standard-error rule, applied after the Critic: among non-baseline "
    "models, a model is eligible if its mean score >= best mean score - se(best). The eligible model with the "
    "lowest complexity is chosen; ties at the same complexity go to the higher score. This rule is fixed by "
    "design. gap/gap_se are reported to judge how reliable differences are, not to select. "
    "occam_selection.best_score, chosen_score and threshold are in the metric's own units "
    "(for RMSE/MAE lower is better, so eligible means score <= threshold). gap and gap_se are measured "
    "against the best non-baseline model.",
]


def _slim(board: list[dict]) -> list[dict]:
    """Smaller leaderboard for prompts: drop timing and per-fold lists, round numbers."""
    keep = []
    for r in board:
        r = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
             if k not in ("fit_seconds", "fold_scores") and not (isinstance(v, float) and v != v)}
        keep.append(r)
    return keep


def _lean(profile: dict) -> dict:
    """Profile without the per-column list (for agents that do not need it)."""
    return {k: v for k, v in profile.items() if k != "columns"}


# ---------- Strategist ----------
STRATEGIST_SYS = """You are the Strategist in a model-selection team.
Given a data profile (including a per-column summary), pipeline facts and a model catalogue, decide:
1. models: shortlist 3 to 6 models from the catalogue worth testing, one short reason each.
   Always include "linear". If n_over_p < 10, avoid "neural_net".
2. drop_columns: columns that should not be features, e.g. row identifiers (see id_like) or columns
   that would leak the target. At most 5. Use an empty list if none.
3. target_transform: "log" or "none". Consider "log" only for regression with a strongly right-skewed,
   non-negative target. Use "none" for classification.
pipeline_facts describe exactly how the pipeline works; do not recommend things it cannot do."""

STRATEGIST_SCHEMA = {
    "type": "object",
    "properties": {
        "data_summary": {"type": "string", "description": "2-3 sentence read of the data"},
        "models": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["name", "reason"]}},
        "drop_columns": {"type": "array", "items": {"type": "string"}},
        "drop_reason": {"type": "string"},
        "target_transform": {"type": "string", "enum": ["none", "log"]},
        "transform_reason": {"type": "string"},
    },
    "required": ["data_summary", "models", "drop_columns", "target_transform"],
}


def strategist(profile: dict, catalogue: list[dict], use_cache: bool = True) -> dict:
    return _call("strategist", STRATEGIST_SYS, {"pipeline_facts": PIPELINE_FACTS, "profile": profile,
                                                "catalogue": catalogue},
                 STRATEGIST_SCHEMA, use_cache)


# ---------- Critic ----------
CRITIC_SYS = """You are the Critic in a model-selection team.
Challenge the Strategist's decisions (models, dropped columns, target transform) and the CV results.
Look for: overfitting risk, leakage (use the column list: names that encode the target, the outcome or
the future, and identifiers), models that failed, a missing model family the profile suggests,
and differences that are within noise (use gap and gap_se, not raw scores).
You may request at most 2 extra models from the catalogue that were not tested.
pipeline_facts describe exactly how the pipeline works. Treat them as true and do not raise
concerns they already rule out. Only raise concerns you could act on or that change the decision.
The final choice is made later by the fixed one-SE rule described in pipeline_facts. Do not propose a
different selection rule; you may point out where models are statistically tied (using gap_se)."""

CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "concerns": {"type": "array", "items": {"type": "string"}},
        "add_models": {"type": "array", "items": {"type": "string"}},
        "verdict": {"type": "string", "enum": ["accept", "test_more"]},
    },
    "required": ["concerns", "add_models", "verdict"],
}


def critic(profile: dict, shortlist: dict, leaderboard: list[dict], catalogue: list[dict],
           use_cache: bool = True) -> dict:
    return _call("critic", CRITIC_SYS, {"pipeline_facts": PIPELINE_FACTS,
                                        "profile": profile, "shortlist": shortlist,
                                        "leaderboard": _slim(leaderboard), "catalogue": catalogue},
                 CRITIC_SCHEMA, use_cache)


# ---------- Judge ----------
JUDGE_SYS = """You are the Judge. The Occam one-standard-error rule has already chosen a model:
the simplest model whose CV score is within one standard error of the best.
Write a short, plain-language report: why this model, what it gave up versus the best model
(use gap and gap_se), how it fits the data profile, and caveats. Do not override the rule,
but you may flag disagreement. pipeline_facts are true; do not raise caveats they rule out.
If occam_selection.signal is false, lead with the fact that no model beats the baseline.
strategist_applied lists the columns that were dropped and the target transform that was used.
shap_summary (if present) gives the chosen model's most influential features (mean |SHAP|) and the
direction of each effect. Mention the top drivers in plain language. SHAP describes the model, not
causation; say so if you draw conclusions from it.
Order of events: the Critic reviewed the first leaderboard; models in critique.tested_extra were
requested by the Critic and tested afterwards, so they are already in the leaderboard you see."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "why_this_model": {"type": "string"},
        "trade_off": {"type": "string"},
        "caveats": {"type": "array", "items": {"type": "string"}},
        "agrees_with_rule": {"type": "boolean"},
    },
    "required": ["headline", "why_this_model", "trade_off", "caveats", "agrees_with_rule"],
}


def judge(profile: dict, leaderboard: list[dict], selection: dict, critique: dict,
          applied: dict | None = None, shap_summary: dict | None = None, use_cache: bool = True) -> dict:
    return _call("judge", JUDGE_SYS, {"pipeline_facts": PIPELINE_FACTS, "profile": _lean(profile),
                                      "strategist_applied": applied or {},
                                      "shap_summary": shap_summary or {},
                                      "leaderboard": _slim(leaderboard),
                                      "occam_selection": selection, "critique": critique},
                 JUDGE_SCHEMA, use_cache)
