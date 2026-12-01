# Occam

**A team of AI agents that picks the simplest model that is good enough.**

Drop in any tabular CSV. Occam profiles the data, a Claude *Strategist* shortlists models and makes
data decisions (columns to drop, target transform), a *Modeler* cross-validates them, a Claude *Critic*
challenges the results, the **one-standard-error rule** picks the simplest model that is statistically
as good as the best, an *Explainer* computes SHAP values, and a Claude *Judge* writes the report.

Works for regression, binary and multiclass classification, and it says so when **no model beats chance**.

![Occam app](docs/images/app.png)

---

## Why

Most AutoML tools return the highest-scoring model. On real data the top few models are often
statistically tied, and the most complex one wins by noise. Occam applies Occam's razor formally,
and uses LLM agents for the parts that need judgement: spotting leakage, ID columns, skewed targets,
failed fits and over-confident conclusions.

## How it works

```mermaid
flowchart LR
    A[CSV] --> P[Profiler<br/>deterministic]
    P --> S[Strategist<br/>Claude]
    S --> M[Modeler<br/>repeated CV]
    M --> C[Critic<br/>Claude]
    C -- up to 2 extra models --> M
    C --> O[Occam rule<br/>one-SE + signal check]
    O --> E[Explainer<br/>SHAP]
    E --> J[Judge<br/>Claude]
```

| Agent | Role | Type |
|---|---|---|
| Profiler | Task type, imbalance, skew, collinearity, ID-like columns, duplicates, single-feature AUC | Code |
| Strategist | Shortlists models, drops columns (IDs, leaks, constants), chooses a log target transform | Claude |
| Modeler | Repeated K-fold CV on identical folds, paired comparisons against the best model | Code |
| Critic | Challenges decisions and results, can request up to 2 more models | Claude |
| Occam rule | One-SE rule plus a no-signal check against a chance baseline | Code |
| Explainer | Model-agnostic SHAP beeswarm for the chosen model | Code |
| Judge | Plain-language report with trade-offs and caveats | Claude |

Agents only make judgement calls. Every number is computed in code, every agent reply is
schema-validated JSON, and every agent decision passes guardrails (e.g. invalid column drops are ignored).

## The Occam rule

Models are ranked by complexity: linear (1) < polynomial (2) < GAM (3) < SVM (4) < tree ensembles (5) < neural net (6).

$$
\text{eligible} = \{\, m : \bar{S}_m \ge \bar{S}_{\text{best}} - \mathrm{SE}_{\text{best}} \,\}, \qquad
\hat{m} = \arg\min_{m \,\in\, \text{eligible}} \text{complexity}(m)
$$

**Signal check.** A baseline (training mean, or the exact chance score for classification) is always
evaluated. The chosen model must beat it on the same folds by more than two paired standard errors,
otherwise Occam reports **no detectable signal** instead of crowning a model.

$$
\bar{d} = \frac{1}{K}\sum_{k=1}^{K}\left(S_{\hat{m},k} - S_{\text{baseline},k}\right), \qquad \text{signal} \iff \bar{d} > 2\,\mathrm{SE}(\bar{d})
$$

## Results on 5 datasets

Run with 5-fold CV × 3 repeats and the `normal` profile (Sonnet Critic). Full agent transcripts are in [`results/`](results/).

| Dataset | Task | Rows | Chosen | Best score | Chosen vs baseline | Signal |
|---|---|---|---|---|---|---|
| [Diabetes](results/01_diabetes.md) (sklearn) | Regression | 442 | Linear | Linear, RMSE 54.7 | 54.7 vs 77.0 | Yes |
| [House Prices](results/02_houses.md) (Kaggle) | Regression, log target | 1,460 | GAM | GAM, RMSE 27,417 | 27,417 vs 80,357 | Yes |
| [HCV Egypt](results/03_egypt.md) (UCI) | 4-class | 1,385 | Linear | GAM, macro F1 0.248 | 0.243 vs 0.250 | **No** |
| [Taiwan bankruptcy](results/04_bankruptcy.md) | Binary, 3.2% positive | 6,819 | Random forest | RF, PR-AUC 0.443 | 0.443 vs 0.032 | Yes |
| [Credit card fraud](results/05_fraud.md) (Kaggle, 60k sample) | Binary, 0.17% positive | 60,000 | Linear | Gradient boosting, PR-AUC 0.824 | 0.808 vs 0.002 | Yes |

### What the agents caught

- **House Prices:** the Strategist dropped `Id` and chose a log target. The Critic flagged that `SaleType`,
  `SaleCondition`, `MoSold` and `YrSold` are only known at the time of sale (unusable for pre-sale pricing),
  that missing `PoolQC`/`Alley` values mean "absent", and that `MSSubClass` is a category stored as a number.
- **HCV Egypt:** every model sat at chance, and Occam said so. The Critic also flagged that several ALT and RNA
  measurements are taken *after* the baseline biopsy, so they would not be available at prediction time.
- **Bankruptcy:** the Strategist dropped a constant column. The Critic diagnosed the neural net as a failed fit
  (Brier score worse than the baseline) rather than evidence against neural nets.
- **Credit card fraud:** the Critic noted that with only about 100 frauds (about 20 per fold) small PR-AUC
  differences are noise, and that shuffled CV with a `Time` column says nothing about later transactions.
  Linear was chosen: statistically tied with gradient boosting, at a fraction of the complexity.

### Occam chart and SHAP (bankruptcy data)

The dashed line is the one-SE cutoff, the dotted line the chance baseline.

![Occam rule](docs/images/occam_rule.png)

Low net income and high debt ratio push towards bankruptcy. For rare classes the explained rows are stratified
so positives are actually explained.

![SHAP beeswarm](docs/images/shap_beeswarm.png)

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

The agents run on a **Claude Pro/Max subscription** through the [Claude Agent SDK](https://docs.claude.com),
so no API key is needed: sign in once with `claude login`, or run `claude setup-token` and put the token in
`.env` as `CLAUDE_CODE_OAUTH_TOKEN`. Without a login, Occam runs in **offline mode**: every model is tested and
the rule still applies, but there is no agent reasoning.

CLI:

```bash
python cli.py --demo diabetes                      # full run
python cli.py --demo cancer --offline              # no agents
python cli.py data.csv target_column
python cli.py --demo diabetes --agents strategist  # test one agent
```

### Settings (`.env`)

| Variable | Values | Meaning |
|---|---|---|
| `OCCAM_PROFILE` | `dev`, `normal`, `demo` | All Haiku, Sonnet Critic, or Opus Critic |
| `OCCAM_CV_REPEATS` | `1` to `5` | CV repeats (3 for final results) |
| `OCCAM_EFFORT` | `low`, `medium`, `high` | Agent reasoning effort |

Agent replies are cached in `.occam_cache/`, so rerunning identical inputs is free.

## Project structure

```
app.py               Streamlit UI (chat-style agent feed, charts, transcript export)
cli.py               Command-line runner
occam/
  profiler.py        Data profile, ID detection, single-feature AUC
  models.py          Model catalogue with complexity ranks
  evaluate.py        Repeated CV, paired gaps, chance baseline, Occam rule, log-target clipping
  agents.py          Strategist, Critic, Judge (Claude Agent SDK, JSON schemas, cache)
  orchestrator.py    Runs the pipeline and streams events
  explain.py         SHAP for the chosen model
  charts.py          Occam chart and SHAP beeswarm (Altair)
results/             Agent transcripts from the 5 showcase runs
```

## Limitations and roadmap

- CV is shuffled, not time-ordered. Temporal splits are planned for data with a time column
- No decision-threshold tuning for classifiers yet. PR-AUC drives selection
- Hyperparameters are fixed. Occam compares model families, not tuned models
- Planned: hold-out test set, missing-value indicators, ordinal targets

## Licence

MIT
