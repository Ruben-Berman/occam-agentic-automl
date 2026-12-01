## Profiler
{
  "task": "classification",
  "target": "Class",
  "n_rows": 60000,
  "n_features": 30,
  "n_numeric": 30,
  "n_categorical": 0,
  "n_over_p": 2000.0,
  "missing_pct": 0.0,
  "n_duplicate_rows": 74,
  "id_like_columns": [],
  "n_classes": 2,
  "minority_class_pct": 0.17,
  "imbalanced": true,
  "max_feature_corr": 0.528,
  "outlier_pct": 1.37,
  "skewed_features": 17,
  "top_features_mi": {
    "V14": 0.0085,
    "V17": 0.0082,
    "V12": 0.008,
    "V10": 0.0076,
    "V11": 0.007
  },
  "top_features_auc": {
    "V14": 0.952,
    "V4": 0.935,
    "V12": 0.928,
    "V11": 0.923,
    "V3": 0.914
  },
  "duplicates_dropped": true
}

## Strategist
Binary classification on 60,000 rows and 30 numeric features (Time, V1–V28, Amount) with no missing values and no categoricals. The positive class is very rare (0.17%), and V14, V4, V12, V11 and V3 carry the most univariate signal (AUC 0.91–0.95), suggesting a few strong, partly nonlinear signals in a heavily imbalanced problem.
Dropped columns: none (No id-like or leaking columns were identified. Time and Amount are plausible predictors and are kept.)
Target transform: none (This is classification, so the log transform does not apply.)
Note: SVM skipped: 59,926 rows is above the 20,000-row limit.
- linear: Required baseline. Logistic regression gives a transparent reference point, and the strong single-feature AUCs suggest a linear score may already be competitive.
- gam: Per-feature splines capture nonlinear effects of the strongest V features (such as V14 and V4) without interactions, which is a cheap step up from linear.
- random_forest: Bagged trees handle the skewed, heavy-tailed V features and nonlinear thresholds without scaling concerns, and offer a robust nonlinear comparison.
- gradient_boosting: Histogram boosting is usually the strongest option on tabular data of this size and tends to excel on fraud-style problems with rare positives and nonlinear interactions.

## Modeler
Cross-validated with 5 folds × 3 repeats, target transform: none.

## Critic
Verdict: accept
- Statistical tie: with gradient_boosting as best, linear (gap 0.0164, gap_se 0.016), random_forest (gap 0.0165, gap_se 0.012) and gam (gap 0.0399, gap_se 0.027) all have gaps below 2 x gap_se. The ranking among them is not reliable.
- Very few positives (0.17% of about 60k rows, roughly 100 in total and about 20 per validation fold), so se of about 0.03-0.04 is large and small PR-AUC differences should not be read as real.
- The one-SE threshold is about 0.788 (0.8243 - 0.0359). Linear (0.8079) is eligible and has the lowest complexity, while gam (0.7844) falls just below. An extra model could change the choice only by raising the best score by a clear margin.
- No further models requested. Polynomial logistic expands to several hundred features with few positives and carries a high overfitting risk, and an untuned MLP with early stopping is likely to be unstable at this imbalance. Neither is likely to displace linear.
- No leakage found: there are no id-like or outcome-named columns, and max feature correlation is moderate. Keeping Time is acceptable, but the shuffled (non-temporal) CV does not show how performance holds on later transactions, so report it as that limitation.
- At the default 0.5 threshold recall is only about 0.69-0.75. Brier scores (0.0005 for all four models) do not separate them. Any operating threshold needs to be set separately before deployment.

## Occam rule
Signal: yes (chosen model beats baseline by 0.8062 ± 0.0309)
Best: gradient_boosting, chosen: linear, eligible: linear, gradient_boosting, random_forest

            model  complexity  fit_seconds  pr_auc     se     f1  brier  precision  recall  pred_pos_rate    gap  gap_se
gradient_boosting           5        47.05  0.8243 0.0359 0.8283 0.0005     0.9380  0.7481         0.0014 0.0000  0.0000
           linear           1         5.62  0.8079 0.0309 0.8059 0.0005     0.9305  0.7214         0.0013 0.0164  0.0160
    random_forest           5       330.92  0.8078 0.0349 0.8088 0.0005     0.9054  0.7410         0.0014 0.0165  0.0120
              gam           3        13.37  0.7844 0.0365 0.7905 0.0005     0.9353  0.6922         0.0013 0.0399  0.0269
         baseline           0         0.20  0.0017 0.0000 0.0017 0.0017     0.0017  0.0017         0.0017 0.8226  0.0359

## Explainer
SHAP for linear on 200 rows (probability of the positive (minority) class).
Explained rows are stratified: 100 minority and 100 majority rows, not the real mix (0.17% minority). Feature rankings reflect this mix.
Top features by mean |SHAP|:
- V14: 0.1564, higher value lowers prediction
- V4: 0.05454, higher value raises prediction
- V16: 0.04508, higher value lowers prediction
- V12: 0.04273, higher value lowers prediction
- V10: 0.03689, higher value lowers prediction
- V5: 0.02519, higher value raises prediction
- V7: 0.02279, higher value lowers prediction
- V17: 0.0209, higher value lowers prediction
- V11: 0.0201, higher value raises prediction
- V8: 0.01785, higher value lowers prediction

## Judge
Linear model chosen. The signal is real, and it is the simplest model within one standard error of the best.
The baseline (chance level in class proportions) scores PR-AUC 0.002. Linear scores 0.808, a gap of 0.806 with a paired SE of 0.031, so the model clearly beats chance. The best model is gradient boosting at 0.824, which sets a one-SE threshold of 0.788. Linear (complexity 1) and random forest (complexity 5) both clear that threshold. The rule picks linear because it is the simplest of them.
Trade-off: Compared with the best model (gradient boosting), linear gives up about 0.016 PR-AUC (gap 0.016, gap_se 0.016). That gap is smaller than 2 x gap_se, so it is not a reliable difference. Gradient boosting also looks somewhat better on F1 (0.828 vs 0.806) and recall (0.748 vs 0.721). In return, linear is simpler and its effects are easier to explain.
- Only about 100 minority-class rows exist in total, roughly 20 per validation fold. The SEs of 0.03 to 0.04 are large, so small PR-AUC differences between models should not be read as real.
- Linear, random forest and gradient boosting are statistically close. Random forest's gap (0.0165, gap_se 0.012) is also below 2 x gap_se, so the ranking among the top models is not firm.
- At the default 0.5 threshold, linear catches about 72% of minority-class rows (precision 0.93). Its predicted positive rate is 0.13%, slightly below the true 0.17%. No threshold tuning was done, so any operating threshold must be set separately before use.
- Brier scores are identical (0.0005) across the top models, so this analysis does not separate them on calibration.
- CV is shuffled 5-fold repeated 3 times, not a temporal split. Nothing here shows how the model performs on data from a later period.
- Exact duplicate rows (74) were dropped before CV. There was no resampling, class weighting or outlier clipping, so the model was trained on the natural class imbalance.
- SHAP values describe the fitted linear model, not causes. They were computed on a stratified sample of 100 minority and 100 majority rows, not the real mix, so the rankings reflect that balanced sample. Top drivers by mean |SHAP| for the positive class: V14 (0.156, higher value lowers the predicted probability), V4 (0.055, raises), V16 (0.045, lowers), V12 (0.043, lowers), V10 (0.037, lowers). V5, V7, V17, V11 and V8 follow with smaller effects. Treat these as associations within this model, not causal drivers.
- The Critic found no leakage: there are no id-like or outcome-named columns, and max feature correlation is moderate (0.53).