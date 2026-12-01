## Profiler
{
  "task": "regression",
  "target": "target",
  "n_rows": 442,
  "n_features": 10,
  "n_numeric": 10,
  "n_categorical": 0,
  "n_over_p": 44.2,
  "missing_pct": 0.0,
  "n_duplicate_rows": 0,
  "id_like_columns": [],
  "target_skew": 0.441,
  "target_min": 25.0,
  "max_feature_corr": 0.897,
  "outlier_pct": 0.0,
  "skewed_features": 0,
  "nonlinearity_gap": 0.011,
  "top_features_mi": {
    "bmi": 0.171,
    "s5": 0.1438,
    "s4": 0.1131,
    "s6": 0.1058,
    "bp": 0.066
  }
}

## Strategist
Clean, fully numeric regression dataset: 442 rows, 10 features, no missing values, no duplicates, no outliers, and no id-like columns. The target is mildly right-skewed (skew 0.44) with a minimum of 25. The nonlinearity gap is small (0.011), so the signal looks largely linear, though max feature correlation of 0.897 indicates multicollinearity. bmi, s5, s4 and s6 carry the most mutual information with the target.
Dropped columns: none (No id-like columns, no leakage indicators, and no duplicates. The high feature correlation (0.897) is handled by ridge/lasso regularisation, so dropping features is unnecessary.)
Target transform: none (Target skew is only 0.44, which is not strong, and the target is bounded well away from zero (min 25). A log transform is not clearly justified, so the original scale is kept and metrics stay directly interpretable.)
- linear: Required baseline. Ridge handles the strong feature correlation (0.897) and the small nonlinearity gap suggests a linear fit is close to sufficient.
- lasso: Sparse L1 alternative to test whether shrinking weak features (e.g. sex, age, bp) to zero helps generalisation under the one-SE rule.
- gam: Tests for mild per-feature nonlinearity (e.g. bmi, s5) without interactions, which fits the low nonlinearity gap while keeping the model interpretable.
- random_forest: Non-parametric tree ensemble to check whether any nonlinear or interaction structure is being missed. Sample size of 442 is adequate for it.
- gradient_boosting: Boosted trees are often the strongest option on small tabular data, so they are worth testing as an upper bound on performance.

## Modeler
Cross-validated with 5 folds × 3 repeats, target transform: none.

## Critic
Verdict: test_more
- linear and lasso are statistically tied (gap 0.0035, gap_se 0.16). Both have complexity 1, so the fixed rule's tie-break by score applies; the data does not show that either one predicts better.
- gam is not reliably worse than linear (gap 0.61, gap_se 0.86), so there is no evidence for or against mild per-feature nonlinearity. It also gives no gain that would justify more complexity.
- gradient_boosting is reliably worse than linear (gap 4.84, gap_se 1.42). This is consistent with overfitting on 442 rows under fixed, untuned settings. random_forest is worse on average, but its gap (2.66, gap_se 1.57) is within 2 x gap_se.
- Smooth low-order interactions have not been tested directly: gam excludes them and the tree models are a noisy probe at this sample size. A degree-2 polynomial with ridge penalty would close this gap. It is unlikely to displace linear, which would require beating it by more than the best model's SE.
- No leakage or identifier concerns: no column name suggests the target, outcome or future information, and none is id-like. Keeping all columns and leaving the target untransformed is reasonable. No model failed, and linear clearly beats the baseline (gap 22.3, gap_se 1.88).
Extra models tested: polynomial

## Occam rule
Signal: yes (chosen model beats baseline by 22.3240 ± 1.8831)
Best: linear, chosen: linear, eligible: linear, lasso, gam

            model  complexity  fit_seconds    rmse     se     mae      r2     gap  gap_se
           linear           1         0.41 54.7239 1.2629 44.4320  0.4885  0.0000  0.0000
            lasso           1         1.68 54.7273 1.2114 44.5415  0.4885  0.0035  0.1639
              gam           3         0.64 55.3317 1.6220 44.7598  0.4762  0.6079  0.8603
       polynomial           2         0.53 56.3191 1.5830 44.8874  0.4561  1.5953  1.3569
    random_forest           5        12.28 57.3850 1.9799 46.6559  0.4358  2.6612  1.5741
gradient_boosting           5         5.20 59.5656 1.8540 47.2476  0.3917  4.8417  1.4218
         baseline           0         0.39 77.0479 1.3847 65.8494 -0.0070 22.3240  1.8831

## Explainer
SHAP for linear on 200 rows (target units).
Top features by mean |SHAP|:
- s5: 25.42527, higher value raises prediction
- s1: 23.1132, higher value lowers prediction
- bmi: 20.81592, higher value raises prediction
- bp: 13.18401, higher value raises prediction
- s2: 12.83948, higher value raises prediction
- sex: 11.20202, higher value lowers prediction
- s4: 5.56427, higher value raises prediction
- s6: 2.26055, higher value raises prediction
- s3: 1.08526, higher value raises prediction
- age: 0.34084, higher value lowers prediction

## Judge
Chosen model: linear regression (RidgeCV). It clearly beats the predict-the-mean baseline and is also the top-scoring model on the leaderboard.
The one-standard-error rule keeps the simplest model whose CV score is within one SE of the best. Linear has the best RMSE (54.72), so the threshold is 55.99. Linear, lasso and gam all clear that threshold. Linear and lasso both have complexity 1, so the tie went to linear on score. Gam is more complex, so it loses. Linear beats the baseline (RMSE 77.05) by 22.3 with gap_se 1.88, far outside the noise, so occam_selection.signal is true. No columns were dropped and the target was not transformed. The profile fits this choice: 442 rows, 10 numeric features, no missing values, no duplicates, and a very small nonlinearity gap (0.011). Target skew is mild (0.44), so leaving the target untransformed is reasonable.
Trade-off: Linear gives up nothing measurable on this leaderboard. Lasso is a statistical tie (gap 0.0035, gap_se 0.16). Gam is not reliably worse (gap 0.61, gap_se 0.86). The polynomial model, which the Critic asked for and which was tested afterwards, came in at gap 1.60 (gap_se 1.36). That is just outside eligibility, so it does not change the choice. Random forest is worse on average (gap 2.66), but within about 2 x gap_se, so that difference is not clearly real. Gradient boosting is reliably worse (gap 4.84, gap_se 1.42), which fits overfitting on 442 rows with untuned settings.
- Linear and lasso are statistically tied. The choice between them is a tie-break by design, not evidence that linear predicts better.
- The fit is only moderate in absolute terms: RMSE about 54.7, MAE about 44.4, R2 about 0.49. The model explains about half the variance, so predictions for any one patient will be far off.
- SHAP values describe this fitted linear model only. They are not causal effects.
- Several features are strongly correlated (max feature correlation 0.897). Credit is shared among them, so individual SHAP values and directions for correlated features can be unstable.
- The tree and neural models were run with fixed, untuned settings. A tuned version could rank differently, though the rule only uses what was tested here.
- The Critic's requested polynomial model was tested after the first leaderboard. Its result is included above and does not change the selection.