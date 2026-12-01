## Profiler
{
  "task": "classification",
  "target": "Bankrupt (1 if bankrupt, 0 otherwise)",
  "n_rows": 6819,
  "n_features": 30,
  "n_numeric": 30,
  "n_categorical": 0,
  "n_over_p": 227.3,
  "missing_pct": 0.0,
  "n_duplicate_rows": 0,
  "id_like_columns": [],
  "n_classes": 2,
  "minority_class_pct": 3.23,
  "imbalanced": true,
  "max_feature_corr": 0.962,
  "outlier_pct": 3.78,
  "skewed_features": 25,
  "top_features_mi": {
    "ROA(A) before interest and % after tax": 0.0368,
    "Net Income to Total Assets": 0.0367,
    "Debt ratio %": 0.0339,
    "Interest Coverage Ratio (Interest expense to EBIT)": 0.0335,
    "Retained Earnings to Total Assets": 0.033
  },
  "top_features_auc": {
    "Net Income to Total Assets": 0.883,
    "Retained Earnings to Total Assets": 0.875,
    "Total income/Total expense": 0.867,
    "ROA(A) before interest and % after tax": 0.863,
    "Debt ratio %": 0.855
  }
}

## Strategist
6,819 rows and 30 numeric financial-ratio features with no missing values or duplicates. The target is heavily imbalanced (3.23% bankrupt), 25 features are skewed, and some are highly collinear (max |corr| 0.962). Single features already carry signal (top AUC about 0.88), and n/p is about 227, so flexible models are feasible.
Dropped columns: ['Net Income Flag (1 if net income <0 for two years)'] (The column has n_unique = 1 (constant), so it carries no information and cannot discriminate between classes. It is not an identifier or a leak, but it should not be a feature.)
Target transform: none (The task is classification, so no target transform applies. The log transform is only for regression targets.)
- linear: Required baseline. Regularized logistic regression is a strong default for financial ratios and handles the collinearity through its penalty.
- gam: Per-feature splines can capture the non-linear, skewed ratio effects that linear logistic misses, while staying additive and interpretable.
- gradient_boosting: Histogram boosting handles skewed, non-linear, and interacting ratio effects well at this sample size and usually leads on tabular credit-style data.
- random_forest: A bagged-tree alternative that is robust to the skew and collinearity and provides a useful comparison against boosting.
- neural_net: Allowed because n/p is about 227 (above 10). It adds a different inductive bias, though it is less likely to win given the 3% minority class and no tuning.

## Modeler
Cross-validated with 5 folds × 3 repeats, target transform: none.

## Critic
Verdict: test_more
- Random forest and gradient boosting are statistically tied (gap 0.014, gap_se 0.028), so the data do not show that either is better. Both are inside the one-SE band (cutoff about 0.4227) at complexity 5.
- GAM (gap 0.049, gap_se 0.021) and linear (gap 0.094, gap_se 0.023) trail random forest by more than 2 x gap_se, although GAM only narrowly. GAM's gain over linear suggests non-linear effects. Interactions or a smooth kernel boundary have not been tested.
- SVM (complexity 4) and polynomial (complexity 2) were not tested. Either would be preferred over the tree models if it reached the one-SE band, so testing them could change the decision. Polynomial carries real overfitting risk: degree-2 terms from 29 features against about 220 positives with C=1.
- The neural net effectively failed: PR-AUC 0.215, se 0.058, recall 0.044 and a Brier score (0.047) worse than the baseline (0.031). This is probably unstable early stopping with a 3% minority class and no tuning, and it should not be read as evidence about neural nets in general.
- At the default 0.5 threshold recall is very low (random forest 0.156, gradient boosting 0.242). PR-AUC shows useful ranking, but the chosen model should not be used as a hard classifier at 0.5 without choosing a threshold on separate data.
- No leakage or identifier columns are evident from the names. Dropping the constant Net Income Flag is correct. Liability-Assets Flag and the income ratios are financial-statement values, assumed to be measured before the bankruptcy outcome.
Extra models tested: svm, polynomial

## Occam rule
Signal: yes (chosen model beats baseline by 0.4109 ± 0.0204)
Best: random_forest, chosen: random_forest, eligible: random_forest, gradient_boosting

            model  complexity  fit_seconds  pr_auc     se     f1  brier  precision  recall  pred_pos_rate    gap  gap_se
    random_forest           5        24.18  0.4431 0.0204 0.2496 0.0232     0.6665  0.1561         0.0076 0.0000  0.0000
gradient_boosting           5        14.71  0.4291 0.0308 0.3294 0.0245     0.5257  0.2424         0.0149 0.0140  0.0279
              gam           3         2.70  0.3940 0.0126 0.2361 0.0245     0.5450  0.1530         0.0089 0.0492  0.0207
           linear           1         1.04  0.3493 0.0179 0.2483 0.0264     0.4866  0.1697         0.0116 0.0938  0.0234
       polynomial           2        29.76  0.3079 0.0159 0.2845 0.0290     0.4284  0.2182         0.0171 0.1352  0.0248
              svm           4        21.93  0.2703 0.0183 0.0731 0.0295     0.5675  0.0394         0.0021 0.1728  0.0215
       neural_net           6         5.00  0.2150 0.0576 0.0741 0.0467     0.5622  0.0439         0.0028 0.2281  0.0591
         baseline           0         0.03  0.0323 0.0000 0.0323 0.0312     0.0323  0.0323         0.0323 0.4109  0.0204

## Explainer
SHAP for random_forest on 200 rows (probability of the positive (minority) class).
Explained rows are stratified: 100 minority and 100 majority rows, not the real mix (3.23% minority). Feature rankings reflect this mix.
Top features by mean |SHAP|:
- Debt ratio %: 0.04806, higher value raises prediction
- Net Income to Total Assets: 0.03913, higher value lowers prediction
- Degree of Financial Leverage (DFL): 0.03776, higher value lowers prediction
- Interest Coverage Ratio (Interest expense to EBIT): 0.03748, higher value lowers prediction
- Total income/Total expense: 0.02876, higher value lowers prediction
- Retained Earnings to Total Assets: 0.0244, higher value lowers prediction
- Cash/Total Assets: 0.02262, higher value lowers prediction
- Current Liability to Assets: 0.02172, higher value raises prediction
- ROA(A) before interest and % after tax: 0.01773, higher value lowers prediction
- Equity to Long-term Liability: 0.01561, higher value raises prediction

## Judge
Random forest is chosen. It beats chance by a wide margin (PR-AUC 0.443 vs 0.032), but it is weak as a hard classifier at the default 0.5 threshold.
The one-standard-error rule picked random_forest. Its PR-AUC is 0.443 with se 0.020, so the eligibility cutoff is about 0.423. Two models clear that cutoff: random_forest and gradient_boosting, both at complexity 5. The tie-break goes to the higher score, which is random_forest. The signal check passes: random_forest beats the chance baseline by 0.411, against a gap_se of 0.020. That is about 20 times the paired SE and far past the 2 x SE bar. The SVM (0.270) and polynomial (0.308) models, tested at the Critic's request, fall outside the band, so they do not change the choice.
Trade-off: Against the best model, the chosen model gives up nothing, since it is the best on the primary metric. The real trade-off is against gradient_boosting. That model is statistically tied (gap 0.014, gap_se 0.028), and it has higher recall (0.242 vs 0.156) and F1 (0.329 vs 0.250), but lower precision (0.526 vs 0.667). The rule keeps random_forest on ranking quality alone. Against GAM (gap 0.049, gap_se 0.021) and linear (gap 0.094, gap_se 0.023), random_forest is reliably better, so its extra complexity is justified on this metric.
- At the default 0.5 threshold, random_forest flags only 0.76% of rows as positive, against a 3.23% base rate. Recall is 0.156 and precision is 0.667. If the model will be used as a classifier, choose a threshold on separate data first. PR-AUC describes ranking quality, not a finished decision rule.
- The top two models are a statistical tie, so choosing random_forest over gradient_boosting is a tie-break, not an established winner.
- CV is shuffled rather than temporal. If the rows are company-years, scores may be optimistic about future years.
- Several features are highly correlated (max r 0.962), so SHAP importance can be split across them. Treat the rankings as rough.
- Outlier handling is absent (3.78% of rows flagged, not clipped), and no class weighting or resampling was used. Tree models are fairly robust to both, but the probabilities are not calibrated for the minority class.