## Profiler
{
  "task": "classification",
  "target": "Baselinehistological staging",
  "n_rows": 1385,
  "n_features": 28,
  "n_numeric": 28,
  "n_categorical": 0,
  "n_over_p": 49.46,
  "missing_pct": 0.0,
  "n_duplicate_rows": 0,
  "id_like_columns": [],
  "n_classes": 4,
  "minority_class_pct": 23.97,
  "imbalanced": false,
  "max_feature_corr": 0.446,
  "outlier_pct": 0.0,
  "skewed_features": 1,
  "top_features_mi": {
    "ALT after 24 w": 0.039,
    "ALT 1": 0.0295,
    "Headache": 0.028,
    "ALT 48": 0.0277,
    "Age": 0.0255
  }
}

## Strategist
Classification with 4 target classes, 1385 rows and 28 numeric features, with no missing values, no duplicates and no id-like columns. The classes are only moderately imbalanced (minority 24%), and n/p is about 49, so the sample is large relative to the feature count. Feature correlations are modest (max 0.45), and the strongest mutual-information signals are liver enzyme (ALT) trajectories, headache and age.
Dropped columns: none (No id-like columns and no obvious target leakage. "Baseline histological Grading" is a separate baseline clinical measurement rather than the staging target itself, so it is kept as a feature; worth checking its correlation with the target if results look suspiciously strong.)
Target transform: none (The task is classification, so no log transform applies.)
- linear: Required baseline. Multinomial logistic regression is a strong first check when correlations are modest and n/p is large.
- gam: Per-feature splines can capture the nonlinear ALT and age effects while keeping the model interpretable and additive.
- random_forest: Bagged trees handle mixed binary and continuous clinical features and nonlinear interactions without tuning.
- gradient_boosting: Histogram boosting is often the strongest tabular learner at this size, and n/p of about 49 gives it enough data to fit well.
- svm: An RBF kernel can model smooth nonlinear boundaries across the standardized continuous features, providing a different inductive bias to compare against.

## Modeler
Cross-validated with 5 folds × 3 repeats, target transform: none.

## Critic
Verdict: accept
- No detectable signal: every non-baseline model is at or below the chance baseline in macro F1 (baseline 0.250; GAM 0.248, gradient boosting 0.245, random forest 0.244, linear 0.243, SVM 0.225). No model should be presented as predictive, whichever one the one-SE rule picks.
- GAM, gradient boosting, random forest and linear are statistically tied with the baseline and with each other (gaps of 0.002 to 0.007 against gap_se of 0.012 to 0.018). Their ranking is noise.
- SVM has slightly higher accuracy (0.262 vs 0.250) but the lowest macro F1, with a gap of 0.025 and gap_se of 0.013, just under 2 x gap_se. This is not reliable evidence of signal or of a real difference.
- Temporal leakage: the target is baseline staging, but ALT4 to ALT 48, ALT after 24 w, RNA 4, RNA 12, RNA EOT and RNA EF are measured after baseline. They would not be available at prediction time and should be dropped in any real use, although they have not inflated these scores. The Strategist's 'no obvious target leakage' statement misses this.
- 'Baseline histological Grading' probably comes from the same assessment as staging, so check whether it would be available before staging is known. The scores give no sign that it leaks the target.
- The 4 stages are likely ordinal but are modelled as unordered classes. With results at chance, check that the target labels are correctly aligned with the rows and question whether the data are informative (or possibly synthetic) before trying further models.
- The untested polynomial and neural_net models are not worth adding: flexible models already show no signal, and extra candidates would mainly add chances of a spurious win.

## Occam rule
Signal: NO DETECTABLE SIGNAL (chosen model beats baseline by -0.0067 ± 0.0134)
Best: gam, chosen: linear, eligible: linear, gam, gradient_boosting, random_forest

            model  complexity  fit_seconds  f1_macro     se  accuracy    gap  gap_se
         baseline           0         0.01    0.2500 0.0000    0.2503 0.0000  0.0000
              gam           3         1.48    0.2480 0.0138    0.2505 0.0020  0.0138
gradient_boosting           5        32.88    0.2449 0.0177    0.2472 0.0051  0.0177
    random_forest           5        13.22    0.2444 0.0123    0.2491 0.0056  0.0123
           linear           1         0.36    0.2433 0.0134    0.2486 0.0067  0.0134
              svm           4         7.53    0.2246 0.0129    0.2623 0.0254  0.0129

## Explainer
SHAP beeswarm is only shown for regression and binary classification.

## Judge
No model beats chance on this data. The one-SE rule picks linear, but it should not be used for prediction.
The rule chose linear because it is the simplest model (complexity 1) whose mean macro F1 (0.243) clears the eligibility threshold (0.234, which is the best score of 0.248 minus its SE of 0.014). Linear, GAM, gradient boosting and random forest are all eligible. Linear has the lowest complexity, so it wins. SVM falls below the threshold at 0.225. The signal check failed: the chance baseline scores 0.250, and no model beats it by more than 2 x the paired SE, so occam_selection.signal is false.
Trade-off: Compared with the best model (GAM, 0.248), linear gives up 0.007 macro F1. The gap is about half its gap_se of 0.013, so it is not a reliable difference. Linear is also 0.007 below the chance baseline itself, which is not a real edge. Its advantages are simplicity and interpretability. Gradient boosting and random forest are statistically tied with it and cost more complexity for no measurable gain.
- Signal is false. Every non-baseline model is at or below chance (macro F1 0.25 for 4 classes). Do not describe any model as predictive.
- SVM has slightly higher accuracy (0.262 vs 0.250) but the lowest macro F1 (gap 0.025, gap_se 0.013, just under 2 x gap_se). This is not reliable evidence of a real difference either way.
- Possible temporal leakage: ALT 4 to ALT 48, ALT after 24 w, and RNA 4, RNA 12, RNA EOT and RNA EF are measured after baseline staging. drop_columns is empty, so they were kept. The scores do not show inflation, but they would not be available at prediction time and should be removed in any real use.
- Check whether 'Baseline histological Grading' comes from the same assessment as staging and would be available before staging is known.
- Since results sit at chance, first verify that the target labels align with the rows. The Critic raised the possibility of misalignment or synthetic data. This is a question to check, not a finding.
- The 4 stages are likely ordinal but were modelled as unordered classes. This does not change the conclusion, but an ordinal approach could be tried later if there is real signal to model.
- No SHAP summary was produced, so there are no model-based drivers to report. The top mutual-information features (ALT after 24 w, ALT 1, Headache, ALT 48, Age) show only univariate association. They did not translate into predictive lift, and they are subject to the leakage concern above.
- The Critic accepted the run. Polynomial and neural_net were not tested and are not recommended given the lack of signal in the flexible models.