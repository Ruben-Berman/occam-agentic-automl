## Profiler
{
  "task": "regression",
  "target": "SalePrice",
  "n_rows": 1460,
  "n_features": 80,
  "n_numeric": 37,
  "n_categorical": 43,
  "n_over_p": 18.25,
  "missing_pct": 6.7,
  "n_duplicate_rows": 0,
  "id_like_columns": [
    "Id"
  ],
  "target_skew": 1.883,
  "target_min": 34900.0,
  "max_feature_corr": 0.882,
  "outlier_pct": 0.22,
  "skewed_features": 19,
  "nonlinearity_gap": 0.038,
  "top_features_mi": {
    "OverallQual": 0.5596,
    "GrLivArea": 0.4824,
    "TotalBsmtSF": 0.367,
    "YearBuilt": 0.3661,
    "GarageArea": 0.3658
  }
}

## Strategist
This is the Ames housing regression task (SalePrice, 1460 rows, 80 features, 43 categorical). The target is strongly right-skewed (skew 1.88) and positive, with a minimum of 34,900. Missingness is concentrated in a few mostly-empty columns, and n_over_p of 18.25 is comfortable, though nonlinearity_gap is small (0.038), so a linear model may be competitive.
Dropped columns: ['Id'] (Id is a unique row identifier (1460 unique values, id_like=true) and carries no predictive signal.)
Target transform: log (This is regression with a strongly right-skewed (1.88), non-negative target, so log1p reduces skew and the pipeline's clipping and expm1 back-transform keep predictions on the original scale.)
- linear: Required baseline. RidgeCV handles the correlated size and quality features (max feature corr 0.88) and the many one-hot columns, and the small nonlinearity_gap suggests it may already be near the best.
- lasso: Sparse L1 selection is useful with 43 categoricals expanding to many one-hot columns, and it can show whether a smaller feature set performs as well.
- gradient_boosting: Captures interactions and threshold effects among quality, area and year features, and handles the mixed numeric and encoded categorical inputs well.
- random_forest: A bagged-tree alternative that is robust to the skewed and outlier-prone features and gives a useful nonlinear comparison against boosting.

## Modeler
Cross-validated with 5 folds × 3 repeats, target transform: log.

## Critic
Verdict: test_more
- Linear and lasso are not reliably worse than gradient_boosting: gaps are 4024 (gap_se 5110) and 4498 (gap_se 6018). Both also have lower MAE (16154 and 15452 vs 16604). Their se is about 2.7-3x that of GB, which suggests a few very large errors in some folds drive RMSE. Likely causes are extrapolation on unusual houses after expm1, but fold-level residuals would be needed to confirm it.
- Random forest is reliably worse than GB (gap 2029, gap_se 656) but still within one SE of the best (threshold about -30925). GB wins the complexity tie on score. Linear and lasso fall outside the threshold (32431 and 32905).
- The families between linear (complexity 1) and the trees (5) are untested. A lower-complexity model within one SE of the best would change the choice. SVM (RBF, bounded extrapolation) and GAM (smooth nonlinearity) are the most informative. GAM may share the linear models' tail instability. Polynomial is not requested because degree-2 expansion of this many encoded features is very prone to overfitting.
- SaleType, SaleCondition, MoSold and YrSold are only known at the time of sale. They are not direct encodings of SalePrice, but if the model is meant to price a house before the sale, they are unavailable and should be dropped.
- Missing values in columns such as PoolQC, Alley, Fence, MiscFeature, FireplaceQu, MasVnrType and the garage and basement fields appear to mean 'feature absent'. Most-frequent imputation turns them into a real category, which loses information and may penalise the linear models in particular.
- MSSubClass is a nominal building-class code treated as numeric. This mainly hurts linear and smooth models.
- CV is shuffled rather than temporal across the YrSold values, so the scores do not measure performance on future sales.
Extra models tested: svm, gam

## Occam rule
Signal: yes (chosen model beats baseline by 52939.6603 ± 2437.9431)
Best: gam, chosen: gam, eligible: gam, gradient_boosting, random_forest

            model  complexity  fit_seconds       rmse        se        mae      r2        gap    gap_se
              gam           3         9.69 27417.0525 3171.5604 15358.6662  0.8775     0.0000    0.0000
gradient_boosting           5        39.88 28407.4570 2517.8142 16603.6014  0.8693   990.4045 1068.4934
    random_forest           5        54.02 30436.6454 2727.7380 17644.3705  0.8495  3019.5929 1094.1206
              svm           4         2.90 31303.2158 4132.2328 16830.9748  0.8407  3886.1633 2427.4428
           linear           1         3.84 32431.0624 6758.0717 16154.0573  0.8033  5014.0100 4580.4233
            lasso           1         4.77 32905.3803 7535.8295 15452.2699  0.7895  5488.3279 5440.4066
         baseline           0         1.21 80356.7128 3717.1158 55672.3376 -0.0371 52939.6603 2437.9431

## Explainer
SHAP for gam on 200 rows (target units).
Top features by mean |SHAP|:
- GrLivArea: 6825.63798, higher value raises prediction
- OverallQual: 6788.19312, higher value raises prediction
- 1stFlrSF: 6291.55703, higher value raises prediction
- Neighborhood: 5318.18834
- 2ndFlrSF: 4640.7858, higher value raises prediction
- OverallCond: 4557.82317, higher value raises prediction
- TotalBsmtSF: 4258.20463, higher value raises prediction
- BsmtFinSF1: 3894.39378, higher value raises prediction
- Fireplaces: 3173.75239, higher value raises prediction
- BsmtFinType1: 2895.52487

## Judge
GAM is selected for predicting SalePrice. It is also the best model on RMSE, and it clearly beats the chance-level baseline.
The one-standard-error rule keeps every model whose mean RMSE is within about $3,172 of the best (threshold -30,589). Three models qualify: GAM (complexity 3), gradient boosting (complexity 5) and random forest (complexity 5). GAM has the lowest complexity of the three, so it is chosen. GAM is also the top scorer, with RMSE about $27,417, R² 0.878 and MAE about $15,359. The baseline (training mean) has RMSE about $80,357, so the signal is real: the gap of $52,940 is far above 2 × gap_se ($2,438).
Trade-off: Nothing is given up against the best model, because GAM is the best model. Against the other eligible models: gradient boosting is about $990 worse on RMSE, but its gap_se is $1,068, so that difference is within noise. Random forest is about $3,020 worse, with gap_se $1,094, so that gap is reliable. Linear, lasso, SVM and the other models fall outside the threshold.
- Differences smaller than about 2 × gap_se are not reliable. Gradient boosting is essentially tied with GAM, so the choice between them rests on the rule and on small margins.
- Scores come from shuffled 5-fold CV repeated 3 times on 1,460 rows, not a temporal split. They do not measure how the model would perform on future sales.
- The pipeline drops only Id. SaleType, SaleCondition, MoSold and YrSold remain. These are known only at the time of sale, so if the goal is to price a house before it sells, they should be removed and the scores re-run.
- Missing values in fields such as PoolQC, Alley, Fence, FireplaceQu and the garage and basement fields probably mean 'feature absent'. Most-frequent imputation turns them into an ordinary category, which may lose information.
- MSSubClass is a nominal code but is treated as numeric. This mainly affects the smooth models.
- SHAP values are from the GAM and are in dollars (mean absolute effect). Top drivers: GrLivArea (~$6,826), OverallQual (~$6,788), 1stFlrSF (~$6,292), Neighborhood (~$5,318), 2ndFlrSF (~$4,641), OverallCond (~$4,558), TotalBsmtSF (~$4,258), BsmtFinSF1 (~$3,894), Fireplaces (~$3,174) and BsmtFinType1 (~$2,896). Larger living area, higher quality, condition and more fireplaces raise the predicted price. Neighborhood and BsmtFinType1 are categorical, so no single direction applies. These describe what the model uses, not what causes prices.
- The Critic's threshold figure (about -30,925) came from an earlier leaderboard. The current threshold is -30,589, and the selection is unchanged.