# TASK 09: Final one-time evaluation on Test 2015 (Scenario A)

Generated: 2026-12-05 20:08 | Test rows: 283,026 | Val rows: 162,570

## 1. Scope and protocol

- Cohort: LendingClub accepted loans, 36-month term, issued 2007–2015. Target: Charged Off / Default = 1, Fully Paid = 0.
- Temporal split: Train 2007–2013, Validation 2014, Test 2015 (out-of-time).
- Candidates: LR A and XGB A (application-time features, 99 processed columns), each with a Platt calibrator.
- Pipeline on Test: frozen preprocessor (transform only) -> frozen model raw probability -> frozen Platt calibrator applied once -> frozen Max-F1 threshold.
- Nothing was retrained, refitted or tuned after Test was opened. Thresholds were recorded before Test scoring and not changed. Test was scored exactly once.
- Integrity: models loaded from disk reproduced the Validation probabilities used for threshold selection exactly (raw diff 0, calibrated diff < 1e-7).

## 2. Frozen artifacts

```text
                                                                                                      sha256
lr_application_v1.joblib                    77abd303ea2d64c9d85bb97b6aa3a8b3e4b6934ae16fd30d66312a933c2cdbac
xgb_application_v1.json                     ba3d198f872d7f42c34c49114d853ae90fac58a004bfc01d09b4b63683e89743
xgb_application_v1_meta.joblib              54de475999e0e1a4f5330ca8c31e055866fb09668b7c07b91c36b9c8b5c4e133
calibrator_platt_lr_application_v1.joblib   089e35075d1f10ad6516d4fb41db43e25510ca3b0cca8112bd3454d67ec43e15
calibrator_platt_xgb_application_v1.joblib  1866e0b7ddaef24b2fa3de53ba3d5b3e724af89b6d5907f2759244dfe72e11f5
preprocessor_application_v1.joblib          69c82b3e5458c85a1c9f5dc47bf4e137e8fe510b6d14b48994724a1f8f7f3e19
feature_config_v1.json                      bc36b937e55ea6489a7ebdb1c4d282c313e8fc7257b67ceb3a59d211a3b24227
```

Frozen thresholds (Max-F1 on Platt-calibrated Validation 2014 scores):

- LR A: 0.15448559820652008
- XGB A: 0.1573256254196167

## 3. Test 2015 results

```text
                   LR A   XGB A
ROC_AUC          0.6803  0.6866
PR_AUC           0.2558  0.2667
Brier            0.1205  0.1197
LogLoss          0.3955  0.3929
mean_PD_%       13.6214 13.6722
observed_%      14.8863 14.8863
PD_minus_obs_pp -1.2649 -1.2141
threshold        0.1545  0.1573
precision        0.2425  0.2454
recall           0.5458  0.5593
F1               0.3358  0.3411
flagged_%       33.5036 33.9276
```

```text
      LR A   XGB A
TP   22996   23564
FP   71828   72460
FN   19136   18568
TN  169066  168434
```

## 4. Paired bootstrap, XGB A − LR A (B=200, identical resampled rows, seed 42)

```text
                      delta_XGB_minus_LR  CI_2.5%  CI_97.5%  share_XGB_better
ROC_AUC                          0.00628  0.00509   0.00753           1.00000
PR_AUC                           0.01095  0.00913   0.01287           1.00000
Brier (lower=better)            -0.00078 -0.00089  -0.00067           1.00000
```

## 5. Validation 2014 vs Test 2015

```text
                 LR A Val  LR A Test  LR A Δ  XGB A Val  XGB A Test  XGB A Δ
ROC_AUC            0.6738     0.6803  0.0065     0.6823      0.6866   0.0043
PR_AUC             0.2340     0.2558  0.0218     0.2436      0.2667   0.0231
Brier              0.1132     0.1205  0.0073     0.1125      0.1197   0.0072
LogLoss            0.3775     0.3955  0.0179     0.3749      0.3929   0.0180
mean_PD_%         13.7263    13.6214 -0.1049    13.7178     13.6722  -0.0457
observed_%        13.7264    14.8863  1.1599    13.7264     14.8863   1.1599
PD_minus_obs_pp   -0.0001    -1.2649 -1.2648    -0.0086     -1.2141  -1.2055
precision          0.2219     0.2425  0.0206     0.2270      0.2454   0.0184
recall             0.5556     0.5458 -0.0098     0.5665      0.5593  -0.0072
F1                 0.3172     0.3358  0.0186     0.3241      0.3411   0.0170
flagged_%         34.3649    33.5036 -0.8613    34.2529     33.9276  -0.3253
```

Brier skill score vs constant base-rate forecast: LR A 0.0443 (Val) -> 0.0491 (Test); XGB A 0.0502 (Val) -> 0.0552 (Test).

Note: Validation calibration figures are in-sample, because the Platt calibrators were fitted on all of Validation 2014.

## 6. Calibration by decile, Test 2015

### LR A

```text
         n  mean_PD  observed  abs_err_pp
dec                                      
1    28303   3.8670    3.4413      0.4257
2    28303   6.2497    6.3315      0.0818
3    28302   7.9790    8.4164      0.4374
4    28303   9.5956   10.7303      1.1347
5    28302  11.2616   12.7941      1.5325
6    28303  13.0602   15.0125      1.9524
7    28302  15.1255   17.0907      1.9651
8    28303  17.6990   20.2841      2.5851
9    28302  21.3691   23.8711      2.5021
10   28303  30.0074   30.8907      0.8833
```

Max decile error 2.59 pp; weighted mean error 1.35 pp; under-predicted deciles 9/10.

### XGB A

```text
         n  mean_PD  observed  abs_err_pp
dec                                      
1    28303   3.2279    3.3389      0.1110
2    28303   5.7418    6.1160      0.3742
3    28302   7.6344    8.3280      0.6936
4    28303   9.4233   10.0590      0.6357
5    28302  11.2608   12.7447      1.4839
6    28303  13.2415   14.8924      1.6509
7    28302  15.4919   17.1189      1.6271
8    28303  18.2346   20.2417      2.0071
9    28302  22.0622   24.0937      2.0315
10   28303  30.4034   31.9295      1.5261
```

Max decile error 2.03 pp; weighted mean error 1.21 pp; under-predicted deciles 10/10.

## 7. Quarterly drift, 2014Q1–2015Q4 (frozen thresholds)

### LR A

```text
            n   obs_%    PD_%  gap_pp    ROC  PR_AUC  recall  precision  flagged_%
2014Q1  34074 12.8661 13.5175  0.6514 0.6686  0.2156  0.5433     0.2109    33.1455
2014Q2  37881 13.5450 13.6181  0.0730 0.6718  0.2295  0.5461     0.2181    33.9115
2014Q3  40595 13.6298 13.5027 -0.1271 0.6782  0.2406  0.5435     0.2228    33.2529
2014Q4  50020 14.5282 14.1319 -0.3963 0.6741  0.2439  0.5791     0.2309    36.4414
2015Q1  56568 14.8335 13.9461 -0.8874 0.6758  0.2503  0.5627     0.2365    35.3026
2015Q2  64222 15.3810 13.8372 -1.5439 0.6779  0.2588  0.5521     0.2474    34.3325
2015Q3  73567 14.5785 13.4732 -1.1053 0.6829  0.2563  0.5417     0.2402    32.8816
2015Q4  88669 14.8169 13.3809 -1.4360 0.6829  0.2572  0.5336     0.2450    32.2717
```

### XGB A

```text
            n   obs_%    PD_%  gap_pp    ROC  PR_AUC  recall  precision  flagged_%
2014Q1  34074 12.8661 13.4139  0.5478 0.6778  0.2276  0.5486     0.2161    32.6554
2014Q2  37881 13.5450 13.4566 -0.0885 0.6817  0.2408  0.5537     0.2270    33.0456
2014Q3  40595 13.6298 13.5363 -0.0934 0.6859  0.2476  0.5559     0.2264    33.4647
2014Q4  50020 14.5282 14.2700 -0.2582 0.6815  0.2530  0.5943     0.2340    36.8952
2015Q1  56568 14.8335 14.0358 -0.7976 0.6815  0.2598  0.5728     0.2382    35.6650
2015Q2  64222 15.3810 13.9132 -1.4678 0.6837  0.2719  0.5622     0.2469    35.0254
2015Q3  73567 14.5785 13.5203 -1.0582 0.6894  0.2638  0.5590     0.2446    33.3193
2015Q4  88669 14.8169 13.3915 -1.4254 0.6897  0.2703  0.5488     0.2500    32.5288
```

## 8. Conclusions

1. **Best candidate: XGB A + Platt.** It beats LR A on every Test metric: ΔROC +0.0063 [+0.0051; +0.0075], ΔPR-AUC +0.0109 [+0.0091; +0.0129], ΔBrier -0.00078. All bootstrap resamples favour XGB A. The margin is statistically clear but small in absolute terms.
2. **Discrimination did not degrade out of time.** ROC AUC Val -> Test: LR A 0.6738 -> 0.6803, XGB A 0.6823 -> 0.6866. Quarterly XGB A ROC in 2015 ranges 0.6815–0.6897. The rise in PR-AUC is driven mainly by the higher Test base rate and is not an improvement in itself.
3. **Calibration shifted in level.** Test mean PD 13.67% (XGB A) and 13.62% (LR A) against 14.89% observed, i.e. under-prediction of 1.21 / 1.26 pp. The reliability curves stay parallel to the diagonal (ranking and slope preserved). The gap widens during 2015: mean PD (XGB A) falls 14.04% -> 13.39% while the observed rate stays 14.58–15.38%. This is consistent with drift in the default level for a given risk profile (hypothesis, not proven). The increase in Brier is explained by the higher base rate; Brier skill score is slightly higher on Test than on Validation.
4. **Frozen thresholds remain usable but drift.** Test recall 0.559 vs 0.566 on Val (XGB A), flagged 33.9% vs 34.3%. Within 2015 the flagged share moves 35.7% -> 32.5% and recall 0.573 -> 0.549, following the downward PD drift.
5. **LR A** stays close to XGB A and is the interpretable benchmark / challenger.

## 9. Limitations

- Platt calibrators were fitted on all of Validation 2014, and Max-F1 thresholds were selected on the same calibrated Validation scores. Threshold selection is therefore not independent of calibration, and Validation calibration metrics are in-sample.
- The Max-F1 threshold is a validation-derived operating threshold, not a bank-approved business threshold. No cost matrix or risk appetite was applied.
- Test 2015 row count and default rate were printed during the data split (TASK 02), and an unused Test matrix was built then. Neither was used for any modelling, calibration or threshold decision.
- Numerical note: Cell 78 recorded thresholds on float32 calibrated scores; the canonical pipeline is float64. XGB A Validation TP differs by one boundary row (12,642 vs 12,641). Test rows within 1e-6 of the threshold: LR A 2, XGB A 3.
- Accepted loans only (no reject inference), 36-month term only, one lender, vintages 2007–2015.
- Fairness / disparate-impact analysis is outside the scope of this report.
- **The models are not claimed to be production-ready.**

## 10. Recommendation

- Keep XGB A + Platt as the primary candidate and LR A + Platt as the interpretable benchmark.
- Before any operational use: recalibrate on the most recent matured vintages; monitor calibration gap, feature PSI and recall at threshold quarterly; set a business threshold from a cost matrix / risk appetite; obtain an independent model validation.

## 11. Environment

Python 3.12.10, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1, xgboost 3.4.1.
