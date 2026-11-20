# Overnight report (2026-11-02 00:03 UTC)

Lower is better; 1.0 = host reference. Public board = one test recording (noisy); private = the other.

## What ran

Smoothed-label TabPFN (test-day folds, lower is better):

| group | raw labels | 3-min median labels |
|---|---|---|
| forecast (bag5 v2) | 0.5787 | 0.5771 |
| hidden all | 0.5014 | 0.5142 |
| hidden B/G/D | 0.6218 | 0.6346 |
| hidden-future all | 0.5535 | 0.5591 |
| hidden-future B/G/D | 0.6013 | 0.6067 |
| missing (tab avg) | 0.7571 | 0.7770 |

Adopted for TabPFN: ['forecast'] (rule: better on all cameras and not >1% worse on the real hidden cameras).

- v11 vs v10, mean relative change per kind: {'forecast': 0.012, 'hidden': 0.0, 'hidden-future': 0.001, 'missing': 0.0}

## Submissions made

- v11: submitted
- v10: submitted
- v9: submitted

## Kaggle submissions (latest first)

```
ref  fileName        date                        description                                                                                                                status                     publicScore  privateScore  
--------  --------------  --------------------------  -------------------------------------------------------------------------------------------------------------------------  -------------------------  -----------  ------------  
57887705  v9.csv          2026-11-02 00:03:06.753000  v9: GBM ensembles + same-day missing + TabPFN (v2+latest) hidden/hidden-future + 4-seed TSMixup Chronos-2                  SubmissionStatus.COMPLETE  0.752                      
57887630  v10.csv         2026-11-02 00:02:37.550000  v10: v9 + same-day corr features (missing) + TabPFN forecaster (10/50/40 GBM/Chronos/TabPFN) + I-M cams for hidden TabPFN  SubmissionStatus.COMPLETE  0.728                      
57887526  v11.csv         2026-11-02 00:02:07.193000  v11: v10 + 5-bag TabPFN forecast + 3-min-median labels for GBM forecast and TabPFN forecast                                SubmissionStatus.COMPLETE  0.730                      
57879415  ens_v6_chr.csv  2026-11-01 17:45:53.917000  ens_v6_chr: v5 + hidden lead/lag+plaza feats + 50% fine-tuned Chronos-2 on forecast holes                                  SubmissionStatus.COMPLETE  0.810                      
57879124  ens_v5.csv      2026-11-01 17:32:47.593000  ens_v5: v4 ensemble + missing correction shrunk 0.5; 8-fold test-day CV ~0.77                                              SubmissionStatus.COMPLETE  0.819                      
57878331  ens_v4.csv      2026-11-01 16:58:43.173000  ens_v4: tuned 3-seed LGBM + CatBoost per kind, 6x missing sims; CV 0.717                                                   SubmissionStatus.COMPLETE  0.818                      
57877878  lgbm_v3.csv     2026-11-01 16:36:01.677000  lgbm_v3: + prayer-time features, train on train + other test day; CV(train-only) 0.796                                     SubmissionStatus.COMPLETE  0.809                      
57877710  lgbm_v1.csv     2026-11-01 16:27:38.947000  lgbm_v1: per-kind LightGBM (log-L1), CV 0.823                                                                              SubmissionStatus.COMPLETE  0.885
```

## Leaderboard

```
teamId  teamName                                        submissionDate              score  
--------  ----------------------------------------------  --------------------------  -----  
17247070  Fatimah Emd Eldin                               2026-11-02 00:03:06.753000  0.728  
17247984  ☞￣ᴥ￣☞    𝕿𝖔𝖓𝖞  𝕶𝖊𝖓𝖌𝖆                            2026-11-01 20:50:02.580000  0.771  
17247173  Mohammed Alsaleh                                2026-11-01 19:06:22.173000  0.773  
17247890  Zahma Zero (زحمة صفر)                           2026-11-02 00:03:02.720000  0.783  
17246997  [Deleted] 291606ae-8b7f-42cd-b6d8-0246e64cb1f5  2026-11-01 17:41:36.936000  0.794  
17245993  amjad alqasemi                                  2026-11-01 16:39:45.963000  0.811  
17248359  Ahmed AlDhuraibi                                2026-11-01 23:38:20.656000  0.816  
17245393  Gradient Boosting                               2026-11-01 11:05:01.110000  0.827  
17246911  Abdullah AlMohammedi                            2026-11-01 16:41:17.626000  0.874  
17247064  Discipulab                                      2026-11-01 18:28:47.393000  0.936  
17247836  Rouya Alahmadi                                  2026-11-01 20:36:25.600000  0.974  
17245459  Reference Baseline                              2026-11-01 11:25:59.896000  1.000  
```

## Next

2 submissions left today. Pick the 2 final submissions by validation + public score (default: best of v11/v10 + the other). Full log: docs/overnight_log.txt
