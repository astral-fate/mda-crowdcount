# Related work: Madinah crowd-count forecasting, virtual sensing and imputation

Compiled 2026-11-01 from Semantic Scholar Graph API, arXiv and web/GitHub/Hugging Face searches. Every GitHub/HF/PyPI link below was checked and returned HTTP 200 on this date. Citation counts (c=) come from Semantic Scholar.

**Task map:** T1 = forecast (1–15 min ahead, visible camera); T2 = hidden (virtual sensing of a camera hidden all recording); T3 = hidden-future (forecast that hidden camera); T4 = missing (fill 5–20 min gaps).

**Data constraints that drive every choice:** about 6 training recordings (~13k rows, ~1 k minutes per camera); 13 anonymous cameras, 5 of which appear only in test; strong prayer-locked surges; the label is itself a crowd-counter estimate (noisy). The host's GBM baseline scores ~0.81. Heavy deep spatio-temporal GNNs are built for months of 5-min data on hundreds of sensors, so treat them mostly as sources of ideas, not models to drop in.

---

## 1. Hajj / Umrah / Haram crowd analytics (domain context)

1. **Leveraging Machine Learning for Optimal Pilgrim Crowd Management** (2025, Electronics, c=12). https://doi.org/10.3390/electronics14132507
   Features from HAJJv2 video (density, speed, direction), with Isolation Forest for anomalies and an LSTM to forecast crowd state. Confirms the domain framing. Its LSTM-on-few-videos setup is weaker than what we need, but it is a useful citation for the write-up and hackathon pitch.
2. **HAJJv2-CrowdCount: Zero-Shot Benchmark for Dense Crowd Counting** (2026, arXiv 2607.07322). https://arxiv.org/abs/2607.07322
   Per-second human counts on HAJJv2 test videos. Zero-shot counters (SAM3Count, YOLO-World, APGCC) reach MAE 70–150, and detection-based counters degrade sharply on the densest frames. **Relevance:** our labels are model counts, so expect error that grows with density (likely an under-count at peaks). Use a log/sqrt target or a relative loss, and don't over-trust single-minute spikes.
3. **Crowd density estimation using deep learning for Hajj pilgrimage video analytics** (2021, F1000Research, c=17). https://doi.org/10.12688/f1000research.73156.2
   A CNN density estimation pipeline on Hajj CCTV. This is upstream context for how a per-frame count is produced (one frame every 2 s, averaged per minute, in our data).
4. **HaCrowd dataset** (KAU Smart Crowd, GitHub). https://github.com/KAU-Smart-Crowd/HaCrowd
   219 annotated Hajj images. Only relevant if you want to reason about counter bias; it is not needed for the tabular tasks.
5. **CDES: pixel-based crowd density estimation for Masjid al-Haram** (2011, Safety Science, c=53). https://doi.org/10.1016/J.SSCI.2011.01.005
   A classic Haram monitoring system, useful for the background and ethics sections.
6. **Preparedness for Mass Gatherings: simulation-based flow control using crowd monitoring data** (2021, Arab. J. Sci. Eng., c=12). https://doi.org/10.1007/s13369-020-05322-8
   Uses crowd monitoring counts to drive flow-control simulation at Saudi mass gatherings. It supports the operational story: 15-minute forecasts feed gate and staff decisions.
7. **Analysis of Crowd Movement in the Prophet's Mosque, Madinah** (2015, c=5). https://doi.org/10.15224/978-1-63248-056-9-90
   Describes inflow/outflow patterns around prayers at the Haram. It supports prayer-relative features: arrivals ramp before the adhan/iqama and a sharp outflow follows salah.

## 2. Pedestrian / crowd count short-term forecasting (closest methodologically)

8. **How Good Are Time-Series Foundation Models for Pedestrian Crowd Count Forecasting? A Cross-Dataset Comparative Study** (2026, arXiv 2609.16415). https://arxiv.org/abs/2609.16415
   **The closest analogue to this competition.** It compares Seasonal Naive, LightGBM, CatBoost, N-HiTS, PatchTST, TimesFM and Chronos-2 on SAIL2025 (a 5-day event at 3-min resolution with little history) and on Melbourne sensors. With limited history, naive/seasonal baselines stay strong and trained models degrade when the next day differs from earlier days. Boosted trees are competitive on low-volume sensors but fragile on high-volume, event-driven ones. **Takeaway:** combine a trees + FM ensemble with a well-tuned naive anchor, and model residuals relative to the last value.
9. **Multi-Horizon Crowd Forecasting at Scheveningen Beach** (2026, TRR, c=5). https://doi.org/10.1177/03611981261422125
   XGBoost, CatBoost and LightGBM against deep models for multi-horizon pedestrian counts with calendar and weather features. Trees win on small tabular data, which supports a direct multi-horizon GBM for T1/T3.
10. **Vision-Based Time Series Crowd Forecasting Using Semi-Supervised Learning** (2025, IEEE Access, c=1). https://doi.org/10.1109/ACCESS.2025.3604713
    A camera-count series from a semi-supervised counter (5% labels), then a forecast. Its pipeline matches ours (noisy model counts in, forecast out), so its denoising and smoothing choices are worth borrowing.
11. **Periodic-CRN: crowd density prediction with recurring periodic patterns** (2018, IJCAI, c=167). https://doi.org/10.24963/ijcai.2018/519
    Explicitly models recurring periodic patterns in crowd density. **The idea to steal:** align by "phase", which here means minutes relative to each prayer time rather than clock time. Then use the same-phase value from other recordings as a feature or a prior.
12. **Subway Passenger Flow Prediction for Special Events Using Smart Card Data** (2020, IEEE T-ITS, c=126). https://doi.org/10.1109/TITS.2019.2902405
    Event-driven surges predicted from event schedules. Prayers are scheduled "events", so features such as time-to-event, event type and post-event decay transfer directly.
13. **The M5 Accuracy competition: results, findings and conclusions** (2020/22, IJF, c=262). https://doi.org/10.1016/j.ijforecast.2021.11.013
    The canonical evidence that global LightGBM models with lag, rolling and calendar features, plus direct multi-horizon training and ensembling, win small-signal tabular forecasting. This is the blueprint for T1.

## 3. Multi-sensor spatio-temporal forecasting (GNNs and simple strong baselines)

14. **STGCN: Spatio-temporal Graph Convolutional Networks** (2018, IJCAI, c=5677). https://arxiv.org/abs/1709.04875; code: https://github.com/VeritasYin/STGCN_IJCAI-18
    A graph convolution plus temporal convolution forecaster. With 13 nodes and about 1k timesteps per recording it is likely to overfit, but it is useful as an ablation.
15. **DCRNN: Diffusion Convolutional Recurrent Neural Network** (2018, ICLR, c=4768). https://github.com/liyaguang/DCRNN
    Diffusion on a directed graph, which suits crowds walking camera to camera toward the Haram. A learned lead/lag between cameras is the useful idea; use lagged cross-camera features in a GBM as a cheap version.
16. **Graph WaveNet** (2019, IJCAI, c=3748). https://arxiv.org/abs/1906.00121; code: https://github.com/nnzhan/Graph-WaveNet
    Learns an adaptive adjacency without a known map, which fits anonymous cameras. On tiny data, approximate this with a cross-correlation or lead-lag matrix computed on train.
16b. **Virtual-node DCRNN (V-DCRNN) for unobserved traffic data** (2025, IEEE T-ITS, c=13). https://doi.org/10.1109/TITS.2025.3559184
    Extends DCRNN to estimate unobserved locations, combining forecasting and virtual sensing (T3).
17. **BasicTS / BasicTS+ benchmark** (2023–, GitHub). https://github.com/GestaltCogTeam/BasicTS
    Ready implementations of STGCN, GWNet, D2STGNN, STID and others behind one config system. **STID** (identity embeddings plus an MLP) is the GNN-family model most likely to work at our scale.
18. **DLinear / LTSF-Linear: Are Transformers Effective for Time Series Forecasting?** (2023, AAAI). https://github.com/cure-lab/LTSF-Linear
    Linear models on trend and seasonal decomposition beat transformers. A per-horizon linear/ridge model on recent lags is a cheap, robust ensemble member for T1.
19. **Time-Series-Library (THUML)**. https://github.com/thuml/Time-Series-Library
    One codebase for TimesNet, PatchTST, iTransformer and others, including imputation heads. Use it for quick deep baselines if time allows.

## 4. Pretrained time-series foundation models (zero-shot, good for small data)

20. **Chronos-2: From Univariate to Universal Forecasting** (2025, arXiv 2510.15821, c=257). Code: https://github.com/amazon-science/chronos-forecasting; HF: https://huggingface.co/amazon/chronos-2
    Zero-shot, supports **multivariate inputs and covariates**, so other cameras and prayer-time features can go in as covariates. **A strong candidate for T1/T3 with zero training.** Also usable for T2-style reconstruction by giving it the other cameras as covariates.
21. **TimesFM (decoder-only foundation model)** (2024, ICML, c=1066). Code: https://github.com/google-research/timesfm; HF: https://huggingface.co/google/timesfm-2.5-200m-pytorch
    Zero-shot univariate forecasting, a cheap ensemble member and a sanity check against GBM.
22. **Moirai / Moirai 2.0** (2024–25, ICML / arXiv 2511.11698). HF: https://huggingface.co/Salesforce/moirai-2.0-R-small
    A universal forecaster with any-variate attention, so it can take all cameras jointly.
23. **TabPFN-TS: Extending TabPFN-v2 to Time Series** (2025, TMLR, c=65). Code: https://github.com/PriorLabs/tabpfn-time-series; HF: https://huggingface.co/Prior-Labs/TabPFN-v2-reg
    In-context tabular regression that is very strong on small tabular datasets. **Can be used directly for T2** (regress the hidden camera on other cameras plus time features, with ~13k rows), and for T1 via lag features.
24. **IBM Granite TinyTimeMixer (TTM-r2)**. https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2
    Tiny (~1M params), fine-tunable on CPU in minutes, with exogenous-channel mixing. A good option if you want a fine-tuned FM on our ~13k rows.

## 5. Virtual sensing / spatial kriging (T2, T3)

25. **IGNNK: Inductive Graph Neural Networks for Spatiotemporal Kriging** (2021, AAAI, c=246). https://arxiv.org/abs/2006.07527; code: https://github.com/Kaimaoge/IGNNK
    Trains by randomly masking whole nodes and reconstructing them from the rest. **This training trick is the key transferable idea:** in train, repeatedly hide one camera (or one camera group) for a whole recording and learn to reconstruct it. That matches the T2 test protocol exactly. It is inductive, so it can work for cameras never seen in train.
26. **Kriging Convolutional Networks (KCN)** (2020, AAAI, c=109). https://arxiv.org/abs/2306.09463
    Predicts a node from its k nearest observed neighbours' values with a GNN. With anonymous cameras, "neighbours" means the most correlated cameras on train.
27. **INCREASE: Inductive Graph Representation Learning for Spatio-Temporal Kriging** (2023, WWW, c=58). https://arxiv.org/abs/2302.02738; code: https://github.com/zhengchuanpan/INCREASE
    Aggregates heterogeneous relations (spatial proximity, functional similarity, transition probability) for unseen locations. **The idea to steal:** the hidden camera's estimate becomes a weighted mix of other cameras, with weights from several similarity views.
28. **KITS: Inductive Spatio-Temporal Kriging with Increment Training Strategy** (2025, AAAI). https://arxiv.org/abs/2311.02565
    Shows that masking-based training creates a "graph gap", because the train graph is sparser than the test graph. It adds virtual nodes paired with their most similar observed node. This matters here because 5 cameras appear only at test time.
29. **DRIK: Leakage-free evaluation and distribution-robust inductive kriging** (2025/26, Pattern Recognition). https://arxiv.org/abs/2509.23631
    Argues for evaluation that is split in both space and time, so the hidden node never leaks into model selection. **Use this as the CV protocol for T2:** leave one recording out *and* leave one camera out.
30. **Bayesian Kernelized Matrix Factorization for traffic imputation and kriging** (2022, IEEE T-ITS, c=72). https://doi.org/10.1109/TITS.2022.3161792; code collection: https://github.com/xinychen/transdim
    Low-rank matrix/tensor completion (cameras × minutes × recordings) handles T2 and T4 in one framework with almost no training data. `transdim` also has LATC and BTMF notebooks.
31. **MuViS-C: Reliable Virtual Sensing benchmark under sensor failures** (2026, arXiv 2609.18396). https://arxiv.org/abs/2609.18396
    Across 9 virtual-sensing datasets, **gradient-boosted trees are the most robust** models, while attention models fall below naive under corruption. This supports a GBM-based T2 regressor (hidden cam ~ visible cams + time features) as the main model.

## 6. Time-series imputation (T4, and T2 as "missing all day")

32. **GRIN: Filling the G_ap_s – Multivariate Time Series Imputation by GNNs** (2022, ICLR, c=223). https://github.com/Graph-Machine-Learning-Group/grin
    A bidirectional graph-recurrent imputer that uses both neighbours and before/after context, exactly T4's information set. Its PyG version lives in Torch Spatiotemporal.
33. **SPIN: Learning to Reconstruct Missing Data from Spatiotemporal Graphs with Sparse Observations** (2022, NeurIPS, c=167). https://github.com/Graph-Machine-Learning-Group/spin
    Attention-based and better than GRIN on **block-missing** data, which is our 5–20-min dropouts.
34. **Torch Spatiotemporal (tsl)**. https://github.com/TorchSpatiotemporal/tsl (`pip install torch-spatiotemporal`)
    A library with GRIN, SPIN-style layers, masking utilities and datasets. It is the fastest way to try GNN imputation and kriging.
35. **BRITS: Bidirectional Recurrent Imputation** (2018, NeurIPS, c=1048). https://github.com/caow13/BRITS
    Bidirectional RNN imputation, a classic baseline that is available in PyPOTS.
36. **SAITS: Self-Attention-based Imputation** (2023, ESWA, c=735). https://github.com/WenjieDu/SAITS
    Masked-imputation transformer, also in PyPOTS. Note that it is data-hungry relative to our size.
37. **CSDI: Conditional Score-based Diffusion Imputation** (2021, NeurIPS, c=1299). https://github.com/ermongroup/CSDI
    Probabilistic diffusion imputation, strong on benchmarks but slow and data-hungry. Its median sample is a candidate for T4 only if the simpler methods plateau.
38. **PyPOTS toolkit** (2023, arXiv 2305.18811). https://github.com/WenjieDu/PyPOTS (`pip install pypots`)
    One API for BRITS, SAITS, CSDI, TimesNet, GRU-D, iTransformer imputation and more, the quickest way to benchmark deep imputers on T4.
39. **Low-Rank Autoregressive Tensor Completion (LATC)** (2021, IEEE T-ITS, c=184). https://arxiv.org/abs/2104.14936
    Low-rank plus temporal-AR regularised completion that works well with structured block missingness and tiny data. A strong non-deep T4 alternative.

## 7. Prayer-time / calendar feature tooling

40. **AlAdhan prayer-times API** https://aladhan.com/prayer-times-api, and PyPI **adhan** https://pypi.org/project/adhan/ or **praytimes** https://pypi.org/project/praytimes/
    Compute Fajr/Dhuhr/Asr/Maghrib/Isha for Madinah (24.47 N, 39.61 E) with the **Umm al-Qura** method for each recording day. Also mark Friday Jumu'ah, which is earlier and much larger at the Haram. These give minutes-to-next-prayer and minutes-since-last-prayer features. Because they depend only on date, location and clock, they are known in advance and safe under the "no rows after `now`" rule.

---

## Recommended ideas to try (ranked by expected gain)

1. **Prayer-relative time features everywhere (all tasks).** Add signed minutes to the nearest prayer, which prayer it is, Friday Jumu'ah vs. Saturday, and phase bins. The surges are prayer-locked, and prayer clock times shift by day, so `minute_of_day` alone blurs them. This is the cheapest and probably the largest single gain over the ~0.81 GBM. (#7, #11, #12, #40)
2. **T2: GBM/TabPFN regressor of the hidden camera on all visible cameras, trained with IGNNK-style leave-one-camera-out masking.** For each train recording, repeatedly hide each camera (and plausible same-spot groups) for the whole recording, and fit `target ~ visible cams (current, ±k-min lags, ratios) + prayer features + camera-level stats`. Validate leave-recording-out × leave-camera-out (DRIK protocol). Because cameras unseen in train cannot get ID embeddings, use camera-agnostic features: rank, share of total, and correlation-weighted neighbour means. (#25, #28, #29, #31, #23)
3. **T1/T3: direct multi-horizon LightGBM on residuals vs. last value.** Predict `y[t+h] − y[t]` (or a log ratio) with recent lags/diffs, cross-camera aggregates, prayer phase at t+h, and horizon h as a feature. Train on all sliding origins, and clip toward the naive value for h=1–3. For T3, feed it the T2 estimate history as the "last value" series. (#8, #9, #13)
4. **T4: blend of (a) interpolation, (b) a cross-camera regression using in-gap values of other cameras, and (c) low-rank completion.** The gap's own endpoints are known and the other cameras are visible inside the gap. A learned blend weighted by gap position (e.g. GBM on [linear interp, neighbour-regression estimate, distance to gap edges, prayer phase]) should beat linear interpolation substantially, especially across prayer surges. (#30, #32, #33, #39)
5. **Zero-shot FM ensemble member (Chronos-2 with covariates, TabPFN-TS).** These cost almost nothing to add, and the pedestrian-FM study shows they help when history is short. Blend 10–30% with the GBM, with weights tuned on leave-recording-out CV. (#8, #20, #23)
6. **Lead-lag cross-camera features.** Estimate on train which cameras lead others (people walking toward or away from the Haram), then add other cameras' values at t−lag as features. This is a GBM-friendly substitute for DCRNN/Graph WaveNet adjacency. (#15, #16)
7. **Target transform and robustness to label noise.** Use log1p or sqrt targets with an MAE/Huber objective, plus light smoothing of inputs (rolling median 3–5 min). The labels are counter outputs with density-dependent error. (#2, #10)
8. **(Only if time remains) GNN imputers and kriging (SPIN/GRIN via tsl, IGNNK).** These may add diversity to T2/T4 ensembles, but expect overfitting at ~6 recordings. Treat them as ensemble members, not primary models. (#25, #33, #34)

**Validation note:** always split by recording (the public/private boards are one recording each). For forecast-type holes, simulate the "30 min blank after `now`" and the "≤5 min back" last-value rule exactly, so CV ratios match the leaderboard reference definitions.
