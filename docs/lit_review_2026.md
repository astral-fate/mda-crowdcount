# Literature review 2026: what is new and worth trying

Compiled 2026-11-04 from web searches, arXiv pages, GitHub and Hugging Face. Every link below was opened, or returned HTTP 200, on this date. Items marked **(uncertain)** were only seen in a summary, or a detail could not be confirmed.

**What this adds.** This review covers only newer work that is not already in `related_work.md` or `external_data_and_approaches.md`. Things we already run are not re-reported: LightGBM/CatBoost, TabPFN v2 and latest, fine-tuned Chronos-2, zero-shot TimesFM-2.5, Moirai, TiRex and Toto, and the two-way Chronos-2 gap filler.

**Hole kinds:** **F** = forecast, **H** = hidden (whole-day kriging), **HF** = hidden-future, **M** = missing (5–20-minute gaps).

**Licence warning, read first.** Several new tabular models ship weights that may not be used commercially:
- TabPFN-2.5, TabPFN-3 and TabPFN-3.5.
- LimiX-2 (the 400M model).

Rule 6c of the competition is about *open-source code under an OSI licence*. Our memory note says the host allows pretrained models, but a non-commercial *weight* licence is a separate question. The options with clean licences are:
- TabICLv2 (BSD-3).
- Mitra (Apache-2.0).
- TabDPT (Apache-2.0).
- LimiX-16M and LimiX-2M (Stable AI licence, derived from Apache).

---

## 1. Newer tabular foundation models (drop-in regressors next to TabPFN)

A "tabular foundation model" is a big network pretrained on millions of fake tables. You hand it our training rows as context and it predicts new rows in one pass, without training. Several came out after TabPFN v2.

1. **TabICLv2** (Feb 2026, ICML 2026). Paper: https://arxiv.org/abs/2602.11139. Code: https://github.com/soda-inria/tabicl (`pip install tabicl`, BSD-3).
   - **What it is:** a scikit-learn style `TabICLRegressor` that outputs 999 quantiles, so we can take the **median, which is the best point for MAE**. There is also a `FinetunedTabICLRegressor`, and a `TabICLForecaster` (`pip install tabicl[forecast]`) modelled on TabPFN-TS.
   - **Reported results:** on the 13 TabArena regression sets it ties RealTabPFN-2.5 (tuned + ensembled) on average rank (4.54 vs 4.54) *with no tuning*. In the TabPFN-3 report's regression Elo table it sits at the top (≈1593 vs 1578 for RealTabPFN-2.5).
   - **Speed and memory:** it is faster than TabPFN-2.5. It has a `batch_size` knob and CPU/disk offload, so 13k rows × ~100 features should fit in 6 GB with `batch_size` 1–2.
   - **For us:** this is the first thing to add. Run it with the same feature tables as our TabPFN H model (leave-one-camera-out rows), then average the two. It is also a cheap extra member for M (gap rows) and HF (lag features). The licence is clean.
2. **TabPFN-2.5 / TabPFN-3 / TabPFN-3.5** (Nov 2025 / May 2026). Reports: https://arxiv.org/abs/2511.08667 and https://arxiv.org/abs/2605.13986. Code: https://github.com/PriorLabs/TabPFN (`pip install tabpfn`). Weights: https://huggingface.co/Prior-Labs/tabpfn_2_5 (non-commercial; you accept the licence at ux.priorlabs.ai and set `TABPFN_TOKEN`).
   - **Defaults:** TabPFN-3 is now the default in `tabpfn`, and TabPFN-3.5 is the default in `tabpfn-time-series` ≥1.3.
   - **Checkpoints:** TabPFN-3 ships special regressor checkpoints, `mediumdata` (<100k rows), `ood` (out-of-distribution inputs) and `timeseries`.
   - **For us:** check which checkpoint our "TabPFN latest" run actually used. The **`ood` regressor is worth one run on H**, because the test week is 6–30% busier than train, which is an out-of-distribution shift. Confirm the licence is acceptable before submitting with it.
3. **Mitra** (Oct 2025, NeurIPS 2025). Paper: https://arxiv.org/abs/2510.21204. Weights: https://huggingface.co/autogluon/mitra-regressor (Apache-2.0, 72M parameters) and https://huggingface.co/autogluon/mitra-regressor-2 (v2, a 1,000-bin head, needs the `mitra-finetune` package).
   - **What it is:** pretrained on a *mix* of synthetic priors. The authors claim it beats TabPFNv2 and TabICL(v1), and that it is especially good on small tables. It runs through AutoGluon: `TabularPredictor(problem_type='regression').fit(hyperparameters={'MITRA': {'fine_tune': False}})`.
   - **For us:** a diversity member for H and M. AutoGluon can also fine-tune it on our rows (`fine_tune: True`), which is cheap at ~13k rows.
4. **TabDPT v1.3** (code updated Sept 2026). Code: https://github.com/layer6ai-labs/TabDPT (`pip install tabdpt`, Apache-2.0).
   - **What it is:** a model pretrained on *real* tables. At predict time it **retrieves** the most similar training rows into its context (2,048 rows by default) and gives probabilistic regression output.
   - **Reported results:** the TabICLv2 paper reports strong regression rank (5.31), but warns of possible train/benchmark leakage.
   - **For us:** retrieval is attractive for H. For each hidden-camera minute it pulls the most similar train minutes (same prayer phase, similar plaza state), so it works like an analogue method. Effort is moderate. Note that the install may need a C++ compiler for `torch.compile`, so on Windows set the flag that disables compile **(uncertain)**.
5. **LimiX** (Aug 2025, with LimiX-2 in 2026). Report: https://arxiv.org/abs/2509.03505. Code: https://github.com/limix-ldm-ai/LimiX. Weights: https://huggingface.co/stableai-org/LimiX-16M.
   - **What it is:** one model that does regression, classification *and missing-value imputation*.
   - **Reported results:** the authors report that LimiX-2 beats TabPFN-3 on TALENT regression (Elo 1584 vs 1441).
   - **Practical limits:** it needs Python ≥3.12 and is installed from source. The flash-attn wheel shown is Linux-only, and Windows is untested **(uncertain)**. LimiX-2 (400M) is non-commercial, while LimiX-16M and LimiX-2M use the Apache-derived licence.
   - **For us:** a lower priority because of setup risk on Windows and Python 3.12. If it installs, try LimiX-16M on H with the `reg_default_retrieval` config.

**Overall:** there is no independent regression head-to-head at our size (~10k rows). Rankings swap between benchmarks. The practical recipe is to **run 2–3 of these on the same features and average them**. In-context models with different priors make different errors, so averaging them is low-risk.

## 2. Spatio-temporal kriging and imputation (2025–26)

**The honest summary:** we found **no released "kriging foundation model"** that works zero-shot on a new sensor network. The 2025–26 papers are still trained GNNs, built for hundreds of sensors and months of data. For 13 cameras, the best available "in-context" route is still a tabular foundation model fed leave-one-camera-out rows (section 1). That is what we already do with TabPFN, and we should widen it.

1. **UniSTOK: Uniform Inductive Spatio-Temporal Kriging** (Mar 2026, arXiv). https://arxiv.org/abs/2603.05301. No code found.
   - **What it does:** a plug-in for kriging when the *visible* sensors also have gaps. It has two parts:
     - **(a) Reliability weights:** it down-weights unreliable inputs, such as long gaps, before spreading information between sensors.
     - **(b) Residual Bias Calibration:** after training, it learns "value-conditioned" corrections, i.e. how much the model over- or under-predicts *at each level of the prediction*, and subtracts them.
   - **For us (H, HF):** idea (b) is cheap to copy. Bin our out-of-fold H predictions by predicted level, learn the median residual per bin (or fit isotonic regression), and apply it. This targets the typical kriging failure of under-predicting peaks and over-predicting troughs.
2. **MoGERNN** (Jan 2025, revised Apr 2026, arXiv). Paper: https://arxiv.org/abs/2501.12281. Code: https://github.com/ZJU-TSELab/MoGERNN.
   - **What it does:** forecasts at *unobserved* traffic locations. It mixes several "experts" (mean, max, distance-weighted, diffusion) that estimate the unseen node from its neighbours, then runs a recurrent forecaster.
   - **For us (HF):** the transferable idea is simple. Build several cheap neighbour estimates of the hidden camera (mean of the k most correlated cameras, the max, a ratio-scaled copy of the best match) as features, and let the GBM or TFM choose between them. The full model is too heavy for 13 nodes.
3. **"Are Time-Indexed Foundation Models the Future of Time Series Imputation?"** (Nov 2025, TMLR 2026). https://arxiv.org/abs/2511.05980. Companion model **MoTM**: https://arxiv.org/abs/2507.13207. MoTM code was not verified.
   - **What it does:** tests TabPFN-TS and MoTM on zero-shot gap filling (33 datasets, ~1.3M windows). It finds TabPFN-TS very strong, especially when **covariates are added at inference**. Accuracy depends heavily on **how the time features are encoded**.
   - **For us (M):** treat each gapped camera-day as a regression of value on time features plus the other cameras at the same minute, using all non-gap minutes of that day as context. That is TabPFN-TS / `TabICLForecaster` used in "imputation mode". Then blend with our Chronos-2 gap filler. Test several encodings of prayer phase, because the paper says the encoding matters.
4. **ImputeFormer** (KDD 2024). Paper: https://arxiv.org/abs/2312.01728. Code: https://github.com/tongnie/ImputeFormer (also in PyPOTS).
   - **What it does:** a transformer with a built-in "low-rank" assumption, meaning cameras move together in a few shared patterns. The authors pitch it as generalising better than SPIN or GRIN on block-missing data.
   - **For us (M):** it is the only deep imputer with a low-rank bias that suits our tiny data. Try it via PyPOTS only if time remains. It is newer than PyPOTS' BRITS and SAITS, which the earlier review covers.
5. **RDPI** (AAAI 2025). Code: https://github.com/liuzjin/RDPI.
   - **What it does:** first imputes with a simple deterministic model, then refines the result with a diffusion model.
   - **For us:** skip. Diffusion is slow and data-hungry. The "coarse fill, then refine the residual" idea is what our blend already does.
6. **Kriging prior regression** (Sept 2025, arXiv; soil data). https://arxiv.org/abs/2509.09408.
   - **What it does:** feeds an ordinary-kriging estimate *as a feature* into TabPFN, for about +30% R² over models without it.
   - **For us (H):** this directly confirms our design. Give the TFM a ready-made "neighbour estimate" column, such as a correlation-weighted mean of the visible cameras scaled by the hidden camera's train ratio, rather than only the raw cameras.
7. **UrbanFM** (Feb 2026, arXiv). https://arxiv.org/abs/2602.20677.
   - **What it is:** a billion-scale urban spatio-temporal foundation model that claims zero-shot transfer to new cities. No code or weights were found, so it is **not usable now**.

## 3. Forecasting models with covariates and in-context learning (beyond Chronos-2)

**Main finding:** as of Nov 2026, Chronos-2 is still the leading open model on fev-bench, including its 46 tasks with covariates. Leaderboard: https://huggingface.co/spaces/autogluon/fev-bench.

The extended Chronos-2 paper (https://arxiv.org/abs/2610.41956, 30 Oct 2026) adds ablations and calibration results but **no new checkpoint**. Our fine-tuned Chronos-2 is therefore already the right backbone, and nothing below is likely to beat it alone. The useful items are extra ensemble members and adapters.

1. **TabPFN-TS-3 / `tabpfn-time-series` 1.4** (May–Oct 2026). Code: https://github.com/PriorLabs/tabpfn-time-series (Apache code, non-commercial TabPFN weights).
   - **What it is:** handles **known-future covariates**, which suits prayer features. Numeric covariates automatically get lag and trailing-mean features. In the TabPFN-3 report it ranks second to Chronos-2 on fev-bench, but it is roughly 300× slower.
   - **For us (F, HF):** a forecaster whose errors are close to independent of Chronos-2's, so it is a good blend member. It is slow, but we only have ~11 "nows" × 13 cameras × 2 days.
2. **TabICLForecaster** (2026, inside `tabicl[forecast]`). https://github.com/soda-inria/tabicl.
   - **What it is:** a TabPFN-TS-style forecaster on TabICLv2 with a clean licence. The code is univariate, and covariate support is not documented **(uncertain)**.
   - **For us (F):** a fast zero-shot member, best used as a "shrink-toward" anchor.
3. **ChronosX** (AISTATS 2025). Paper: https://arxiv.org/abs/2503.12107. Code: https://github.com/amazon-science/chronos-forecasting/tree/chronosx.
   - **What it does:** adds small covariate adapters to a frozen Chronos, TimesFM or MOMENT model. Either only the adapters are trained, or everything is fine-tuned.
   - **For us:** superseded by Chronos-2, which handles covariates natively. Its one useful lesson is that **training only small adapters while freezing the backbone** is the safe way to fine-tune on tiny data. We could try LoRA or adapter-only fine-tuning of Chronos-2 for HF, where we have less data.
4. **COSMIC** (Jun 2025). Paper: https://arxiv.org/abs/2506.03128.
   - **What it does:** zero-shot forecasting with covariates, pretrained using **"informative covariate augmentation"**. Synthetic covariates (steps, bell-shaped events, trend changepoints) are injected and made to *cause* changes in the target.
   - **For us:** we found no released weights. The **augmentation idea is directly reusable**. When fine-tuning Chronos-2, add synthetic "prayer pulse" covariate-target pairs, i.e. a bell-shaped bump before and after the adhan with random lag and gain, alongside TSMixup. That teaches it to *use* the prayer covariate rather than ignore it.
5. **TimesFM in-context fine-tuning (TimesFM-ICF)** (ICML 2025). Paper: https://arxiv.org/abs/2410.24087.
   - **What it does:** puts example series from related datasets into the context window. It matches a fine-tuned TimesFM with no weight updates.
   - **Availability:** we found no public ICF checkpoint **(uncertain)**. TimesFM 2.5 does have XReg covariates (an external regression step) and a LoRA fine-tuning example dated Apr 2026: https://github.com/google-research/timesfm.
   - **For us:** low priority. Our zero-shot TimesFM was ~1.0, and XReg is just a linear regression on covariates.
6. **Evidence on fine-tuning with tiny data.**
   - **arXiv 2607.23146** (Jul 2026, https://arxiv.org/abs/2607.23146) is a survey with experiments. Its abstract says fine-tuning helps overall. A secondary summary says that **on small datasets every fine-tuning mode (full and LoRA) made Chronos-2 worse than zero-shot** **(uncertain, summary only)**.
   - Our own result points the other way (FT 0.60 vs zero-shot ~1.0), most likely because TSMixup and prayer covariates fix that problem.
   - **Takeaway:** keep the augmentation, and use early stopping on a held-out *day*, not on held-out minutes.
7. **Fine-tuned Moirai on VN1** (2025). Code: https://github.com/SalesforceAIResearch/uni2ts/tree/main/project/vn1_competition.
   - **What it showed:** a post-competition fine-tune of Moirai-1.1-Base scored 0.4629, better than the official VN1 winner's 0.4637. It used random context and horizon lengths per training window (horizon 10–40% of the window) and an observation mask for missing values. It was not an official entry.
   - **For us:** this confirms that a single fine-tuned TSFM can beat ensembles. If we retry Moirai-2 fine-tuning, copy the **random window and horizon sampling**.
8. **iAmTime** (Mar 2026, arXiv). https://arxiv.org/abs/2603.22586.
   - **What it is:** an instruction-conditioned in-context model whose training tasks include forecasting with covariates and imputation. It has no code or weights, so it is **not usable**.

## 4. Winning tricks from recent competitions and papers

Recent public write-ups with short horizons, MAE and few validation days are scarce. Below are the verified tricks that transfer.

1. **Level multipliers, the "magic numbers" of M5.** Paper: https://arxiv.org/abs/2108.03588.
   - **What happened:** in M5, the 2nd- and 5th-placed methods multiplied their forecasts by a constant. The paper also shows that the best multiplier differed between validation and test, so a multiplier is fragile.
   - **For us (all kinds):** the test week is 6–30% busier. Do **not** pick a multiplier from train CV, because train days cannot show the shift. Estimate the shift **inside the test day from rows we are allowed to see**:
     - **H:** use the ratio of visible cameras' test-day level to their train level at the same prayer phase, and scale the hidden-camera prediction by it.
     - **F and HF:** use the ratio over the last 30–60 minutes before `now`.
     - Then shrink each ratio halfway toward 1.
2. **Output-space test-time adaptation, COSA** (ICLR 2026). Paper: https://proceedings.iclr.cc/paper_files/paper/2026/hash/2a8ce71baac4c89bf9ff479d8240c7d9-Abstract-Conference.html. Code: https://github.com/bigbases/COSA_ICLR2026. Predecessors **TAFAS** (AAAI 2025, https://github.com/kimanki/TAFAS) and **PETSA** (https://arxiv.org/abs/2506.23424).
   - **What it does:** freezes the forecaster and learns a small gated linear correction of its output from the *recent observed errors*. It reports 10–17% gains under distribution shift.
   - **For us (F, HF):** a cheap version needs no new library:
     - Before each `now`, re-run the Chronos-2 forecaster at earlier origins on the same test day, e.g. every 15 minutes back to 11:00.
     - Measure its recent bias per horizon.
     - Add a *shrunk* fraction of that bias to the new forecast, with the shrink factor tuned on train days.
     - This is leakage-free, because it uses only rows before `now`.
3. **Simple averaging beats learned weights when validation is small.** Evidence: Frazier et al. https://arxiv.org/abs/2308.05263 ("forecast combination puzzle") and Lee & Lee's "Egalitarian Lasso", which shrinks weights toward equal (UCR working paper 2026, https://economics.ucr.edu/repec/ucr/wpaper/202603.pdf).
   - **What they found:** learned combination weights are unstable with few validation points, and shrinking them toward equal weights is safer.
   - **For us (all kinds):** with ~7 CV days, fit blend weights per hole kind, then set them to `0.5 × learned + 0.5 × equal`. Prefer the **median of 3–5 members** over a weighted mean, because the median is the MAE-optimal combiner and robust to one bad member.
4. **Online updating with the newest labels, Jane Street 2024–25.** Context: https://janestreet.com/machine-learning. A 6th-place (public LB) note reports one gradient step per newly revealed day at learning rate 3e-4 gave +0.008 CV **(uncertain, personal notes)**.
   - **For us:** the Kaggle test is offline, but we *may train on the other test day's released rows*, which is confirmed allowed. Fine-tune once more on everything released, so the model sees the busier week's level before predicting.
5. **Targets relative to a recent value: Enefit 2024 (2nd place) and Power Laws.** Target ratio to the value 2 days earlier **(uncertain, secondary summary)**.
   - **For us:** we already model residuals versus last value for F. For H, the analogue is predicting the **hidden camera's share of the plaza total** rather than its raw count. A share is naturally robust to a busier week, because the multiplier cancels out.

## 5. Crowd time series at Hajj, Umrah, the Haram and other mass gatherings (2025–26, new)

1. **High crowd density measurements from Ramadan at Makkah, 2025** (Johansson et al., Acta Polytechnica CTU Proceedings 57, Jun 2026). DOI: https://doi.org/10.14311/APP.2026.57.0135.
   - **What it is:** a dataset of crowd measurements over a large area around the Holy Mosque for the whole of Ramadan 2025. Only the abstract was read **(uncertain whether the data is public)**.
   - **For us:** a citation for the write-up, and possibly external validation of prayer-locked density patterns.
2. **Towards Reliable Zero-Shot Crowd Forecasting: TSFMs for Special-Event Pedestrian Forecasting** (Li, Xin, Comes, Hoogendoorn; IEEE ITSC 2026). https://arxiv.org/abs/2607.17758.
   - **What it does:** tests TimesFM-2.5 and Chronos-2 zero-shot on Amsterdam crowd counts during SAIL2025 (11 sensors, 90-second bins), using decision-oriented metrics. It is a sister paper to the SAIL study already in `related_work.md`. Results were not visible in the abstract.
   - **For us:** the closest recent analogue (event-locked surges, minute scale) and worth citing. It does not change our method.
3. **Time Series Foundation Models are Flow Predictors** (Jul 2025, arXiv). https://arxiv.org/abs/2507.00945.
   - **What it does:** zero-shot TimesFM and Moirai beat trained deep models on crowd origin-destination flows with no spatial input.
   - **For us:** supports using a TSFM even for the hidden-future camera.
4. **Crowd management at the Prophet's Mosque, Al-Rawda area** (IEOM Saudi Arabia 2025). https://ieomsociety.org/proceedings/saudiarabia2025/92.pdf.
   - **What it is:** a qualitative interview study with mosque crowd managers, with no data. It is the only 2025 paper found on the Prophet's Mosque specifically, useful for domain framing and ethics.
5. **Not found:** no 2025–26 paper forecasts per-camera counts at Masjid an-Nabawi. Our task appears to be new in the literature, which is worth stating in the write-up.

---

## Top 6 things to try next (ranked by expected gain per hour)

| # | What | Hole kind | Effort | Why |
|---|------|-----------|--------|-----|
| 1 | **In-test-day level correction.** Scale predictions by visible-camera (H) or recent-window (F, HF) test/train level ratios at the same prayer phase, shrunk halfway to 1. Also try predicting the hidden camera's *share of plaza total*. | H, HF, F | 3–4 h | Test week is 6–30% busier. Multipliers worked in M5 but must come from the test day itself, not train CV (§4.1, §4.5). |
| 2 | **Add TabICLv2 (`pip install tabicl`) beside TabPFN**, with the same leave-one-camera-out features, taking the median quantile. Average with TabPFN. | H (also M, HF) | 2–3 h | TabICLv2 ties or beats RealTabPFN-2.5 on regression, is faster, fits 6 GB, BSD licence (§1.1). |
| 3 | **Median / shrunk-weight blending per hole kind** of Chronos-2-FT, TabPFN, TabICL and GBM: `w = 0.5·learned + 0.5·equal`, or a plain median of 3–5 members. | All | 2 h | Learned weights overfit with ~7 days (§4.3). The median is the MAE-optimal combiner. |
| 4 | **COSA-style recent-bias correction for Chronos-2.** Replay forecasts at earlier origins on the same test day, then add a shrunk per-horizon mean error. | F, HF | 4–5 h | Leakage-free test-time adaptation, with 10–17% gains reported under shift (§4.2). |
| 5 | **Neighbour-estimate features plus value-conditioned residual calibration for H.** Add a kriging-style "neighbour estimate" column (correlation-weighted, ratio-scaled), then isotonic or binned residual correction on out-of-fold predictions. | H, HF | 3–4 h | Kriging prior regression gave +30% R² in TabPFN (§2.6). UniSTOK's bias calibration targets under-predicted peaks (§2.1). |
| 6 | **Time-indexed TFM imputer for gaps.** TabPFN-TS or TabICL on [time and prayer encodings + other cameras], with the same day's non-gap minutes as context, blended with the Chronos-2 gap filler. Optionally add Mitra or TabDPT as extra members for H. | M (H) | 4–6 h | Zero-shot time-indexed TFMs with covariates are strong imputers (§2.3). They also add diversity to the Chronos-2 gap filler. |

**Lower priority, or skip for now:**
- LimiX (Windows and Python 3.12 setup risk).
- COSMIC-style synthetic prayer-pulse covariates in Chronos-2 fine-tuning. This is promising but takes 1 day.
- ImputeFormer, MoGERNN, UniSTOK and UrbanFM (heavy, or no code).
- TimesFM-ICF (no public weights found).

**Licence check before the final submission:** if anything in the final blend uses TabPFN-2.5, 3 or 3.5 weights, or LimiX-2 weights, confirm with the host that non-commercial *weights* are acceptable under rule 6c. TabICLv2, Mitra, TabDPT and LimiX-16M avoid the issue.

---

## Update 2026-11-20: what is new since 4 Nov, and what the top-6 list turned into

**What happened to the top-6 list** (results in `docs/ablation_log.md`):

| # | Idea | Result |
|---|------|--------|
| 1 | Level correction from the test day itself | Failed in every form tried: share-of-plaza target (C12, 0.552 → 1.672), week calibration from the other test day (F2), peak/quiet calibration for camera D (G65), level anchor for the hidden-camera forecast (G70, +0.039). |
| 2 | TabICLv2 beside TabPFN | Failed: D16, 0.610 alone vs TabPFN 0.552; averaged 0.563. |
| 3 | Equal / median blending | Already used: equal-weight six TabPFN generations for camera D (G41). |
| 4 | COSA recent-error correction | Not possible here (F6). The hidden camera is never seen, and the previous `now`'s targets fall inside the blackout. |
| 5 | Neighbour-estimate features + calibration | Failed: G66 and G65. |
| 6 | Deep and time-indexed imputers for gaps | Failed: SAITS / BRITS / ImputeFormer overfit (D13), univariate FM gap fill (D12). Missing is at its floor (G14). |

**New models found on 20 Nov** (not tried yet):
- **TimesFM-3** (Google, 31 Aug 2026, 330M). Weights: https://huggingface.co/google/timesfm-3.0-pytorch, installed with
  `pip install timesfm[torch]`. It is natively multivariate and takes past and known-future covariates (prayer clock).
  The weight licence is reported as non-commercial (unverified). The most different of the new forecasters: our
  TimesFM-2.5 was univariate.
- **Timestral** (Mistral, Jul 2026; 5M–209M). Reported to beat TimesFM-3 on GIFT-Eval. The weight licence is a
  modified MIT with a revenue cap.
- **t0-gamma** (The Forecasting Company, Oct–Nov 2026, ~256M). Installed with `pip install tfc-t0`; the licence is
  probably Apache-2.0.
- **TabFM** (Google, Sept 2026, 400M). The model card says **classification only**, so it is not usable for counts.
- **Kriging:** DarkFarseer (AAAI 2026) and a virtual-sensor model (arXiv 2601.20634) are trained GNNs or multi-task
  nets for many sensors. Still no zero-shot kriging model that would suit 13 cameras.

**Expected value:** every zero-shot forecaster tried so far scored 0.97–1.04 alone (D6). Adding TiRex, Toto or
multivariate Chronos to the average moved the score by only +0.001 (v26, E12). A new zero-shot forecaster can only
change the forecast kind, which is 1/4 of the score. It cannot help camera D, which is never observed and carries half
the Saturday score. Our best guess is that each one is worth ≤ 0.003 overall, below the 0.01 bar. TimesFM-3 with
covariates is the only one with a plausible path to more.

**Result (same day):** TimesFM-3 was tested as G72. Alone it scored 0.965 (own history only) and 0.962 (with
neighbour cameras and prayer clock), against 0.975 for TimesFM-2.5. In the blend it moved the score by -0.0008, with
4 of 8 folds better. That is a FAIL. Timestral and t0-gamma were then run on the same tasks (G73). Timestral with covariates scored 0.935 alone, the
best zero-shot forecaster tested so far. In the blend, though, its gain was -0.0018 (5/8 folds), and adding all three
new models gave -0.0036. All FAIL against the 0.01 bar.
