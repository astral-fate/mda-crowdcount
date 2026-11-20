# External data and how others tackle this problem

Compiled 2026-11-01. This builds on `docs/related_work.md` and does not repeat its entries (HaCrowd, HAJJv2-CrowdCount, the pedestrian TSFM study arXiv 2609.16415, MuViS-C, IGNNK/KITS/DRIK, GRIN/SPIN, the Chronos/TimesFM/Moirai/TabPFN models and others are covered there).

**How the entries were checked.** Every link below returned HTTP 200 on 2026-11-01 unless noted otherwise. "Download verified" means the actual data file or API was reached: an API call returned rows, a file listing returned file names, or an S3 or Dataverse listing was read. MDPI DOIs return 403 to scripts but resolve in a browser. Facts I could not confirm are marked *(unverified)*.

**The main conclusion up front.** No public dataset has prayer-locked surges at minute resolution. The only public multi-sensor pedestrian counts at **minute** level are Melbourne's, and the portal keeps only a rolling window of about 3 hours. Most other open pedestrian counters are hourly. Minute-to-15-minute multi-sensor data exists mainly for traffic, metro, bikes and mobile-phone activity. The realistic uses of external data are therefore:

- (a) pretraining or validating a **camera-agnostic kriging and imputation procedure** (leave-one-sensor-out), and
- (b) **event-surge shapes** (metro stations around events, stadiums).

Most "pretraining on lots of series" has already been done for us inside Chronos, Moirai and TimesFM. Their corpora (LOTSA, the Chronos datasets) already contain Melbourne pedestrian counts, PeMS, and the Hangzhou and Shanghai metro data.

---

## Part A — Datasets

Columns: resolution, number of sensors, period, licence, access, and use. The use codes are: **F** = pretrain or augment a forecaster (T1/T3); **K** = kriging/virtual-sensing pretraining (T2/T3); **I** = imputation pretraining (T4); **E** = event or periodic-surge analogue.

### A1. People counts from many sensors (priority 1)

| # | Dataset | Res. | Sensors | Period | Licence | Access (verified) | Use |
|---|---|---|---|---|---|---|---|
| 1 | **City of Melbourne Pedestrian Counting System, past hour (counts per minute)**. https://data.melbourne.vic.gov.au/explore/dataset/pedestrian-counting-system-past-hour-counts-per-minute/ ; API: `https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets/pedestrian-counting-system-past-hour-counts-per-minute/records` | **1 min**, directional (dir 1, dir 2, total) | **91** active sensors (distinct `location_id` today) | **Rolling window only**: the API held 13:55–16:55 UTC (about 3 h) when queried. Refreshed every 15 min. | CC BY | **Yes, no login.** The API returned rows (`location_id, sensing_datetime (UTC), sensing_date/time (local), direction_1, direction_2, total_of_directions`). | F, K, I. **The only open minute-level multi-sensor pedestrian count source found.** History must be built by polling (e.g. hourly cron) from now on, which would give about 3 weeks × 91 sensors of minute data by the deadline. A minute is recorded only when ≥1 person passes, so missing rows = 0. Time zone is Australia/Melbourne (UTC+11 in Nov). There are no prayers, but there are commuter, lunch and event peaks. |
| 2 | **City of Melbourne Pedestrian Counting System (counts per hour)**. https://data.melbourne.vic.gov.au/explore/dataset/pedestrian-counting-system-monthly-counts-per-hour/ | 1 h | **102** locations | The portal holds 2024-11-02 → 2026-11-01 (1.63 M rows). | CC BY | **Yes, no login** (API and CSV export). | K (leave-one-sensor-out at hourly scale), F for daily shape only. Has sensor lat/lon, so spatial neighbours are known. |
| 3 | **Monash "Melbourne Pedestrian Counts"** (Zenodo 4656626). https://zenodo.org/records/4656626 | 1 h | 66 series | 2009–2020 | CC BY 4.0 | **Yes**: Zenodo API lists `pedestrian_counts_dataset.zip`. The landing page gives 403 to scripts; use the API or a browser. | Already inside the Chronos and LOTSA corpora, so the TSFMs have seen it. Low marginal value. |
| 4 | **Dublin City Council Pedestrian Footfall**. https://data.gov.ie/dataset/dublin-city-centre-footfall-counters | 1 h | Several city-centre PYRO-Box counters *(exact count unverified)* | Yearly files 2018–2023, 2025, 2026 (Jan–Feb) | CC BY 4.0 | **Yes, no login.** The files are hosted on data.smartdublin.ie. | K/F cross-city. Europe/Dublin time zone. |
| 5 | **Dún Laoghaire-Rathdown Pedestrian Footfall**. https://data.gov.ie/dataset/pedestrian-footfall-dlr | 1 h | 7 locations, bidirectional | 2010–2025 | CC BY 4.0 *(per portal)* | **Yes, no login.** | Small. Low priority. |
| 6 | **Zurich Bahnhofstrasse pedestrian frequencies (hystreet)**. https://data.stadt-zuerich.ch/dataset/hystreet_fussgaengerfrequenzen | 1 h | 4 areas (Bahnhofstrasse N/M/S, Lintheschergasse), each split into zones | 2021-06 → now (good from 2022-03-03) | CC BY | **Yes, no login** (CSV/Parquet). Timestamps are UTC. | Cross-city pedestrian. Low priority. |
| 7 | **MTA Subway Hourly Ridership** (2020–2024: https://data.ny.gov/Transportation/MTA-Subway-Hourly-Ridership-2020-2024/wujg-7c2s ; 2025→: https://data.ny.gov/Transportation/MTA-Subway-Hourly-Ridership-Beginning-2025/5wq4-mkjj) | 1 h | About 430 station complexes *(unverified)* | 2020 → now | NY State open data terms | **Yes**: the CSV export endpoint returned 200 (very large file). | E (stadium and event surges at specific stations), K. The legacy **turnstile** files (http://web.mta.info/developers/turnstile.html, 4-hourly audit counts 2010–2023) are too coarse to be worth it. |
| 8 | **HZMetro / SHMetro** (station entries and exits; from PVCGN, IEEE T-ITS 2020). https://github.com/HCPLab-SYSU/PVCGN | **15 min** | 80 (Hangzhou) / 288 (Shanghai) stations | 2019-01-01→25 / 2016-07-01→09-30, 05:30–23:30 | Not stated (research use) | **Yes, no login**: `data/data.tar.gz` (17.7 MB) is inside the repo. They are also in LOTSA (`HZMETRO`, `SHMETRO`). | F, K, E. A small, clean surge-shaped dataset (rush hours plus entry/exit pairs, which echo our inflow/outflow around prayers). Time zone is Asia/Shanghai (UTC+8). |
| 9 | **Citi Bike trip data (NYC)**. https://s3.amazonaws.com/tripdata/index.html ; licence: https://citibikenyc.com/data-sharing-policy | **Trip-level timestamps**, which you can bin to 1 min | About 2 k stations | 2013 → now | Citi Bike Data License Agreement (not CC) | **Yes, no login**: the S3 bucket listing was read (`2013-citibike-tripdata.zip` …). | F, K, I at true minute resolution, built by aggregating departures and arrivals per station or cluster. Per-station minute counts are sparse, so aggregate to clusters or 5 min. America/New_York time zone. |
| 10 | **Telecom Italia Big Data Challenge, Milan** (SMS/call/internet activity per grid cell). https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/EGZHFV ; descriptor: Sci. Data 2015, https://www.nature.com/articles/sdata201555 | **10 min** | 10,000 cells of about 235 m | 2013-11-01 → 2014-01-01 (62 daily files, ~300 MB each) | **ODbL 1.0** | **Yes, no login**: the Dataverse API lists 62 unrestricted files. The landing page returns 202 (bot check) but opens in a browser. | **K, I, E.** A dense regular grid makes it ideal for leave-one-cell-out kriging and block-dropout imputation pretraining. It contains strong event spikes (San Siro football matches, Christmas). Europe/Rome time zone. Activity is a proxy for people present, scaled by an unknown constant. |
| 11 | **ROBOD, Room-level Occupancy and Building Operation Dataset** (Singapore). https://doi.org/10.6084/m9.figshare.19234530 | 5 min | 5 rooms (occupant counts plus Wi-Fi device counts) | 181 days | CC BY 4.0 | **Yes**: the figshare API lists `SupplementaryData.zip`. The landing page needs a browser. | Niche. It pairs a noisy proxy (Wi-Fi counts) with true occupancy, which loosely mirrors our "counter estimate, not hand count" label. Low priority. |
| 12 | **Crowdedness at the campus gym** (UC Berkeley, Kaggle). https://www.kaggle.com/datasets/nsrose7224/crowdedness-at-the-campus-gym | About 10 min *(unverified)* | 1 | 2015–2017 *(unverified)* | See the Kaggle page | Page 200. **A Kaggle login is needed** to download. | A single series with a weekly and term schedule. Low value. |
| 13 | **UTD19, multi-city loop detectors** (ETH Zurich, 40 cities). https://utd19.ethz.ch/ | 3–5 min *(per docs; unverified)* | More than 20 k detectors | Varies by city | Free with conditions | **Sign-up form needed.** The link is emailed. | Vehicles, not people. Only useful if you want many cities at sub-5-min resolution. Skip unless you are doing cross-city transfer research. |

### A2. Mass-gathering and religious-site data (priority 2)

The honest summary: **nothing usable at sub-hour resolution is public.**

| # | Source | What exists | Verdict |
|---|---|---|---|
| 14 | General Authority for the Care of the Two Holy Mosques: monthly visitor and worshipper totals (press releases, e.g. https://pep.gov.sa/en/news/830, and news re-reports) | **Monthly** totals split by site (Prophet's Mosque prayers, Rawdah visits). The authority says it counts with "sensor technology at main entrances", but publishes only aggregates. | Context only. It cannot be used for training. |
| 15 | Saudi national open-data portal https://open.data.gov.sa/ (200) and the Madinah Region Development Authority | I found no minute- or hour-level crowd dataset for Madinah or the Haram. MRDA publishes city-level tourism totals in the press. | Nothing to download. Worth asking the host whether MDA has other cameras or days. |
| 16 | The Prophet's Mosque real-time crowd tracker (colour-coded green/yellow/red pathway levels, launched 2026 per news) | A live indicator only, with no history or API found *(unverified)* | Not usable. Collecting it on test days would also raise the leakage question in Part C. |
| 17 | Masjid an-Nabawi CCTV image set (Nadeem et al. 2023, figshare 10.6084/m9.figshare.19775152) and Hajj-Crowd-2021 | Images for face recognition and density classification | Image-only, so not useful. |
| 18 | Per-frame-count video datasets: **Mall** (https://personal.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html, 2,000 frames at under 2 Hz ≈ 17 min, research-only, non-commercial); **UCSD** (http://www.svcl.ucsd.edu/projects/peoplecnt/, 2,000 frames at 10 fps ≈ 200 s); **FDST** (https://github.com/sweetyy83/Lstn_fdst_dataset, 100 short videos, 13 scenes); **CroHD** (https://motchallenge.net/data/Head_Tracking_21/, 9 sequences); **Lyon Fête des Lumières** (https://zenodo.org/records/13830435, CC BY 4.0, 10 Hz trajectories in short excerpts, Dec 2022). ShanghaiTech, UCF-QNRF, JHU-Crowd and NWPU are still images. | Each series runs seconds to about 17 minutes, so none gives even one prayer cycle. | **Not useful** as time-series pretraining. They only help explain counter error versus density, which `related_work.md` #2 already covers. |

### A3. Spatio-temporal benchmarks and TSFM pretraining corpora (priority 3)

| # | Dataset | Res. | Size | Licence | Access | Use |
|---|---|---|---|---|---|---|
| 19 | **LargeST** (CA highway sensors). https://github.com/liuxu77/LargeST ; data: https://www.kaggle.com/datasets/liuxu77/largest | 5 min | 8,600 sensors, 2017–2021 (5 `.h5` files) | **CC BY-NC 4.0** (code MIT) | **Kaggle login or API key needed** | K, I at scale. **The non-commercial licence is risky** (see Part C). Its subsets (GLA, GBA, SD) are also in LOTSA. |
| 20 | **METR-LA** (207 sensors, Mar–Jun 2012), **PEMS-BAY** (325, Jan–Jun 2017), **PEMS03/04/07/08** | 5 min | Hundreds of sensors, months of data | Research use; licence not clearly stated | Via BasicTS (https://github.com/GestaltCogTeam/BasicTS) or LibCity (https://github.com/LibCity/Bigscity-LibCity-Datasets), which index the Google Drive and Baidu links | The standard kriging and imputation pretraining and debugging benchmarks. Use them to check that a leave-one-sensor-out pipeline is correct before running it on 8 recordings. America/Los_Angeles time zone. |
| 21 | **LOTSA** (Moirai's corpus). https://huggingface.co/datasets/Salesforce/lotsa_data | Mixed. Transport subsets: PEMS* and LOOP_SEATTLE at 5 min, HZMETRO and SHMETRO at 15 min, BEIJING_SUBWAY_30MIN, taxi_30min, pedestrian_counts (hourly), LargeST years | 925 GB on HF, about 27 B observations | Apache-2.0, "research purposes only" | **Yes, no login** (HF) | One place to fetch many of the above in a uniform format. Any Moirai model has already seen all of it. |
| 22 | **Chronos datasets**. https://huggingface.co/datasets/autogluon/chronos_datasets | Mixed. Includes `monash_pedestrian_counts`, `monash_traffic`, `taxi_30min`, `mexico_city_bikes`, and the training corpora `training_corpus_tsmixup_10m` and `training_corpus_kernel_synth_1m` | Large | "other" (per source dataset) | **Yes, no login** | The **KernelSynth and TSMixup synthetic corpora** are the most useful parts (see technique B5). |
| 23 | **GIFT-Eval pretraining corpus**. https://huggingface.co/datasets/Salesforce/GiftEvalPretrain | Mixed | Large | See the dataset card | **Yes, no login** | Only needed if you pretrain your own small TSFM. Low priority. |
| 24 | **Monash TS archive**. https://forecastingdata.org/ | Mixed | 30+ datasets | Mostly CC BY 4.0 | Yes (Zenodo) | Already contains #3 and traffic. Low marginal value. |

**Periodicity note (all of A).** None of these datasets has five daily, date-shifting, event-locked surges. The closest analogues are metro stations during sports and concert events (#7, #8), Milan stadium events (#10), and Melbourne events (#1, #2). Friday Jumu'ah versus Saturday corresponds loosely to a weekday/weekend effect. **Prayer-locked dynamics can only come from our own recordings or from synthetic augmentation** (B5).

---

## Part B — How others tackle this kind of problem

### B1. Winning solutions of similar competitions

25. **Traffic4cast 2022 (NeurIPS), 2nd place in the core competition: PCA + LightGBM.** arXiv 2211.00157; code https://github.com/skandium/t4c22
    The inputs were thousands of loop-counter readings. The authors compressed the counter state with **PCA** and fed it, with edge features, to **LightGBM**. This tabular approach beat most graph neural nets. **Transfer:** encode the "plaza state" from the visible cameras as a few PCA components. These components are camera-agnostic and handle cameras that appear only in test. Feed them as features to the T1, T2 and T3 GBMs.
26. **DrivenData "Power Laws: Cold Start Energy Forecasting"** (about 1,300 entrants; forecasting entities with only 1–14 days of history). Winners: https://blog.drivendata.org/blog/power-laws-cold-start-winners ; repo https://github.com/drivendataorg/power-laws-cold-start
    - **1st place:** an average of two solutions. One of them used **21 small models split by horizon window × amount of history available**.
    - **2nd place:** one global network with **per-entity scaling** plus calendar features.
    - **3rd place:** LSTM + LightGBM trained on all entities, with **per-entity normalisation**. This mattered most when only one day of history existed.
    - No external data was used.

    **Transfer:** our T2/T3 hidden camera and the test-only cameras are "cold-start" entities. Normalise each camera by a scale estimated inside the recording (or from its correlation to the plaza total), and train separate heads by horizon bucket and by how much history the camera has.
27. **IEEE ICHI 2019 DACMI imputation challenge** (12 teams; clinical multivariate time series with masked values). https://ewh.ieee.org/conf/ichi/2019/challenge.html
    The challenge retrospective concluded that "competitive machine learning and statistical models (e.g. LightGBM, MICE and XGBoost) coupled with carefully engineered temporal and cross-sectional features can achieve strong imputation performance". The top approach (MD-MTS, self-reported best) trained **one LightGBM per variable on temporal features (values before and after the gap, at distance d) plus cross-variable features**, and it beat the 3D-MICE baseline. **Transfer to T4:** this is direct. Use a GBM on [left and right edge values, distance to each edge, gap length, other cameras' in-gap values and their deltas at the edges, prayer phase], trained on artificial 5–20-minute gaps cut into train.
28. **Kaggle Web Traffic Time Series Forecasting, 1st place (Arthur Suilin): seq2seq RNN.** Code: https://github.com/Arturus/kaggle-web-traffic
    The relevant lesson for noisy targets is the variance-reduction tricks: **averaging over checkpoints and random seeds**, and using lagged "same phase last period" inputs. **Transfer:** average models across seeds and CV folds, and give "same prayer-phase in other recordings" as an input. This lesson is from memory of the write-up and was not re-verified today.

### B2. Transfer from other cities and domains — does pretraining help small targets?

29. **Cross-city few-shot pedestrian transfer (Melbourne → Dublin, Zurich)** (Urban Science 2026, doi 10.3390/urbansci10060334)
    The model is a spatio-temporal graph transformer predicting pedestrian Level-of-Service classes from hourly counters. **Fine-tuning on 5% of target-city data recovered 95–99% of in-domain performance.** KernelSHAP showed that **short-term lag features dominate in every city**, while spatial and context features matter less. This is the only cross-city *pedestrian* transfer result found. It is classification at hourly resolution with plenty of target data, so the gain will be smaller for our minute-level regression.
30. **Minute-resolution traffic benchmark of TSFMs** (Big Data Cogn. Comput. 2026, doi 10.3390/bdcc10090306; 1-min counts at 20 intersections). **The closest analogue to T2/T3 with new cameras.**
    - In-sample, a per-series ARIMA was best at h=5 (MASE 0.87), and zero-shot Chronos was the most stable across horizons.
    - In **leave-intersection-out transfer the order reversed**. Foundation models transferred best (MASE ≈ 0.61, ≈ 0.56 after few-shot adaptation), while **globally trained deep networks failed catastrophically (MASE > 4)**.

    **Takeaway:** for cameras unseen in train, prefer pretrained FMs or camera-agnostic GBMs over deep nets trained on our 8 recordings.
31. **ST-GFSL, spatio-temporal graph few-shot learning with cross-city transfer** (KDD 2022, c=136). arXiv 2205.13947; code https://github.com/RobinLu1209/ST-GFSL
    This is meta-learning across PEMS and METR-LA-style cities. It generates node-specific parameters from node meta-knowledge, retrieved by similarity of temporal characteristics. **The idea to borrow:** match each test camera to the most similar train camera by profile shape (not by ID) and reuse that camera's parameters or residual model.
32. **TSJT, target-skewed joint training** (AAAI 2025, doi 10.1609/aaai.v39i1.32102)
    The paper's point is that naive source pretraining **can hurt the target** through negative transfer. TSJT keeps only the source gradients that help the target. **Practical version:** if you pretrain on external data, gate it by CV. Keep the external data only if leave-recording-out CV improves.
33. **UniST** (KDD 2024, c=221; arXiv 2402.11838; code https://github.com/tsinghua-fib-lab/UniST) and **OpenCity** (ACM TIST 2024, c=58; arXiv 2408.10269; code https://github.com/HKUDS/OpenCity)
    These are urban spatio-temporal foundation models pretrained on 20+ traffic, crowd-flow and mobility datasets. Both report **strong few-shot and zero-shot gains on unseen cities**. Both are grid- or road-graph-oriented at 5–30-minute resolution with a lot of target context, so expect a big gap from 13 anonymous cameras at 1 minute. They are worth a zero-shot try only if time remains.
34. **Great Britain retail footfall comparison** (ISPRS IJGI 2025, doi 10.3390/ijgi14020050; Wi-Fi-probe footfall from the SmartStreetSensor network)
    LSTM won at most locations, **but the best model differed by location type**. This supports per-camera blending weights (or a stacker) over one global winner. The data is not open.

**Evidence summary for "does external pretraining help here?"** The positive results (#29, #31, #33) all involve the same modality and resolution with weeks or months of target data, and the gains are a few percent. The strongest small-data result (#30) comes from **already-pretrained generic TSFMs**, not from custom pretraining on traffic. Generic TSFMs already contain Melbourne pedestrian, PeMS and metro data (#21, #22). Expect custom external pretraining to give at most a small, uncertain gain here. Prayer-phase features and leave-one-camera-out training on our own data (see `related_work.md`) are likely to matter far more. **External data is most valuable for checking and tuning pipelines** (kriging and imputation procedures, block-gap simulators) on a large, well-understood dataset before running them on 8 recordings.

### B3. Concrete techniques worth stealing

35. **Synthetic augmentation and pretraining (Chronos KernelSynth and TSMixup, #22).** Chronos showed that convex mixes of real series (TSMixup) and Gaussian-process synthetic series (KernelSynth) improve zero-shot accuracy. **For us:**
    - TSMixup across cameras and recordings, aligned on prayer phase.
    - A small simulator of prayer-locked pulses: an arrival ramp before the adhan, a sharp outflow after salah, and per-camera lag and gain.

    Either one can pretrain a small network (TTM, an MLP) or augment GBM training for T2/T3. This is the only way to get "more data with prayer surges".
36. **Leave-one-sensor-out and block-dropout simulation on a big external dataset.** Run the exact T2 protocol (hide one sensor for a whole day) and the exact T4 protocol (5–20-min blocks) on Milan (#10) or PEMS-BAY (#20). Use this to choose the model family and features (e.g. PCA state vs. correlation-weighted neighbours) before trusting 8-recording CV. This reduces the risk of overfitting model selection to ~8 recordings.

---

## Part C — Rules check on external data

**What the pages say (verbatim).**

Competition rules (`competition_pages.md`, "rules"):
> "For a forecast or hidden-future hole, use no row from after its `now`: not the rest of that recording, nor later recordings of the same day. Models may be trained on any released row. Hidden and missing holes may use the whole released table."

> "Teams may be asked to share and explain their code, and it is checked against these rules."

Foundational Rules:
> 4b: "Submissions may not use or incorporate information from hand labeling or human prediction of the validation dataset or test data records."

> 5d: "No private sharing outside of Teams. Privately sharing code or data outside of Teams is not permitted. It's okay to share code if made available to all Participants on the forums."

> 6c: "Use of Open Source. Unless otherwise stated in the Specific Competition Rules above, if open source code is used in the model to generate the Submission, then you must only use open source code licensed under an Open Source Initiative-approved license … that in no event limits commercial use of such code or model containing or depending on such code."

> 14a: "You agree not to make any Submission that: (i) infringes any third party proprietary rights, intellectual property rights … or (ii) otherwise violates any applicable U.S. or foreign state or federal law."

> 18a: "'Competition Data' are the data or datasets available from the Competition Website for the purpose of use in the Competition…"

**What is absent.** Many Kaggle competitions have an "External Data and Tools" clause, typically allowing external data and models that are "publicly available and equally accessible to all participants" at no or minimal cost. Neither the competition-specific rules nor the Foundational Rules pasted here contain one. Nothing mentions pretrained models or a winner licence.

**Ambiguities to raise with the host on the forum:**
1. **Is external data allowed at all?** "Models may be trained on any released row" may simply be permissive, or it may be read as limiting training to released rows. Ask directly.
2. **Are pretrained models allowed** (Chronos-2, TimesFM, Moirai, TabPFN)? If yes, must their weights be public and free, and do their licences need to permit commercial use? Rule 6c covers *open-source code*. It does not say whether it extends to model weights or to datasets. Several corpora are non-commercial or research-only: LargeST is CC BY-NC, the Mall dataset is research-only, and LOTSA is marked "research purposes only".
3. **Must external data be public as of a given date, and must it be announced on the forum?** For example, does Melbourne data that you poll and archive yourself during the competition count as "public"?
4. **External data from the test days and location.** Is it allowed to use external signals from the test dates near the Haram, such as weather, live crowd trackers or news? For forecast holes, the "no row from after its `now`" rule is phrased about released rows. Does it also apply to external data timestamped after `now`? (Prayer times computed from date and location are presumably fine, because they are known in advance.)
5. **Rule 4b and hand-derived priors.** Does a hand-built prayer-surge template or simulator calibrated on train count as "human prediction"? Presumably not, since it is not built on test records, but confirm.
6. **The code-review step** ("checked against these rules"): will external data and pretrained weights need to be shared with the host?

No legal conclusion is drawn here. Ask the host before relying on anything beyond released rows plus clearly permissively licensed public models.

---

## Ranked shortlist

### Top 5 datasets to download

1. **Melbourne per-minute pedestrian counts (#1), plus the hourly history (#2).** These are the only open minute-level multi-sensor pedestrian counts, CC BY, with no login. **Start a polling job now** (at least hourly, since the window is about 3 h) to accumulate about 3 weeks × 91 sensors. Use them for leave-one-sensor-out (T2) and block-gap (T4) pipeline validation and as optional pretraining for a forecaster.
2. **Telecom Italia Milan, 10 min (#10).** ODbL, open download, and a dense 10,000-cell grid with real event spikes. It is the best testbed for kriging and imputation procedures and for "event surge" forecasting.
3. **HZMetro / SHMetro, 15 min (#8).** At 17.7 MB inside a GitHub repo, they are trivial to get. Entry/exit pairs with sharp peaks are the closest open analogue to our inflow/outflow around prayers. Use them for surge-shape pretraining or augmentation of a small forecaster.
4. **PEMS-BAY / METR-LA via BasicTS (#20).** These are the canonical 5-min kriging and imputation benchmarks. Use them to sanity-check IGNNK-style masking and GRIN/SPIN code against published numbers before running on our data.
5. **Chronos synthetic corpora, KernelSynth and TSMixup (#22).** Their recipes (rather than bulk data) are the template for prayer-phase-aligned TSMixup and synthetic prayer-pulse augmentation. This is the only route to more data that actually contains prayer-like dynamics.

Honourable mention: Citi Bike (#9) if you specifically need true 1-minute multi-sensor counts with years of history. Avoid LargeST (#19) unless the host confirms that non-commercial data is acceptable.

### Top 5 techniques

1. **Use pretrained TSFMs (zero- or few-shot) for cameras with no train history** (B2 #30). They transfer best to unseen locations, while deep nets trained only on our data fail. They are already pretrained on pedestrian, metro and PeMS data, which covers most of what external pretraining would add.
2. **Compress the visible cameras into a camera-agnostic "plaza state" (PCA, shares, ranks) and feed it to LightGBM** (Traffic4cast 2nd place, #25). This handles test-only cameras and is cheap.
3. **Treat a GBM with temporal-edge and cross-sensor features as the T4 imputer** (DACMI, #27), trained on artificial 5–20-minute gaps that match the test protocol.
4. **Use cold-start design: per-camera scaling and separate models by horizon and history amount** (Power Laws Cold Start, #26). This applies to the hidden and hidden-future camera and to the 5 test-only cameras.
5. **Augment with prayer-phase TSMixup and synthetic prayer pulses, and gate any external pretraining by leave-recording-out CV** (#35, TSJT #32). This adds data that has the right dynamics, and it guards against negative transfer from traffic or other cities. Validate pipelines on Milan or PEMS first (#36).
