# The data in plain words

A plain-language companion to [eda.md](eda.md). The figures come from `scripts/eda_explain.py` and
`scripts/eda.py`; the numbers were computed from `data/raw`.

## 1. What one number is

The organisers ran an AI **crowd counter** over the CCTV video of 13 cameras on the plaza near Masjid Al-Ghamama.
It looks at one frame every 2 seconds, which is 30 frames a minute. For each frame it estimates how many people are
in view, and then averages those 30 estimates.

So one row is: **camera X, at minute T, had about N people in view.**

- There are no dots of individual people, no positions and no images. It is only a count.
- That explains the decimals (13.1 people): it is an average of 30 estimates.
- No minute goes below 1.1. The counter almost always "sees" about one person, even in an empty view.
- The highest value is 1,147.
- No two minutes in a row are identical, so there are no stuck or copy-pasted values.

## 2. Yes, it is a time series: 13 of them, side by side

Each camera gives one value per minute, so a day is a table: minutes down the side, cameras across the top.

The real difficulty is how little of it there is:

- **Two full training days:** Friday 11 Sep and Saturday 12 Sep, 11:00–21:14 each, 8 cameras.
- **Four short clips:** 2–4 hours each, on 4 and 5 Sep.
- **Two test days:** Friday 18 Sep and Saturday 19 Sep. They have holes in them, and 13 cameras, five of which (I–M)
  never appear in training.

![one minute dots](eda/one_minute_dots.png)

How to read this chart:

- Each **dot** is one minute.
- The **line** is the 9-minute median, which is the "signal".
- The **shaded band** is the typical minute-to-minute jitter.

What it shows:

- On a busy camera (A, about 130 people) a minute sits about **3%** off the signal.
- On a quiet camera (G, about 8 people) it is about **14%** off.
- That jitter is the counter's own noise plus people stepping in and out of view. **No model can predict it.**
  This is why our best missing-gap score cannot go much below about 0.5.

## 3. Why some of it looks "scripted"

There are four separate reasons.

**1. The holes are scripted.** The organisers cut the test days on a fixed plan:

- After each of 11 "now" times (about every 55 minutes), **every camera goes blank for 30 minutes**.
- One place is **hidden all day**: cameras B and G on Friday, D on Saturday.
- About 25 short gaps of 5–20 minutes are punched out at random.

That is the regular checkerboard in `test_layout.png` ([eda.md](eda.md), section 3).

**2. My old chart made it look worse.** It drew straight lines across those 30-minute blanks, and its axis even went
below zero. It is now fixed: grey bands mark the blanks, and lines break wherever there is no data.

![daily profiles](eda/daily_profiles.png)

**3. People follow the prayer clock.** The plaza fills and empties around the five prayers, at the same clock times,
in the same shape every day:

- The crowd peaks 35–45 minutes after the Dhuhr, Jumu'ah, Asr and Isha calls.
- It peaks *before* Maghrib.

Human behaviour here really is on a schedule, and that schedule is our most useful feature.

**4. Busy cameras look smooth.** An average of 30 frames over hundreds of people is very stable, which makes it look
"too clean". Quiet cameras look jumpy because there are only a handful of people.

## 4. Does it need normalisation?

Yes, and the pipeline already does it.

The cameras live on very different scales:

| Camera | Median people in view |
|---|---|
| G | 7 |
| H | 14 |
| C | 20 |
| E | 230 |

![why log](eda/why_log.png)

What we do about the scale:

- **Log scale:** the models work on log(1 + people). On that scale every camera shows the same rises and falls
  (right panel), so one model can learn from all cameras at once.
- **Change, not level:** the forecast models predict the change from the last value, not the raw count.
- **Weights:** hidden-future and missing training rows are weighted by √level, so busy cameras count more.
- Tree models (LightGBM, CatBoost) need no other scaling. TabPFN and Chronos-2 normalise internally.

**Why the weights matter.** The score is measured in **raw people**. On the training days, cameras **A, E and F
cause 83% of the error** of the simple "last value" forecast. B, C, D, G and H together cause only 17%. Getting busy
cameras right matters far more than getting quiet ones perfect.

**How each kind of hole is scored.** Each of the four kinds is scored as our error divided by the organisers'
simple reference, then the four are averaged:

| Kind | Hole rows on the test days |
|---|---|
| forecast | 2,660 |
| hidden | 849 |
| hidden-future | 484 |
| missing | 464 |

Each kind is **25% of the score** no matter how many rows it has. One missing-gap row is worth about 6 forecast rows.

## 5. Two kinds of "noise", and what we do about each

### A. Minute jitter (section 2)

Random and unpredictable. We cannot remove it, only avoid chasing it.

| What we do | Effect |
|---|---|
| Ensembles: 3 LightGBM + CatBoost, 4 Chronos seeds, 3 TabPFN seeds, TabPFN v2 + latest | averaging cancels some of each model's own randomness |
| Smoothed inputs: recent means, medians and trends over 5–30 minutes instead of single minutes | |
| A gate that picks a model per situation: TabPFN for busy cameras, Chronos for quiet and medium ones and for I–M | forecast 0.551 → 0.528 |
| A fine-tuned Chronos gap filler that reads the gap from both sides and uses the 5 most similar cameras | missing 0.777 → 0.762 |
| *Rejected:* smoothing the gap edges, online bias correction, per-day re-weighting | all chased noise and lost on held-out days |

### B. Level shifts (the real enemy)

**The test week is 6–30% busier than the training week**, by a different amount per camera
([eda.md](eda.md), section 7). A model that learned "camera B usually has 20 people at 15:00" from the training
week will under-count in the test week.

This is predictable in part, and it is where the remaining gains are.

## 6. What we can still do

All of these run on your local GPU. Each is tested the same way: hold out a whole day, never train on it, and
adopt only if it improves the pooled score and wins on at least 3 of 4 held-out days.

| # | Idea | In plain words | Status |
|---|---|---|---|
| 1 | **Week calibration for hidden cameras** | B and G are hidden on Friday but visible on Saturday of the same week (D the other way round). Measure each camera's bias on the other day and rescale. | **Rejected.** A camera's bias does not repeat within the week (E: +2% Friday, −10% Saturday). Hidden got worse (0.490 → 0.498 at the gentlest setting); hidden-future gained 1% overall but not on Saturday (`experiments/exp_week_calib.py`). |
| 2 | **Same-week weighting** | Count the other day of the same week 3× in training. | Candidate only. Helps both real test days (0.681 → 0.659, 0.606 → 0.581) but hurts a training day; fails the pooled test. |
| 3 | **Prayer-response curves as features** | Give the model the "usual shape" of the crowd around each prayer, so it knows a peak is coming. | **Already in.** The features `p_now`, `p_tgt` and `p_d` are the plaza's typical shape now, at the target minute, and the change between them. Prayer times move only 1–3 minutes in a week. |
| 4 | **Denoised training targets** | Train on a 3-minute median target so models learn the signal, not the jitter. | **Already tested** (2026-11-01). Used for the forecast since v11 (no public gain: 0.730 vs 0.728); worse for hidden, hidden-future and missing. |
| 5 | **Noise-aware gap filling** | On jumpy cameras lean on the smooth Chronos gap filler and straight-line interpolation; on calm cameras trust the models. | **Adopted in v19.** Missing 0.762 → 0.754 with each day held out, better on 4 of 4 days (`experiments/exp_missing_noise.py`, `models/expert/missing_gate_noise.json`). |
| 6 | **Gate refresh for I–M** | These five cameras exist only on test days; re-fit the model choice for them with all their released rows. | Open. |

Results so far are in [feature_engineering.md](feature_engineering.md). The full history of what worked and what
did not is in [root_causes.md](root_causes.md).
