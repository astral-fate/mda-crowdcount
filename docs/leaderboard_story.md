# The story so far, and how someone gets 0.629

Written 2026-11-07 01:30 (Madinah). Sources: `docs/ablation_log.md` (every experiment and submission),
the public leaderboard pulled with the Kaggle CLI at 01:25, and three checks run tonight.

## 1. Where we stand

| | Public score (Friday 18 Sep only) |
|---|---|
| 1st, Mohammed A.Metwally | **0.629** |
| 2nd, Youssef Othman | 0.682 |
| 3rd to 17th | 0.695 to 0.714 |
| **us, 18th** | **0.715** (v36shr) |

Lower is better. The leader is an outlier: 0.053 ahead of 2nd, while 2nd to 20th sit inside 0.036.

The public board is **Friday only**. The final ranking is the private board, **Saturday 19 Sep only**,
where the hidden camera is D instead of B and G. Nothing on the public board measures Saturday.

## 2. The story in four phases

**Phase 1, data and features (0.885 to 0.810).** Per-kind LightGBM, then prayer-time features and training on
the other test day gave the single biggest jump, -0.076. Ensembles and corrections did nothing.

**Phase 2, model families (0.810 to 0.718).** TabPFN for hidden and hidden-future, fine-tuned Chronos-2 for
forecast, same-day gap training for missing, cameras I to M as inputs (-0.058 and -0.024). Then averaging
four forecasters (-0.005) and re-weighting missing (-0.005).

**Phase 3, tuning on validation (no gains, many losses).** Gates, experts, replica-tuned weights,
more zero-shot models: every one chosen on our offline validation lost on the public board
(v12, v16full, v20, v21fg, v21hx, v23a, v23c, v32tabfri). Lesson: our offline folds rank big changes
correctly but cannot rank small ones, and they rank forecast recipes backwards.

**Phase 4, reading the board directly (0.718 to 0.715).** Probes that replace one hole kind with the host's
reference revealed our Friday score per kind. Shrinking toward the host's reference on the hard kinds
gave -0.003. The sample-submission "leak" was tested and is a trap (+0.086), now confirmed by its own author.

## 3. Our Friday score, kind by kind

| Kind | Ours | Best realistic floor | Room |
|---|---|---|---|
| forecast | 0.716 | unknown; every recipe we tried is 0.716 to 0.764 on real holes | ? |
| missing | 0.696 | noise floor about 0.58 | small |
| **hidden (cameras B, G)** | **0.81** | 0.52 to 0.55 if B's own Friday data were known | **large** |
| hidden-future (B, G) | 0.636 | | small |

The total score is the mean of the four kinds, so each kind point counts a quarter.

## 4. How could anyone reach 0.629?

To go from 0.715 to 0.629, the four kinds together must drop by 0.34.
Missing and hidden-future have little room. Forecast would need to fall from 0.716 to about 0.40 to do it alone,
which no model on this data does. **So the leader almost certainly fixed Friday hidden B and G**,
taking it from about 0.81 to about 0.50, plus a little elsewhere.
That one change predicts 0.64, close to their 0.629.

What fixing hidden B/G requires, and what we checked tonight:

- **It is not the day's overall level.** If we knew the best single scale for B and G on each Friday rehearsal,
  the hidden kind would only improve 0.884 to 0.859 and 0.802 to 0.765.
  The error is in the **shape across the day**: B's relationship to the other cameras changes hour by hour
  on Fridays, especially after Jumu'ah, and no training day shows the same shape.
- **It is not a better model on the same information.** Pooled contexts (G24), per-day models with a median (G25),
  synthetic level jitter (G26), fine-tuning TabPFN (D19, D20), multivariate Chronos (G6), deep imputers:
  all equal or worse than production.
- **No public method exists.** The only public notebook is the host's starter, and no top team has posted
  an approach. Their code is not visible to us.

That leaves three explanations, most likely first:

1. **Leaderboard probing of the hidden rows.** With 5 submissions a day, a team can submit B and G scaled hour
   by hour and read the score each time, fitting Friday's shape from the board itself. A dozen probes would
   be enough to reach the 0.50s. This information is **not in the released data**, so it cannot apply to
   Saturday, where the hidden camera is D and the public board says nothing. If this is what they did,
   their private score falls back toward the pack. It also clashes with the rule that code is checked.
2. **A genuine Friday signal we have not found**, for example the Saturday 19 Sep B and G recordings
   carrying over to Friday 18 Sep in a way our pooled training dilutes. We use Saturday as a training day,
   and the "same-week partner only" variant did not beat pooling on the rehearsals, but we have not tested it
   on the real Friday through the board.
3. **A scoring detail.** A forum post reports that combining two one-kind changes did not add up
   (0.976 + 0.976 gave 0.961, not 0.952). Our own combined change did add up exactly, so this probably
   does not explain 0.629, but the host has not answered yet.

## 5. What this means for us

- **The private board is what counts, and it is Saturday.** On Saturday the hidden camera is D, and our
  rehearsals score 0.60 to 0.65 there, not 0.81. Our weakness on the public board is mostly a Friday-only
  problem. A team ahead of us on Friday is not necessarily ahead on Saturday.
- **Do not chase the leader by probing the Friday board.** It would lift our public rank, cost slots,
  and give nothing on Saturday.
- **Spend submissions only on changes that apply to both days**, because only those can move the private
  score. Forecast and missing recipes are the two that the Friday board can measure and that carry over.
- **Correction to my earlier estimate for the forecast probes.** v32tabfri already showed a TabPFN-heavy
  forecast at 0.760 on real Friday holes, so TabPFN alone will likely read about 0.73, not 0.69.
  The probes still map the forecast bowl, but their expected value is modest.

## 6. Next steps, ranked by expected effect on the private (Saturday) score

1. ~~Same-week partner idea~~ **tested 2026-11-07 (G27), no-go.** Predicting a Friday from the next day's
   Saturday made camera B far worse on both Friday rehearsals (0.829 to 1.332 alone, 0.892 when up-weighted).
   Explanation 2 is ruled out. Same weekday helps a little (Saturday from Saturday: 0.566 to 0.544), which is a
   small lead for Saturday's camera D, to be checked on the four D rehearsals.
2. **v38gpool** (Friday hidden G from the pooled model): small, about -0.002.
3. **Forecast probes**: map the forecast recipe space so the Saturday forecast weights rest on real holes.
4. **Final picks**: v37sat plus the best hedge, decided on the last day.
