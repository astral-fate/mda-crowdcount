# Saturday (private board) plausibility audit — 20 Nov 2026

Built by `scripts/audit_saturday.py` (read-only: it changes no submission). Per-hole numbers are in
`logs/audit_saturday_holes.csv`, camera D checks in `logs/audit_saturday_D.csv` and `logs/audit_saturday_DF_ratio.csv`.

## 1. What we do for the private board, in plain words

- The final ranking uses **Saturday 19 Sep only**. The public board shows Friday only, so it tells us nothing about
  our Saturday rows.
- So every Saturday change was decided **offline**: we make fake holes in data where we know the answer (other days,
  and Saturday's own released minutes), fill them, and score them the same way Kaggle does. A change only went in if it
  beat the current recipe by more than 0.01 and in most of those practice runs.
- On 19–20 Nov we tested 7 more Saturday ideas this way (more seeds, a fine-tuned TabPFN on 4 rented A100 GPUs, a
  forecast "bridge" across the hole, a camera D level anchor, and others). **All 7 failed** the bar, so Saturday stays
  as it is.
- The one thing that does help the private board is the **second final pick**. Kaggle keeps the better of your two
  picks, so pick 2 (v68hedge) is a different but equally good bet on Saturday's forecast rows.

## 2. Can an "LLM as a judge" improve the score?

Not directly. No model, LLM or otherwise, knows Saturday's true counts, so it cannot tell which of two reasonable fills
scores better. What a judge *can* do is catch **mistakes**: a broken join, a hole filled from the wrong camera, a
spike, a negative number, a level that makes no physical sense. That is what this audit does. It combines automatic
checks with me (Claude) reading every chart as the judge.

One rule we keep: **no hand edits to Saturday rows.** Changing a forecast because we can see where the camera reopens
30 minutes later would be indirect use of future information. A participant asked about exactly this in discussion
760486. Any fix found here would have to be a general rule that passes the offline practice runs first.

## 3. What was checked

| Check | Plain meaning | Saturday result |
|---|---|---|
| Blank, negative, or above 1.5× the camera's daily high | broken numbers | **0** problems in 2,123 rows |
| Jump at the start of a hole | does our fill connect to the last real minute? | largest = 0.69 of the warning line |
| Jump at the end of a missing gap | does it connect to the next real minute? | largest = 0.91 of the warning line |
| Jump inside a hole | sudden spikes in our own fill | largest = 0.72 of the warning line |
| Our level vs the host reference | how far we stray from the baseline | median 1.00–1.09 per kind |
| Camera D size vs camera F, by hour | is our hidden camera the right size? | inside the range of the real days |

The **warning line** is the size of a camera's real one-minute jumps that only 1% of minutes exceed. Camera D is never
released on Saturday, so for D we use its jumps on the training days. Score 1.0 = as big as that line.

| Day | Kind | Holes | Over the warning line | Ours / host ref (5% · median · 95%) |
|---|---|---|---|---|
| Fri (public) | forecast | 83 | 3.6% | 0.68 · 0.94 · 1.16 |
| **Sat (private)** | forecast | 97 | **0%** | 0.80 · 1.01 · 1.40 |
| **Sat (private)** | missing | 29 | **0%** | 0.95 · 1.01 · 1.08 |
| **Sat (private)** | hidden (camera D) | 12 | **0%** | 0.76 · 1.09 · 1.72 |
| **Sat (private)** | hidden-camera forecast (D) | 11 | **0%** | 0.60 · 1.03 · 2.01 |

No Saturday hole crosses the warning line (on Friday 3.6% of forecast holes did). Saturday's forecasts stray a bit
further from the host reference at the top end (95% point 1.40 vs 1.16 on Friday): those are the after-prayer climbs
explained below. Nothing on Saturday is broken or out of shape.

## 4. The pictures

**Every camera on Saturday.** Grey = real counts the host released; coloured = our fills; dashed = host reference.
Red numbers mark the 12 most unusual holes.

![Saturday overview](figures/sat_audit/sat_overview.png)

**The 12 most unusual Saturday holes, close up** (solid = final pick 1, dashed blue = final pick 2 where it differs;
grey band = the 30 minutes the camera is blacked out after `now`). The animated version steps through the top 24:
[sat_flipbook.gif](figures/sat_audit/sat_flipbook.gif).

![Top 12 holes](figures/sat_audit/sat_top12_sheet.png)

**Camera D** (never released on Saturday, so every minute is ours):

![Camera D](figures/sat_audit/sat_camD.png)

**Is camera D the right size?** Camera D's count divided by camera F's, hour by hour. Grey lines are real days
(4, 5, 11, 12 and 18 Sep); orange is our Saturday fill; dashed is the host reference.

![Camera D size check](figures/sat_audit/sat_camD_ratio.png)

For comparison, the same overview for Friday (public board): [fri_overview.png](figures/sat_audit/fri_overview.png).

## 5. Judge's verdict (Claude, reading the charts)

1. **No bugs found.** Every fill joins the last real minute before it (and missing gaps also join the minute after),
   and nothing jumps, goes negative or goes blank.
2. **The big moves follow the prayer cycle, as they should.**
   - After asr (15:54 origin), the A/E/F forecasts dip, then climb: people are inside praying, then come out.
   - After maghrib (18:40 origin), the forecasts climb steeply. For example, camera A goes 120 → 260.
   - The host reference just repeats the last value, so these are our biggest bets against it. Offline practice runs
     showed this shape scores better than a flat line.
3. **Camera D's "steps" are the same prayer pattern.** At 12:23 and 15:54 our hidden-camera forecast stays low for 15
   minutes, then the hidden fill jumps 3× when the camera's hole resumes after the blackout. Both origins come a few
   minutes after the call to prayer (dhuhr 12:17, asr 15:42), so the window most likely falls during the prayer itself,
   and the exit crowd arrives afterwards. The hidden fill sees the other cameras at those later minutes; the
   hidden-camera forecast is not allowed to. We already tested forcing the two to meet (G70); it made
   things worse by 0.039.
4. **Camera D's level is believable.**
   - At 14:00 our D is 0.50× camera F. The real days show 0.41–0.51 (Saturday 12 Sep: 0.51), while the host
     reference assumes 0.29.
   - That explains why our D sits up to 2× above the reference at midday: the reference is the odd one out there.
   - Our only lean is 16:00, at 0.25 against 0.17–0.20 on the real days. That is one hour and a small gap, far inside
     day-to-day noise.
5. **Pick 1 and pick 2 differ only where intended:** the Saturday forecast rows, by a few percent (dashed vs solid).

**Bottom line:** the audit raises nothing that justifies changing Saturday. The private score now depends mostly on
how Saturday's crowds happened to move. Single-day noise is about ±0.03–0.06 per kind, while every remaining model
tweak we measured is worth 0.003 or less.

## 6. What else could still move the private board (ranked)

1. **Keep the two finals as they are:** v67s10final + v68hedge. They are already the best expected score plus a real
   second chance.
2. **No more Saturday model changes before the deadline.** 7 of 7 ideas tested this week failed offline. Changing
   rows without that proof is a coin flip with a downside.
3. If time is left over, the only honest kind of experiment is one more **offline-tested rule** (never a hand edit),
   with the same >0.01 bar. Nothing in this audit points to a candidate.
