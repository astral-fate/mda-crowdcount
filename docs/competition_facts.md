# Competition facts: everything the host has told us

Refetched 2026-11-04 from the Kaggle pages and metadata (snapshot `docs/competition_pages_20261104.json`). Compared
with the 2026-11-01 copy (`docs/competition_pages.json`), only the Timeline page changed.

## Changed or newly noticed (these change what we do)

| fact | where | what it means for us |
|---|---|---|
| **"The split is by recording: one test recording is on the public board, the other one on the private board. The private board decides the ranking."** | Evaluation | Public = one test day, final ranking = the other. "Approximately 52%" = Friday 18's 52.4% of holes, so **public = Friday, final = Saturday 19**. |
| **Final deadline moved to Sat 21 Nov 2026, 23:59 Madinah** (was Sun 22 Nov) | Timeline (edited) | Kaggle metadata agrees: 21 Nov 20:59:58 UTC. |
| **Select 2 final submissions** | rules | Our picks should be chosen for **Saturday** performance, e.g. one bold (v31sat) and one safe. Never a probe. |
| Teams up to 4; 5 submissions a day; entry and merger deadline Sun 15 Nov (Kaggle's own setting says 21 Nov) | rules, Timeline, metadata | Join or merge before 15 Nov to be safe. |
| **"one place (one camera, or cameras that watch one spot) is hidden"** | data-description | **B and G watch the same spot** (both hidden on Friday). D is hidden alone on Saturday, so D's spot has no second camera. |
| **The sample submission "is the reference baselines; it scores 1"** | data-description | We have the host's exact reference for every hole, including the hidden one ("best visible camera, scaled on the training days"). Our computed forecast and missing references match it on 100% of holes. |
| **Only 3,812 holes are scored**, but test.csv has 4,457 hole rows (forecast 2,660 vs 2,105 on the page, missing 464 vs 375, hidden 849 vs 848, hidden-future 484 = 484) | data-description | About 645 hole rows are probably not scored (minutes where the footage itself has no count: "not holes and not scored"). We cannot tell which ones. The page's row counts (test.csv 7,097) are also smaller than the file's (8,611). |
| "A gradient boosting model trained on the release scores about 0.81 on all the test holes" | Evaluation | The host's baseline, on both days. |

## Already known, confirmed again

- 13 CCTV cameras on the plaza around **Masjid Al-Ghamama, about 500 m from the Prophet's Mosque**. The plaza "fills and
  empties around the five daily prayers, as worshippers walk to and from the Haram". This fits the crowd-flow finding:
  A, E, F and D move 5–7 minutes before B/G.
- Counts come from a crowd counter fine-tuned on hand counts, one frame every 2 seconds, averaged per minute. They are
  "a model's estimate, not a hand count", which explains the minute-to-minute noise floor.
- Forecast / hidden-future holes: **"use no row from after its now: not the rest of that recording, nor later
  recordings of the same day."** Training may use any released row. Hidden and missing holes may use the whole
  released table.
- Every camera is blank for 30 minutes after each forecast's now.
- Code may be asked for and is checked against the rules. No prizes on Kaggle; the board feeds the hackathon selection.

## Not reachable from here

- The **Discussion** forum needs a logged-in browser. Host clarifications posted there are not in this document;
  paste them in if you find any.
