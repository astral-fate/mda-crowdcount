# 2. Rules and standing user decisions

## Competition rules that matter (source: `docs/competition_pages_20261104.json`, `docs/competition_facts.md`)

- Deadline **Sat 21 Nov 2026 23:59 Madinah (20:59 UTC)**. Select **2** final submissions; Kaggle scores both on the
  private board and keeps the better one.
- 5 submissions a day per team. Our team is a **merged team** (team account + aa1977, merged 14 Nov): the total is
  capped at 5 × days running, so 5 new slots appear at **00:00 UTC (03:00 Madinah)** every day.
- Pretrained models and training on the other test day are allowed. Forecast and hidden-future may use no row after
  their origin. Hidden and missing may use the whole released table.
- No hand labelling or human prediction of test records. Code may be requested and is checked against the rules.
- Learning from public-board feedback (probing) is allowed — **user decision 2026-11-08**. It changes only Friday rows.

## Never do

- **Never print or write secrets.** They live only in `.env` (KAGGLE_API_TOKEN, KAGGLE_COMPETITION, S2_API_KEY,
  MODAL_PROFILE, HF_TOKEN, TABPFN_TOKEN). Load with `set -a && . ./.env >/dev/null 2>&1; set +a`.
- **Never store or use the teammate's Kaggle key.** Never store an HF write token.
- **Never submit without the user's explicit OK for that batch.**
- **Never select a probe as a final.** Never use the sample-submission "leak" (`v35lk`, `v35lksat`): it scored
  0.804 (+0.086 worse) — a trap, confirmed by the forum author.
- **Never restart a background job that Claude Code killed for low memory without asking.**
- Never use the KaggleApi page create/update/delete calls.
- Don't work around the blocked deletion of `D:/ext_models` and `C:/Users/Toooo/limix_ckpt`; the user deletes them.
- Don't re-raise the second-account question as a violation (settled by the 14 Nov merge).

## How to work with this user

- Deliverables go in local `.md` files (plus PNG/SVG figures), **never Artifacts**.
- Explain plainly: short tables, plain words, numbers. They are not a time-series expert.
- Use `run_in_background` for long commands, never `&`.
- **GPU:** local RTX 2060 6 GB (`MDA_GPU=local`); Modal credits are gone. One heavy job at a time.
- **Disk:** D: is nearly full — large files go to **F:**.
- Windows: scheduled tasks can't be created by Claude (classifier blocks it); the user runs `scripts/schedule_*.ps1`
  with `!` if ever needed.
