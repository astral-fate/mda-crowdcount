#!/usr/bin/env bash
# Validation bank v2: every GPU job for the new replica copies, one at a time (local RTX 2060).
# Log: logs/bank_v2_queue.log ; each step prints "STEP <name> ok" or the script stops ("STEP <name> FAILED").
cd "/d/Madinah Ethical AI Competition"
export MDA_GPU=local PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
TAGS="C D E F S1 S2 S3 S4"
# START=<step name> resumes from that step (earlier steps are skipped)
STARTED=${START:+no}; STARTED=${STARTED:-yes}
step() { local name=$1; shift; if [ "$STARTED" = no ]; then if [ "$name" = "$START" ]; then STARTED=yes; else echo "STEP $name skipped"; return; fi; fi; echo "STEP $name start $(date +%H:%M)"; if "$@" > "logs/bank_v2_$name.log" 2>&1; then echo "STEP $name ok $(date +%H:%M)"; else echo "STEP $name FAILED $(date +%H:%M) (logs/bank_v2_$name.log)"; tail -5 "logs/bank_v2_$name.log"; exit 1; fi; }
step chronos_ft  python scripts/replica_v2_models.py chronos --tags $TAGS --seeds 0 1 2 3
step r11v2       python scripts/replica.py configs/replica/r11v2.yaml --tags $TAGS
step imputer     python scripts/replica_v2_models.py imputer --tags $TAGS
for m in timesfm moirai moirai_large moirai_moe; do
  step fm_$m .venv_fm/Scripts/python scripts/fm_forecast.py $m fm_tasks_replica.pkl fm_${m}_replica.pkl
done
for m in bolt tirex; do
  step fm_$m python scripts/fm_forecast.py $m fm_tasks_replica.pkl fm_${m}_replica.pkl
done
step fm_toto     .venv_toto/Scripts/python scripts/fm_forecast.py toto fm_tasks_replica.pkl fm_toto_replica.pkl
step fm_chronos_mv python scripts/chronos_mv_zs.py --replica
echo "QUEUE DONE $(date +%H:%M)"
