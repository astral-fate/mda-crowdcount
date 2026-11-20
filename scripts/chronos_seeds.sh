#!/bin/sh
# Extra fine-tuned Chronos-2 seeds 4-7 on the local GPU (same recipe as ft_mixup / s1-s3: TSMixup payload with its
# own mixing seed, 2000 steps, batch 16, context 360). Log: logs/chronos_seeds.log
cd "/d/Madinah Ethical AI Competition"
for i in 4 5 6 7; do
  echo "=== seed $i $(date)"
  python src/chronos_mixup.py $i data/cache/chronos_ft_payload_mixup_s$i.pkl || exit 1
  python -u scripts/local_gpu.py chronos_ft --payload data/cache/chronos_ft_payload_mixup_s$i.pkl \
    --out data/cache/chronos_ft_pred_mixup_s$i.pkl --run ft_mixup_s$i --steps 2000 --seed $((42 + i)) || exit 1
done
echo "=== all done $(date)"
