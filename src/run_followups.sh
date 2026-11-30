#!/bin/sh
# R3 (lower resolution) and, if the budget guard allows, R4 (augmentation off).
# Each run: 1-epoch probe first, then the same command resumes to the end.
cd "$(dirname "$0")/.."
while pgrep -f "train.py --config configs/R2.json" > /dev/null; do sleep 5; done
python3 src/make_followup_configs.py > logs/followup_configs.log 2>&1 || exit 1
python3 src/train.py --config configs/R3.json --stop-after-epoch 1 > logs/R3_train.log 2>&1
python3 src/train.py --config configs/R3.json >> logs/R3_train.log 2>&1
if python3 src/budget_guard.py --like R1 --epochs 18 --reserve 300 >> logs/followup_configs.log 2>&1; then
  python3 src/train.py --config configs/R4.json --stop-after-epoch 1 > logs/R4_train.log 2>&1
  python3 src/train.py --config configs/R4.json >> logs/R4_train.log 2>&1
fi
echo FOLLOWUPS_DONE >> logs/followup_configs.log
