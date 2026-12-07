#!/bin/bash
# Full U-Net pipeline: learning-rate x dropout search on fold 0, then 4-fold CV with the best setting.
# Every step resumes, so the script can be re-run after an interruption.
set -e
cd "$(dirname "$0")/.."
python src/hparam_search.py --out runs/hparam --epochs 20
BEST=$(python -c "import csv;r=next(csv.DictReader(open('runs/hparam/results.csv')));print(r['lr'],r['dropout'])")
read LR DO <<< "$BEST"
echo "=== 4-fold CV with lr=$LR dropout=$DO"
for k in 0 1 2 3; do
  python src/train_unet.py --fold $k --out runs/unet/fold$k --epochs 40 --lr $LR --dropout $DO --resume
done
echo "=== CV DONE"
