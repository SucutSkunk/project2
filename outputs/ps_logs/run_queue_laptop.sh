#!/usr/bin/env bash
# 사후 4(회전/Gray 분리) → 사후 6(seed 추가), 노트북에서 순서대로 실행
cd /c/project2
for c in ps_full_rot ps_full_rot_s43 ps_full_rot_s44 ps_full_gray ps_full_gray_s43 ps_full_gray_s44 \
         ps_scratch_s43 ps_scratch_s44 ps_scratch_s45 ps_scratch_s46 ps_full_s45 ps_full_s46; do
  echo "[$(date +%H:%M:%S)] start $c"
  .venv/Scripts/python.exe -m scripts.train --config configs/$c.json > outputs/ps_logs/$c.log 2>&1 || echo "FAILED $c"
  echo "[$(date +%H:%M:%S)] done $c: $(tail -1 outputs/ps_logs/$c.log)"
done
echo ALL_DONE
