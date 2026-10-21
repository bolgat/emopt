#!/bin/bash
# Resumable full-region PNGF at 30 GHz (per-column checkpoints), then validation.
cd /home/ser/emopt/examples/experimental/pngf/fig4
export OMP_NUM_THREADS=1
PY=/home/ser/miniconda3/envs/emopt-gpu/bin/python
L=results/pngf/columns_A_30GHz_nsub8_B21.log
for attempt in 1 2 3 4 5; do
  $PY pngf_fdtd.py columns --variant A --block 21 >> $L 2>&1
  echo "attempt $attempt exit=$?" >> $L
  [ -f results/pngf/G_A_30GHz_nsub8_B21.npz ] && break
done
$PY pngf_fdtd.py validate --block 21 > results/pngf/validate_30GHz_nsub8.log 2>&1
echo "validate exit=$?" >> results/pngf/validate_30GHz_nsub8.log
