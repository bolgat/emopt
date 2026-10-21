#!/bin/bash
# Resumable Fig. 5 PNGF at 30 GHz (per-column checkpoints in results/pngf_30GHz/), then assembly.
cd /home/ser/emopt/examples/experimental/pngf/fig5
export OMP_NUM_THREADS=1
PY=/home/ser/miniconda3/envs/emopt-gpu/bin/python
L=results/pngf_30GHz_run.log
for attempt in 1 2 3 4 5; do
  $PY pngf_fig5.py columns --freq 30 > /dev/null 2>> $L
  echo "attempt $attempt exit=$? $(date)" >> $L
  n=$(ls results/pngf_30GHz/col_*.npz 2>/dev/null | wc -l)
  [ "$n" -ge 3876 ] && break
done
$PY pngf_fig5.py assemble --freq 30 >> $L 2>&1
echo "assemble exit=$? $(date)" >> $L
