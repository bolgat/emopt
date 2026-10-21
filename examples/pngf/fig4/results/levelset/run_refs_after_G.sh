#!/bin/bash
# Waits for the full-region PNGF job (and its validation) to finish, then
# runs the fine-grid (m=3) level-set references and the GPU dipole regression.
cd /home/ser/emopt/examples/experimental/pngf/fig4
export OMP_NUM_THREADS=1
PY=/home/ser/miniconda3/envs/emopt-gpu/bin/python
L=results/levelset/refs.log
echo "waiting for full-G job: $(date)" >> $L
until grep -q "validate exit" results/pngf/validate_30GHz_nsub8.log 2>/dev/null; do sleep 60; done
echo "starting: $(date)" >> $L
$PY fig4c_fdtd.py --backend gpu --freq 30 --design dipole --gap 2.0 \
    --out results/levelset/gpu_dipole_regression.npz > results/levelset/gpu_dipole_regression.log 2>&1
echo "gpu dipole regression: $(grep 'Zin' results/levelset/gpu_dipole_regression.log)" >> $L
$PY levelset_reference.py --m 3 --xr 35 35.3333 35.6667 36 36.3333 36.6667 37 >> $L 2>&1
echo "done: $(date)" >> $L
