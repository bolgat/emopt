# PNGF bit-flip inverse design tutorial

Inverse design of a 30 GHz switched-beam printed antenna, using a **precomputed numerical Green's function (PNGF)** and binary
(bit-flip) optimisation, following Sun et al., *Nat. Commun.* 17:2372 (2026). The optimisation runs on plain numpy/scipy. The
electromagnetic solver that produced the PNGF (emopt-gpu CW FDTD, in this repository) is only needed to regenerate it.

## Contents

| file | what it is |
|---|---|
| `G_30GHz.npz` | The PNGF of the board at 30 GHz (1.4 GB, **not in git**, shared separately): every quantity the design needs, as linear maps from the metal-edge currents. Put it in this folder. |
| `pngf_npz_explained.ipynb` | Walks through every array in `G_30GHz.npz`, one figure per cell, and ends with a full design evaluation from those arrays. **Start here.** |
| `p5_pipeline_tutorial.ipynb` | The inverse design: the P5 pipeline (lazy-greedy DBS on tiles, then morphological cleanup, then repair and pixel polish) for one seed, with a sidelobe-mask objective over both switch states. |
| `make_p5_notebook.py` | Regenerates `p5_pipeline_tutorial.ipynb`. |
| `pngf_fig5.py` | Computes `G_30GHz.npz` column by column with emopt-gpu (`columns`, then `assemble`). |
| `sba_tiles.txt` | The paper's Fig. 5 tile design, shown for reference. |
| `../opt_core/` | The optimiser library: `bitflip_polish.py` (PNGF model, Woodbury flip solver, layout checks, pixel polish), `dbs.py` (tile units), `constrained.py` (morphological cleanup), `pipeline.py` (the pipelines P1–P5 and a command line). |

### The board

- **Substrate:** 0.508 mm thick, εr = 3.5, on a ground plane; the board is 10.5 mm × 21 mm.
- **Feed:** a 50 Ω microstrip line with a lumped 50 Ω port, entering a 10.5 mm × 10 mm design region.
- **Grid:** 1/6 mm cells. Every Ex/Ey edge of the design region on the top of the substrate is either metal or not (7677 design
  unknowns). There are also the 12 Ez edges of the switch via at the far end.
- **Switch:** with the via **closed**, the beam should point to θ = 45°, φ = 270°; with it **open**, to θ = 45°, φ = 90°.

The PNGF already contains the board's response with no design metal. Evaluating any metal pattern is then one dense linear solve,
(I − P + PG) j = −P e_inc, followed by matrix–vector products for S11 and the far field. Flipping a few edges is an exact low-rank
(Woodbury) update of that solve.

## Setup

**Python 3.10 or newer.**
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
or with conda: `conda create -n pngf -c conda-forge python=3.11 numpy scipy matplotlib notebook nbformat`.

## Running

From this folder, with `G_30GHz.npz` in it:
```bash
jupyter notebook
```
Open `pngf_npz_explained.ipynb` first, then `p5_pipeline_tutorial.ipynb`.

To run them without the browser:
```bash
jupyter nbconvert --to notebook --execute --inplace pngf_npz_explained.ipynb
P5_QUICK=1 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 p5_pipeline_tutorial.ipynb   # ~6 min smoke run
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 p5_pipeline_tutorial.ipynb               # full run
```

The same pipeline from the command line (the result goes to `results/pipeline_sidelobe/P5_1.npz`):
```bash
PNGF_PATTERN=sidelobe python ../opt_core/pipeline.py P5 1
```

### Runtime and memory

- **Memory:** about **5 GB of RAM**. G alone is 0.95 GB of complex128, and each switch state keeps its own C⁻¹.
- **`pngf_npz_explained.ipynb`:** about a minute.
- **`p5_pipeline_tutorial.ipynb`:** on a 16-core CPU the full run (seed 1) takes about 30 min: about 4 min of DBS and 23 min of
  polish (~20 s per accepted move). Quick mode takes about 6 min.
- **Re-running:** each stage is saved to `results/` (created on first run) and reloaded on the next run with the same settings.

### Notebook settings (environment variables)

| variable | default | meaning |
|---|---|---|
| `P5_SEED` | 1 | Seed of the random starting tile design. |
| `P5_QUICK` | 0 | `1`: short smoke run (600 DBS trials, 8 polish moves); the design is not converged. |
| `P5_MAX_TRIES` | 8800 | Cap on the exact DBS evaluations. |
| `P5_POLISH_MOVES` | 800 | Cap on the polish moves. |
| `P5_RERUN` | 0 | `1`: ignore the saved stages in `results/` and optimise again. |
| `PNGF_G` | `G_30GHz.npz` here | Path of the PNGF, if kept elsewhere. |

## Regenerating the PNGF

`pngf_fig5.py` needs emopt-gpu (this repository, with the CUDA library built by `make -C src`) and petsc4py:
```bash
python pngf_fig5.py columns --freq 30     # 3874 mirror-representative columns + 2 checks, resumable (results/pngf_30GHz/)
python pngf_fig5.py assemble --freq 30    # results/G_30GHz.npz; move it next to the notebooks
```
One column (one unit-current FDTD solve plus the field extraction) takes ~53 s on an RTX 4080 SUPER, so about 57 h in total. The
x-mirror symmetry of the board halves the number of columns. The board layout constants are not stored in the npz; the notebooks
and `opt_core/bitflip_polish.py` repeat them, and they must match the PNGF.

The notebooks, `opt_core` and this folder were generated with Claude Code and have not yet been fully reviewed.
