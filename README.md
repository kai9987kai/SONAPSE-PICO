# SONAPSE-PICO

Megabyte-scale standalone recurrent agents. Train with teachers, distil, prune and quantize, then deploy a single `.pico` file that runs on NumPy alone.

**Results and honest limitations:** [reports/REPORT.md](reports/REPORT.md)

## Setup (Windows CPU)
```powershell
pip install numpy==2.4.3 torch==2.11.0 psutil pytest
```
The runtime needs **NumPy only**. Torch is for training only.

## GUI
```powershell
powershell -File run_viewer.ps1      # http://127.0.0.1:5185
```
- **Watch:** episodes computed live from any exported `.pico`, with the hidden-state heatmap and action probabilities.
- **Live learning:** keeps training a chosen model after export. It runs DAgger rounds (agent acts, expert labels) with replay, quantizes each round back to the model's own precision, checks the budget, scores on validation seeds, and saves a watchable snapshot to `exports/live/`.
- **Packages:** byte breakdown per tensor, plus recorded tier results.

## CLI
```powershell
$env:PYTHONPATH="src"
python -m sonapse_pico.cli smoke                                # tiny end-to-end check
python -m sonapse_pico.cli inspect exports/pico-1/model.pico    # byte-by-byte breakdown
python -m sonapse_pico.cli infer exports/pico-1/model.pico --seed 0
python -m sonapse_pico.cli evaluate exports/pico-1/model.pico   # clean isolated process, test seeds
python -m pytest -q tests
```

## Full campaign (about 4 h on 8 CPU threads)
```powershell
python experiments/stage1_teacher.py                     # expert data + DAgger, teachers A/B
python experiments/p01_platos_key_analogue.py            # P01 labelled analogue
python experiments/stage2_kd_ladder.py gru 64 3          # P02-P04 ladder (also: connectome 16 2)
python experiments/stage2_kd_ladder.py gru 256 1 A,C     # size sweep (16..768)
python experiments/stage3_compress.py experiments/cache/students/gru256_C_s0.pt gru256C   # P07/P09/P10
python experiments/stage4_tiers.py                       # select by validation, package, clean test eval
python experiments/baselines_test.py                     # expert/oracle/teacher on the same test seeds
```

## Layout
- `src/sonapse_pico/`
  - `env.py`, `experts.py`: task and algorithmic experts
  - `models.py`: GRU and region connectome
  - `train.py`, `align.py`: KD and Procrustes alignment
  - `compress.py`, `fmt.py`: pruning, QAT and the exporter
  - `runtime.py`: standalone NumPy runtime and `.pico` v1 spec
  - `standalone_eval.py`, `viewer.py` + `static/`, `cli.py`
- `exports/pico-{1,3,5}/`: `model.pico` + `manifest.json`, the deployable packages
- `experiments/cache/`: training-only artifacts. Never needed at runtime.
