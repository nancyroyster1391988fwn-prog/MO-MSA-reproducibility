# MO-MSA

Code and data for MO-MSA, a multiobjective seed-set search method for temporal
influence maximization with seed cost and group-coverage fairness.

The optimization objectives are temporal spread, seed-set size, and the Jain
index of group coverage. MO-MSA searches seed sets of different sizes in one
run and selects a small set of solutions for independent reevaluation.

Fairness on public networks is measured across structural communities and does
not represent demographic fairness.

## Experiments

The main benchmark compares eight methods on nine networks, with 30 paired runs
per network. Each run evaluates 336 distinct seed sets with 64 cascades per
set. Up to 20 selected solutions are then reevaluated with 1,024 new cascades.

The component study changes one part of MO-MSA at a time: temporal
initialization, set crossover, same-size exchange, adjacent-size moves, prefix
expansion, or representative selection.

Tracked aggregate results are available here:

- `experiment/results/reported/final_benchmark8_30/`
- `experiment/results/reported/final_components_30/`

The manuscript, figures, and generated LaTeX tables are under `paper/`.

## Repository layout

```text
experiment/imexp/                 Algorithms, baselines, diffusion and metrics
experiment/final_cpu/             Benchmark and component-study runners
experiment/results/reported/      Aggregate and run-level metrics
data/prepared/                     Processed inputs for the nine networks
data/temporal_sbm/                 Synthetic event lists and group labels
paper/                             LaTeX source, figures, tables and PDF
scripts/                           Dataset and manifest utilities
```

Virtual environments, caches, compiled scanners, per-candidate checkpoints and
large third-party raw files are excluded. Dataset origins and checksums are
documented in `DATASETS.md` and `data/MANIFEST.json`.

## Environment

The reported studies used Python 3.12 with NumPy 2.5.4, pandas 3.0.5, SciPy
1.17.1, pymoo 0.6.1.6 and NetworkX 3.6.1. Install an appropriate PyTorch build
before the remaining requirements.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r experiment/requirements.txt
python -m pip install -r experiment/requirements-baselines.txt
python -m pip install -e .
python -m pytest
```

## Run the CPU studies

Build the two event scanners, then run the benchmark or component study. Both
runners resume from completed per-run files. See `experiment/final_cpu/README.md`
for details.

```powershell
g++ -O3 -static -shared experiment/final_cpu/stack_scan.cpp -o experiment/final_cpu/qa_scan.dll
g++ -O3 -static -shared experiment/final_cpu/qa_batch.cpp -o experiment/final_cpu/qa_batch.dll

python experiment/final_cpu/benchmark8.py
python experiment/final_cpu/benchmark8_summary.py

python experiment/final_cpu/component30.py
python experiment/final_cpu/component_summary.py
python experiment/final_cpu/component_plot.py
```

Search and validation use separate random streams. The representative-selection
ablation uses the same MO-MSA archive, so only the selection rule changes.

## Other experiment scripts

The `experiment/` directory also contains GPU and scalability scripts from
earlier studies. WikiTalk is not part of the nine-network benchmark reported in
the paper.

## Scope and licensing

- CEA, SetMOGWO, FIMMOGA++ and Welfare are adaptations to the common
  three-objective temporal protocol.
- Structural groups on public networks are evaluation proxies.
- See `LICENSE-NOTICE.md`. Third-party datasets remain subject to provider
  terms.
