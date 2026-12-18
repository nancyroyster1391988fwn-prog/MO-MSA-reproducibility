# MO-MSA reproducibility package

This repository contains the final implementation, processed inputs, aggregate
results and manuscript source for **MO-MSA**, a multiobjective set-search
algorithm for cost-aware fair influence maximization in temporal networks.

MO-MSA jointly maximizes temporal influence spread and Jain fairness of group
coverage while minimizing seed-set size. The final method combines
variable-cardinality set search, coverage-guided equal-cardinality exchange,
adjacent-cardinality continuation, conditional prefix expansion and
budget-aware representative selection.

Fairness on public networks is measured across structural communities and does
not represent demographic fairness.

## Final paper results

The final paired study contains eight algorithms, nine networks and 30 runs per
network. Every search receives 336 unique candidate evaluations. Search fitness
uses 64 cascades and at most 20 representative solutions are validated with
1,024 fresh cascades.

The component study contains MO-MSA and six one-component variants. It tests
temporal initialization, set crossover, fairness-guided exchange,
adjacent-cardinality continuation, conditional prefix expansion and
representative selection.

Tracked aggregate results are available here:

- `experiment/results/reported/final_benchmark8_30/`
- `experiment/results/reported/final_components_30/`

The final manuscript, figures and generated LaTeX tables are under `paper/`.

## Repository layout

```text
experiment/imexp/                 Algorithms, baselines, diffusion and metrics
experiment/final_cpu/             Final benchmark and component-study runners
experiment/results/reported/      Auditable aggregate and run-level metrics
data/prepared/                     Nine immutable processed inputs
data/temporal_sbm/                 Synthetic event lists and group labels
paper/                             Final LaTeX source, figures, tables and PDF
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

## Reproduce the final CPU studies

Build the two strict-time native scanners and launch the resumable runners.
Detailed commands and output descriptions are in
`experiment/final_cpu/README.md`.

```powershell
g++ -O3 -static -shared experiment/final_cpu/stack_scan.cpp -o experiment/final_cpu/qa_scan.dll
g++ -O3 -static -shared experiment/final_cpu/qa_batch.cpp -o experiment/final_cpu/qa_batch.dll

python experiment/final_cpu/benchmark8.py
python experiment/final_cpu/benchmark8_summary.py

python experiment/final_cpu/component30.py
python experiment/final_cpu/component_summary.py
python experiment/final_cpu/component_plot.py
```

The runners save each paired run atomically and skip completed files. The
validation seed stream is independent of the search stream. The representative
selection ablation reuses the exact MO-MSA search archive.

## Earlier GPU and scalability protocols

The earlier controlled, MathOverflow, communication and scalability runners
remain under `experiment/` for auditability. WikiTalk is outside the final
paper experiments. The final reported tables use only the nine datasets and
protocols identified above.

## Scope and licensing

- CEA, SetMOGWO, FIMMOGA++ and Welfare are adaptations to the common
  three-objective temporal protocol.
- Structural groups on public networks are evaluation proxies.
- See `LICENSE-NOTICE.md`. Third-party datasets remain subject to provider
  terms.
