# MO-MSA reproducibility package

This repository contains the implementation, processed inputs, aggregate
results, and manuscript source for **MO-MSA**, a multiobjective set-search
method for cost-aware fair influence maximization in temporal networks.

The optimization problem maximizes temporal influence spread and Jain fairness
of group coverage while minimizing seed-set size. Fairness on public networks
uses structural communities and must not be interpreted as demographic
fairness.

## Repository layout

```text
experiment/imexp/                 Core algorithms, diffusion and metrics
experiment/run_comprehensive.py   Five controlled temporal-SBM experiments
experiment/run_mathoverflow_*.py  MathOverflow benchmark
experiment/run_posthoc_*.py       Three communication-network extensions
experiment/run_*scalability*.py   Real-network scalability experiments up to 2M nodes
experiment/tests/                 Unit and protocol tests
experiment/results/reported/      Run-level metrics and aggregate statistics
data/temporal_sbm/                 Synthetic event lists and group labels
data/prepared/                     Immutable processed inputs used in the paper
paper/                             LaTeX source, figures, tables and PDF
scripts/                           Dataset download and manifest utilities
```

The repository deliberately excludes virtual environments, caches, frozen
source snapshots, per-job JSON checkpoints, and large third-party raw files.
Official download locations and SHA-256 values are documented in
[`DATASETS.md`](DATASETS.md).

## Environment

The reported experiments used Python 3.12.16 with NumPy 2.5.4, pandas 3.0.5,
SciPy 1.17.1, pymoo 0.6.1.6 and NetworkX 3.6.1. CPU experiments used
PyTorch 2.13.0+cpu; GPU experiments used PyTorch 2.13.0+cu130 on an NVIDIA
A800. Install a PyTorch build compatible with the local NVIDIA driver before
installing the remaining dependencies.

```bash
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
# Install an appropriate torch build first; then:
python -m pip install -r experiment/requirements.txt
python -m pip install -e .
python -m pytest
```

## Reproduce the controlled benchmark

The five temporal-SBM datasets are included and can be regenerated from the
recorded metadata. The manager writes atomic checkpoints and can resume after
interruption.

```bash
python experiment/run_comprehensive.py --prepare
python experiment/run_comprehensive.py --start
python experiment/run_comprehensive.py --status
```

## Reproduce MathOverflow

Download the official SNAP archive, prepare the frozen protocol, and expose one
GPU. When `CUDA_VISIBLE_DEVICES=2` is used, physical GPU 2 is correctly mapped
to logical `cuda:0` inside the process.

```bash
python scripts/download_data.py --dataset mathoverflow
python experiment/run_mathoverflow_replacement_gpu.py --prepare
CUDA_VISIBLE_DEVICES=2 python experiment/run_mathoverflow_replacement_gpu.py --start
python experiment/run_mathoverflow_replacement_gpu.py --status
```

## Reproduce the communication extensions

```bash
python scripts/download_data.py --dataset communication
python experiment/run_posthoc_communication_gpu.py --prepare
CUDA_VISIBLE_DEVICES=2 python experiment/run_posthoc_communication_gpu.py --start
python experiment/run_posthoc_communication_gpu.py --status
```

## Run the WikiTalk scalability benchmark

```bash
python scripts/download_data.py --dataset wikitalk
python experiment/run_wikitalk_scalability_gpu.py --prepare
CUDA_VISIBLE_DEVICES=2 python experiment/run_wikitalk_scalability_gpu.py --start
python experiment/run_wikitalk_scalability_gpu.py --status
```

The scalability runner measures synchronized wall time and peak CUDA allocated
memory. Its resource wrapper uses the current logical CUDA device, avoiding the
`Invalid device argument` failure seen with integer device arguments in some
recent PyTorch/CUDA combinations.

## Run the larger StackOverflow-A2Q MO-MSA study

This focused feasibility experiment uses nested 100K, 1M and 2M node samples
from the 2.46M-node StackOverflow question-answer temporal network. It runs
MO-MSA-v3 only (three seeds per size) and therefore must not be presented as a
new comparison against the external baselines.

```bash
python scripts/download_data.py --dataset stackoverflow-a2q
python experiment/run_stackoverflow_momsa_gpu.py --prepare
CUDA_VISIBLE_DEVICES=2 python experiment/run_stackoverflow_momsa_gpu.py --start
python experiment/run_stackoverflow_momsa_gpu.py --status
```

## Check the crossover mechanism

Run the exact check for all 1,520 combinations of unequal parent sizes
and intersection sizes up to budget 20. This step needs only Python.

    python experiment/cardinality_audit.py --verify-only

For the archive analysis, first generate the controlled, MathOverflow and
communication checkpoints above. Alternatively, pass the manuscript
supplement's extracted inputs directory as a positional argument.

    python experiment/cardinality_audit.py
    python experiment/cardinality_audit.py /path/to/inputs --out audit-output

The default output directory is `experiment/results/runs/cardinality/`.
The CSV records one row per run. The LaTeX file reports equal-run averages
within each network. The original 270 archives yield 639,080 unequal-size
pairs. The probability of generating a smaller-endpoint set absent from
the current archive averages 9.84% for uniform bit crossover and 20.71%
for set crossover. These are pre-mutation probabilities. Archive members
need not match the full evaluation cache, and these figures do not measure
final HV or IGD+ gains. Aggregate benchmark CSVs alone cannot reconstruct
the parent sets.

## Reported results

`experiment/results/reported/` contains all run-level metric tables needed to
audit means, standard deviations, paired Wilcoxon tests, Holm corrections and
average ranks. The much larger per-candidate checkpoint archive is not tracked
by Git; it should be deposited in an archival service such as Zenodo if public
release of every candidate solution is required.

The paper excludes Email-Eu and contact-network experiments. They are not part
of this clean release.

## Scope and licensing

- CEA-FIM-MO-TIC and SetMOGWO-MO-TIC are adaptations to the common three-objective
  temporal protocol, not verbatim reproductions of the original papers.
- Structural groups on public networks are evaluation proxies, not protected
  attributes.
- See [`LICENSE-NOTICE.md`](LICENSE-NOTICE.md). No open-source license has been
  selected yet; third-party datasets remain subject to provider terms.

