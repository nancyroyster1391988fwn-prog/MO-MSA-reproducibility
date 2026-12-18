# Final CPU studies

This directory contains the exact paired CPU protocol used for the final
eight-method benchmark and six-component ablation study.  It uses the nine
prepared inputs tracked under `data/prepared/`.

All methods receive 336 unique search evaluations with 64 cascades per search
evaluation.  At most 20 representative sets are reevaluated with 1,024 fresh
cascades.  Methods in the same run share random live-edge worlds.

## Build the strict-time scanners

On Windows with MinGW-w64:

```powershell
g++ -O3 -static -shared experiment/final_cpu/stack_scan.cpp -o experiment/final_cpu/qa_scan.dll
g++ -O3 -static -shared experiment/final_cpu/qa_batch.cpp -o experiment/final_cpu/qa_batch.dll
```

On Linux, build `qa_scan.so` and `qa_batch.so` and remove the Windows export
attribute from `qa_batch.cpp` if required by the local compiler.

## Run the studies

Run from the repository root.  Each script writes atomic per-run JSON files
under its local `results/` directory and resumes completed runs.

```powershell
python experiment/final_cpu/benchmark8.py
python experiment/final_cpu/benchmark8_summary.py

python experiment/final_cpu/component30.py
python experiment/final_cpu/component_summary.py
python experiment/final_cpu/component_plot.py
```

The benchmark compares MO-MSA, MOEA/D, SPEA2, NSGA-III, CEA, SetMOGWO,
FIMMOGA++ and Welfare.  The component study replaces one component at a time:
temporal initialization, set crossover, fairness-guided equal-cardinality
exchange, adjacent-cardinality continuation, conditional prefix expansion and
budget-aware representative selection.

Aggregate outputs from the reported runs are tracked in
`experiment/results/reported/final_benchmark8_30/` and
`experiment/results/reported/final_components_30/`.  Per-candidate checkpoints
are intentionally excluded from Git.
