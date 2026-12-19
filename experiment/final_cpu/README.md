# Paired CPU studies

These scripts run the eight-method benchmark and the component study on the
nine inputs under `data/prepared/`.

Each method receives 336 distinct search evaluations with 64 cascades per
evaluation. At most 20 representative sets are reevaluated with 1,024 new
cascades. Methods in a paired run share the same live-edge samples.

## Build the event scanners

On Windows with MinGW-w64:

```powershell
g++ -O3 -static -shared experiment/final_cpu/stack_scan.cpp -o experiment/final_cpu/qa_scan.dll
g++ -O3 -static -shared experiment/final_cpu/qa_batch.cpp -o experiment/final_cpu/qa_batch.dll
```

On Linux, build `qa_scan.so` and `qa_batch.so` and remove the Windows export
attribute from `qa_batch.cpp` if required by the local compiler.

## Run the studies

Run from the repository root. Each script writes atomic per-run JSON files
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

Aggregate outputs used by the paper are tracked in
`experiment/results/reported/final_benchmark8_30/` and
`experiment/results/reported/final_components_30/`. Per-candidate checkpoints
are excluded from Git because of their size.
