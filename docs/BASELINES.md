# Added multiobjective baselines

## Names, sources and scope

All report the same maximization vector: (TIC spread, negative seed count, Jain fairness of group coverage). Seed count lies in [1, budget]. The two domain algorithms are explicitly authorized adaptations, not reproductions of their papers' experiments or original objectives.

| CLI name | Engine/source | Status |
|---|---|---|
| MOEA/D | pymoo 0.6.1.6 MOEAD, Tchebycheff decomposition | Binary seed-set adapter |
| SPEA2 | pymoo 0.6.1.6 SPEA2 | Binary seed-set adapter |
| NSGA-III | pymoo 0.6.1.6 NSGA3 | Binary seed-set adapter |
| CEA-FIM-MO-TIC | Ma et al., CEA-FIM Algorithms 1--4, DOI 10.1109/TETC.2024.3403891 | Three-objective TIC adaptation |
| SetMOGWO-MO-TIC | Razaghi et al., *On the Group-Fairness-Aware Influence Maximization in Social Networks*, Algorithm 1 | Three-objective TIC adaptation |

Primary implementation documentation: https://pymoo.org/algorithms/moo/moead.html , https://pymoo.org/algorithms/moo/spea2.html , https://pymoo.org/algorithms/moo/nsga3.html . Implementation was inspected locally in the pinned package. Author SetMOGWO repository: https://github.com/mroayaei/setMOGWO . Source snapshot and license are retained under reference_notes; this repository's algorithm is independently written from the paper, not an execution of that upstream script. The repository and paper differ on leader tie handling, C sampling and step expressions; this adaptation follows the paper pseudocode, with choices below disclosed. GFMOGWO (Zhao et al.) is a different algorithm and is not substituted for SetMOGWO.

## Generic binary adaptations

Use random initial cardinality uniform over 1..budget and uniformly sampled nodes, uniform crossover (probability 1), per-bit mutation 1/n, and random repair for over-budget or empty sets. All objective signs are converted for pymoo minimization. Fixed natural scales are spread/n, seed_count/budget, Jain/1; no final-validation information is used for these scales.

MOEA/D uses Tchebycheff decomposition, 10 neighbors (capped at population), 0.9 neighbor mating probability. MOEA/D and NSGA-III use complete Das-Dennis simplex lattices: population 21 = 3 objectives with five partitions. Incompatible population sizes fail explicitly rather than silently changing the number of subproblems. SPEA2 uses a fresh survival object on every run and fixed-scaled objectives; no state is shared between sequential runs. Duplicate elimination is disabled within pymoo for consistent proposal accounting; the evaluator caches identical repaired seed sets.

## CEA-FIM-MO-TIC changes

Preserved: Louvain communities, PageRank node scores, community score size times summed group urgencies, urgency exp(-group coverage by seeded communities), community-guided initialization and duplicate repair, best/worst positional crossover with probability 0.6, per-position community-guided mutation with probability 0.1. Communities use an unweighted undirected projection of positive-probability events; PageRank uses its directed simple projection, damping 0.85. Louvain seed is fixed at 0. Community definitions are distinct from supplied fairness groups. Communities without unselected nodes are excluded during node sampling.

Changed: original fixed k becomes stratified initial cardinalities 1..budget. Parent pairs may differ in cardinality: crossover touches common positions, each child retains its own parent's cardinality. Original scalar MF-DCV ranking and pairwise scalar survival are replaced by Pareto rank/crowding ordering and NSGA-II environmental survival. Original static IC is replaced by the project's TIC evaluator. Therefore neither original DCV nor the original group-rationality subproblem is claimed to be implemented. This should be called an operator-level adaptation in publications.

## SetMOGWO-MO-TIC changes

Preserved from paper: set representation, three random archive leaders, nearest leader by set difference with random tie resolution, exploitation/exploration set exchanges, and individual untried-node pools. The leader subset uses ceil((C/2)*leader_size); step uses the paper's ceiling expressions (1-|A|)*D and (|A|-1)*D, capped by available source/destination sets. Exploration pools refill below 2*k (a disclosed threshold choice).

Changed: original common fixed k becomes stratified wolf-specific cardinalities 1..budget; each wolf preserves its cardinality during exchanges. Objectives become spread/-size/Jain, diffusion becomes TIC, and the archive is bounded by common crowding truncation rather than assumed small. Cooling in unique-budget mode uses fraction of unique evaluations consumed. This can stagnate, especially with few wolves per cardinality and repeated archive solutions. No restart, mutation injection, or random budget top-up is added merely to improve its rank. The paper and author's code differ; this is not a bitwise author-code reproduction.

## Budget and output protocol

`--unique-budget` gives all stochastic algorithms the same *maximum* expensive-evaluation count. Stop immediately at that count, potentially inside a generation; cached duplicates are free but counted as proposals. Stop and mark `stalled_proposal_cap` after 50 times the limit in proposals. An incomplete run is not evidence of equal-budget superiority/inferiority. Native mating and survival remain unchanged except the declared CEA adaptation. The final reporting archive is drawn from all evaluated candidates for EVERY method, capped at the common archive size. Internal breeding archives remain method-specific. Legacy mode without this flag remains available.

Every output includes data/group/source hashes, package versions, arguments and per-solution budget status. Final validation uses seed+100000, independently of search. The default runner selects at most `validation-front-size` archive candidates using crowding, then evaluates this representative subset; pilot HV/IGD+ describe these subsets, not full high-precision archives. Normalization and IGD+ reference fronts are pooled only within a run batch; scores should not be compared across separately normalized batches. The degree heuristic remains a cheap reference, not an equal-cost competitor.

## Environment and reproduction

Project-local `.venv-baselines` was created with access to existing system packages, and pymoo==0.6.1.6, pytest and pypdf were installed there. Existing global packages were not upgraded. See requirements-baselines.txt and per-run package versions.

From the project root in PowerShell:

```powershell
$env:PYTHONPATH='experiment'
.\.venv-baselines\Scripts\python.exe -m pytest experiment/tests -q -p no:cacheprovider
.\.venv-baselines\Scripts\python.exe -m imexp.gpu --data data/temporal_sbm/sbm_6groups_extreme_imbalance.txt --groups data/temporal_sbm/sbm_6groups_extreme_imbalance_groups.csv --dataset sbm --out experiment/results/multiobjective_baselines_pilot --device cpu --runs 3 --population 21 --evaluation-budget 336 --unique-budget --search-cascades 64 --final-cascades 1024 --validation-front-size 20 --archive-size 100 --budget 20 --seed 814400 --algorithms MOEA/D SPEA2 NSGA-III CEA-FIM-MO-TIC SetMOGWO-MO-TIC MO-MSA-v3 MO-MSA-v4 NSGA-II
```

Do not overwrite prior run directories when changing settings. Three seeds on one previously studied graph are an integration/screening experiment, not publication-level evidence or independent graph generalization. Full comparisons should use frozen settings on diverse graphs, more algorithm seeds and explicitly audited complete budgets. Parameter tuning must be separated from final testing.
