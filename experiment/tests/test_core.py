import numpy as np

from imexp.data import TemporalNetwork, structural_groups
from imexp.diffusion import CascadeEvaluator
from imexp.metrics import hypervolume_min, nondominated, pareto_indices
from imexp.algorithms import Candidate, MOMSA, MOMSA2, MOMSA3, NSGA2, RandomSearch, environmental_selection


def network(src, dst, times, n=4, probs=None):
    probs = np.ones(len(src)) if probs is None else np.asarray(probs, dtype=float)
    return TemporalNetwork([str(i) for i in range(n)], np.asarray(src), np.asarray(dst), np.asarray(times, dtype=float), probs,
                           np.zeros(len(src)), "toy")


def test_temporal_cascade_respects_event_order():
    net = network([0, 1], [1, 2], [1, 2], probs=[1, 1])
    groups = np.asarray(["a", "a", "b", "b"])
    ev = CascadeEvaluator(net, groups, 1, 3)
    spread, _, _, _ = ev.evaluate(np.asarray([0]))
    assert spread == 3


def test_temporal_cascade_does_not_travel_back_in_time():
    net = network([0, 1], [1, 2], [3, 2], probs=[1, 1])
    groups = np.asarray(["a", "a", "b", "b"])
    ev = CascadeEvaluator(net, groups, 1, 3)
    spread, _, _, _ = ev.evaluate(np.asarray([0]))
    assert spread == 2


def test_repeated_contacts_allow_later_retry():
    net = network([0, 0], [1, 1], [1, 2], probs=[0, 1])
    groups = np.asarray(["a", "a", "b", "b"])
    ev = CascadeEvaluator(net, groups, 1, 3)
    spread, _, _, _ = ev.evaluate(np.asarray([0]))
    assert spread == 2


def test_pareto_and_hypervolume():
    points = np.asarray([[3, 1], [2, 2], [1, 3], [1, 1]])
    assert pareto_indices(points).tolist() == [True, True, True, False]
    assert len(nondominated(points)) == 3
    assert hypervolume_min(np.asarray([[0.5, 0.5]]), np.asarray([1.0, 1.0])) == 0.25


def test_structural_groups_cover_all_nodes():
    net = network([0, 1], [1, 2], [1, 2], n=4)
    labels = structural_groups(net, minimum_size=2)
    assert labels.shape == (4,)


def test_environmental_selection_keeps_dominant_and_diverse_points():
    candidates = [
        Candidate(np.asarray([i], dtype=np.uint8), np.asarray(f, dtype=float))
        for i, f in enumerate(([3, 1], [2, 2], [1, 3], [1, 1]))
    ]
    selected = environmental_selection(candidates, 2)
    assert len(selected) == 2
    assert all(not np.any(np.all(np.vstack([c.fitness for c in candidates]) >= c.fitness, axis=1) &
                          np.any(np.vstack([c.fitness for c in candidates]) > c.fitness, axis=1)) for c in selected)


def test_equal_candidate_proposal_budget():
    net = network([0, 1, 2], [1, 2, 3], [1, 2, 3], n=4)
    groups = np.asarray(["a", "a", "b", "b"])
    for cls in (MOMSA, MOMSA2, MOMSA3, NSGA2, RandomSearch):
        ev = CascadeEvaluator(net, groups, 1, 7, common_random_numbers=True)
        opt = cls(ev, population=4, generations=3, budget=2, seed=7, archive_size=8)
        opt.run()
        assert opt.proposal_count == 16
        assert len(opt.cache) <= opt.proposal_count


def test_momsa3_uses_persistent_archive_and_group_coverage():
    net = network([0, 1, 2, 3], [1, 2, 3, 0], [1, 2, 3, 4], n=6)
    groups = np.asarray(["large"] * 5 + ["small"])
    ev = CascadeEvaluator(net, groups, 1, 11, common_random_numbers=True)
    opt = MOMSA3(ev, population=6, generations=2, budget=3, seed=11, archive_size=12)
    front = opt.run()
    assert opt.archive is front
    assert opt.proposal_count == 18
    assert any(c.genes[5] for c in opt.cache.values())


def test_momsa3_group_repair_preserves_budget_and_adds_missing_group():
    net = network([0, 1, 2, 3], [1, 2, 3, 0], [1, 2, 3, 4], n=6)
    groups = np.asarray(["large"] * 5 + ["small"])
    ev = CascadeEvaluator(net, groups, 1, 13, common_random_numbers=True)
    opt = MOMSA3(ev, population=4, generations=1, budget=2, seed=13, archive_size=8)
    genes = np.asarray([1, 1, 0, 0, 0, 0], dtype=np.uint8)
    repaired = opt._ensure_group_coverage(genes)
    assert repaired.sum() == 2
    assert repaired[5] == 1


def test_tensor_cascade_updates_earlier_activation_until_times_converge():
    from imexp.gpu import CUDACascadeEvaluator
    # The direct late edge initially activates node 2 at t=10. The path
    # 0->1->2 improves it to t=2 without increasing the active-node count;
    # only another pass can then activate node 3 at t=3.
    net = network([0, 1, 2, 0], [1, 2, 3, 2], [1, 2, 3, 10])
    ev = CUDACascadeEvaluator(net, np.asarray(['a'] * 4), 3, 7, 'cpu')
    assert ev.evaluate(np.asarray([0]))[0] == 4


def test_tensor_cascade_rejects_simultaneous_and_backward_paths():
    from imexp.gpu import CUDACascadeEvaluator
    for times in ([2, 1], [1, 1]):
        net = network([0, 1], [1, 2], times)
        ev = CUDACascadeEvaluator(net, np.asarray(['a'] * 4), 2, 7, 'cpu')
        assert ev.evaluate(np.asarray([0]))[0] == 2

