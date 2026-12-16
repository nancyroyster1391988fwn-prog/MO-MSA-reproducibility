from itertools import product
from math import comb

from cardinality_audit import probabilities, verify


def test_all_parent_sizes():
    assert verify() == 1520


def test_nested_parent_only_copies_smaller_set():
    small, large = {1}, {1, 2}
    assert probabilities(small, large, [small]) == (0.5, 0.5, 0, 0)


def test_exhaustive_masks_and_archived_children():
    x, y = {1, 2}, {2, 3, 4, 5}
    layer = [x, {2, 3}, {8, 9}]
    different = sorted(x ^ y)
    children = [(x & y) | {i for i, keep in zip(different, mask) if keep}
                for mask in product([0, 1], repeat=len(different))]
    low = [z for z in children if len(z) == len(x)]
    new = [z for z in low if z not in layer]
    assert probabilities(x, y, layer) == (
        len(low)/len(children), 1/3, len(new)/len(children), len(new)/len(low)/3)


def test_paper_example():
    x, y = set(range(4)), set(range(2, 12))
    assert probabilities(x, y, [x])[:2] == (comb(10, 2)/1024, 1/7)
