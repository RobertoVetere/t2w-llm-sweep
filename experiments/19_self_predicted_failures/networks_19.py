"""Experiment 19: the 30 networks, anonymised as net_01..net_30 (seed 19), and the shuffled assignment for condition B."""
import os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R16, R18 = os.path.join(HERE, "..", "16_unannounced", "runs"), os.path.join(HERE, "..", "18_no_example_control", "runs")


def _all():
    L = [(16, os.path.join(R16, d)) for d in sorted(os.listdir(R16))] + [(18, os.path.join(R18, d)) for d in sorted(os.listdir(R18))]
    assert len(L) == 30
    return L


def networks():
    """{net_id: (experiment, path to iter1.py)}"""
    L = _all(); order = np.random.default_rng(19).permutation(len(L))
    return {f"net_{i + 1:02d}": (L[j][0], os.path.join(L[j][1], "iter1.py")) for i, j in enumerate(order)}


def task(nid):
    return "inner-race" if networks()[nid][0] == 16 else "ball"


def shuffled():
    """{net_id: net_id whose REASONING it receives in condition B} (a derangement, seed 1919)."""
    ids = sorted(networks()); rng = np.random.default_rng(1919)
    while True:
        p = rng.permutation(len(ids))
        if all(p[i] != i for i in range(len(ids))):
            return {ids[i]: ids[p[i]] for i in range(len(ids))}
