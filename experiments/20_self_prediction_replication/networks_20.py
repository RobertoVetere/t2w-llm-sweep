"""Experiment 20: the replication corpus. Final networks of experiments 11 (Claude Opus 5.5 and Sonnet 5.5) and 12
(Qwen3.8-27B), anonymised as net_01.. (seed 20). Their notes are all their REASONING_iter*.md up to the final iteration."""
import os, re, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
E11, E12 = os.path.join(HERE, "..", "11_generality"), os.path.join(HERE, "..", "12_other_vendor")
sys.path[:0] = [E11, os.path.join(HERE, "..", "06_automated_loop")]
import harness11 as H11                                               # noqa: E402


def _all():
    L = []
    for root in (os.path.join(E11, "runs"), os.path.join(E12, "runs")):
        for d in sorted(os.listdir(root)):
            m = re.match(r"(IR|OR|B)_(opus|sonnet|qwen)_s(\d+)$", d)
            if not m: continue
            p = H11.final_net_path(m[1], m[2], int(m[3]), root)
            if p: L.append((m[1], m[2], p))
    return L


def networks():
    """{net_id: (task, author_llm, path to final iterK.py)}"""
    L = _all(); order = np.random.default_rng(20).permutation(len(L))
    return {f"net_{i + 1:02d}": L[j] for i, j in enumerate(order)}


def notes(path):
    d = os.path.dirname(path); k = int(re.search(r"iter(\d+)\.py$", path)[1])
    parts = [open(os.path.join(d, f"REASONING_iter{i}.md")).read() for i in range(1, k + 1)
             if os.path.exists(os.path.join(d, f"REASONING_iter{i}.md"))]
    return "\n\n---\n\n".join(parts)


def shuffled():
    ids = sorted(networks()); rng = np.random.default_rng(2020)
    while True:
        p = rng.permutation(len(ids))
        if all(p[i] != i for i in range(len(ids))):
            return {ids[i]: ids[p[i]] for i in range(len(ids))}


if __name__ == "__main__":
    from collections import Counter
    n = networks(); print(len(n), Counter((t, l) for t, l, _ in n.values()))
    print(min(len(notes(p)) for _, _, p in n.values()), "min chars of notes")
