"""Read-only audit of existing R1 results. No graphs are drawn, no model is called."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, pstdev

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix


HERE = Path(__file__).resolve().parent
N = 500
NODES = np.arange(N)
METHODS = ("seedgnn", "hop2")
# Independent transcription from author README 42-48 (percent, not proportions).
REFERENCE = {
    "seedgnn": [0.3, 15.1, 47.4, 82.8, 96.0, 96.6, 97.0, 97.6, 97.6, 97.6, 97.6],
    "hop2": [0.2, 2.4, 18.0, 57.9, 81.1, 92.1, 95.8, 96.4, 96.4, 96.7, 97.0],
}


def check(ok, context):
    if not ok:
        raise ValueError(context)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def same(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-11)


def two_step(a, key):
    check(a.shape == (N, N) and a.dtype == np.uint8, key + " adjacency format")
    check((a <= 1).all() and np.array_equal(a, a.T) and not np.any(a.diagonal()),
          key + " invalid graph")
    d = csr_matrix(a, dtype=np.int64)
    d2 = (d @ d).toarray() > 0
    d2[a == 1] = False
    np.fill_diagonal(d2, False)
    return csr_matrix(d2, dtype=np.int64)


def audit_pair(folder, key, pct, rep, table):
    group = folder / key
    inputs = group / "inputs.npz"
    outputs = group / "assignments.npz"
    with np.load(inputs, allow_pickle=False) as data:
        x, y = data["A1"], data["A2"]
        truth, src, dst = data["truth"], data["seed_src"], data["seed_dst"]
    count = 5 * pct
    check(np.array_equal(np.sort(truth), NODES), key + " truth")
    check(all(v.shape == (count,) and np.unique(v).size == count and
              np.all((v >= 0) & (v < N)) for v in (src, dst)), key + " seed coverage")
    check(np.array_equal(truth[src], dst), key + " seed mismatch")
    mask = np.zeros(N, dtype=bool)
    mask[src] = True
    left, right = two_step(x, key), two_step(y, key)
    recomputed = {}
    with np.load(outputs, allow_pickle=False) as data:
        for method in METHODS:
            row = table[key, method]
            history = data["seedgnn_layers" if method == "seedgnn" else "hop2_rounds"]
            pred = data[method]
            check(history.shape == (6 if method == "seedgnn" else 3, N), key + " depth")
            check(np.all(np.sort(history, axis=1) == NODES) and
                  np.array_equal(pred, history[-1]), key + " final permutation")
            if method == "seedgnn":
                check(np.all(history[:, src] == dst), key + " clamp")
            else:
                # Sum witness votes from sparse second-hop neighborhoods, no torch.
                u, v = src, dst
                for num, saved in enumerate(history, 1):
                    votes = (left[:, u] @ right[:, v].T).toarray()
                    u, v = linear_sum_assignment(-votes)
                    check(np.array_equal(saved[u], v), f"{key} invalid 2-hop round {num}")
            check(sha(inputs) == row["input_sha256"] and
                  sha(outputs) == row["assignments_sha256"], key + " digest mismatch")
            matched = truth == pred
            nc = int(matched.sum())
            ns = int(matched[mask].sum())
            no = int(matched[~mask].sum())
            expected = dict(rng_seed=100000 + 100*(pct//2) + rep, repeat=rep,
                            theta=pct/100, theta_pct=pct, n_seeds=count,
                            edges1=int(x.sum())//2, edges2=int(y.sum())//2,
                            correct=nc, seed_correct=ns, other_correct=no,
                            accuracy=nc / N, other_accuracy=no / (N-count))
            for name, value in expected.items():
                check(same(row[name], value), f"{key} {method} {name} != {value}")
            recomputed[method] = expected
    return recomputed


def audit(out):
    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    check(meta["status"] == "complete" and config["stage"] == "R1", "incomplete run")
    for name, value in meta["sha256"].items():
        check(sha(out / name) == value == sha(HERE / name), f"changed file {name}")
    author = HERE.parents[1] / config["author"]["directory"]
    for name, value in config["author"]["sha256"].items():
        check(sha(author / name) == value, f"changed author file {name}")
    data, groups = read_csv(out/"per_pair.csv"), read_csv(out/"summary.csv")
    pairs = {(r["graph_id"], r["method"]): r for r in data}
    bins = {(int(r["theta_pct"]), r["method"]): r for r in groups}
    check(len(data) == len(pairs) == 220 and len(bins) == len(groups) == 22,
          "duplicate or incomplete rows")
    check(len({r["input_sha256"] for r in data}) == 110, "reused inputs")
    check(len(list((out/"pairs").glob("R1_*"))) == 110, "archive count")
    print("Checked code, parameters, author hashes. No model or RNG invoked.")
    print("theta_pct  SeedGNN correct/5000  2-hop correct/5000  paired wins/ties/losses")
    for pct in range(0, 21, 2):
        rows = [audit_pair(out/"pairs", f"R1_{pct:02d}_{rep:02d}", pct, rep, pairs)
                for rep in range(10)]
        totals = []
        for m in METHODS:
            agg = bins[pct, m]
            a = [r[m]["accuracy"] for r in rows]
            b = [r[m]["other_accuracy"] for r in rows]
            ref = REFERENCE[m][pct//2]
            totals.append(sum(r[m]["correct"] for r in rows))
            expected = dict(theta=pct/100, n_pairs=10, mean_accuracy=fmean(a),
                            std_accuracy=pstdev(a), mean_other_accuracy=fmean(b),
                            std_other_accuracy=pstdev(b), reference_pct=ref,
                            diff_pp=fmean(a)*100 - ref)
            for k, v in expected.items():
                check(same(agg[k], v), f"{pct}% {m} {k}: {agg[k]} != {v}")
        diff = [r["seedgnn"]["correct"]-r["hop2"]["correct"] for r in rows]
        print(f"{pct:>9} {totals[0]:>15} {totals[1]:>20} "
              f"{sum(v>0 for v in diff):>15}/{diff.count(0)}/{sum(v<0 for v in diff)}")
    print("PASS: 110 input pairs, 660 saved SeedGNN permutations with seed clamps, "
          "330 independently reconstructed 2-hop permutations, 220 result rows, 22 groups.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results", help="Existing R1 result directory")
    audit(HERE / parser.parse_args().output)
