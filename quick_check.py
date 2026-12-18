"""Offline check of primary estimates from integer counts. Python 3.9+, no packages."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent / "05_正式实验"
R = BASE / "R1" / "results"
E = BASE / "E1" / "outputs"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, key, expected):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    idx = {tuple(r[k] for k in key.split()): r for r in rows}
    check(len(rows) == len(idx) == expected, str(path))
    return idx


def compare(got, expected, description):
    check(abs(got - float(expected)) < 1e-8, f"{description}: {got} != {expected}")


def digests():
    count = 0
    for tag in ("R1", "E1", "D3", "D5"):
        folder = BASE / tag
        for row in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            expected, relative = row.split("  ", 1)
            file = folder / relative
            check(hashlib.sha256(file.read_bytes()).hexdigest() == expected, str(file))
            count += 1
    print(f"PASS  SHA-256 verified for {count} files")


def reproduction():
    data = read(R / "per_pair.csv", "theta_pct method repeat", 220)
    summary = read(R / "summary.csv", "theta_pct method", 22)
    for method in ("seedgnn", "hop2"):
        gaps = []
        for level in range(0, 21, 2):
            key = str(level), method
            correct = sum(int(data[key + (str(i),)]["correct"]) for i in range(10))
            pct = 100 * correct / (10 * 500)
            ref = float(summary[key]["reference_pct"])
            compare(pct / 100, summary[key]["mean_accuracy"], key)
            compare(pct - ref, summary[key]["diff_pp"], key)
            gaps.append(abs(pct - ref))
            if level == 6:
                print(f"R1    {method}, 6% seeds: {pct:.2f}% vs README {ref:.2f}%")
        print(f"PASS  R1 {method}, 11 levels, mean absolute gap {mean(gaps):.2f} pp")


def robustness():
    data = read(E / "per_pair.csv", "graph_id condition error_pct method", 900)
    summary = read(E / "summary.csv", "condition error_pct method", 45)
    by_graph = read(E / "primary_per_graph.csv", "graph_id", 20)
    primary = json.loads((E / "primary.json").read_text(encoding="utf-8"))
    scores = {}
    for key, row in summary.items():
        values = [int(data[(str(i),) + key]["correct"]) * 100 / 500 for i in range(20)]
        compare(mean(values), row["accuracy_pct"], key)
        scores[key] = values

    # Average the two noise types within the SAME graph before comparing graphs.
    def paired(method, graph):
        return mean(scores[c, "20", method][graph] for c in ("cycle", "external"))

    main = [paired("select", i) - paired("k6", i) for i in range(20)]
    second = [paired("select", i) - paired("k2", i) for i in range(20)]
    for i, diff in enumerate(main):
        compare(diff, by_graph[str(i),]["select_avg_diff_pp"], i)
    info = primary["primary_select_minus_k6"]
    compare(mean(main), info["diff_pp"], "primary")
    compare(mean(second), primary["secondary_select_minus_control"]["k2"]["diff_pp"], "k2")
    wins = sum(v > 1e-8 for v in main)
    losses = sum(v < -1e-8 for v in main)
    check((wins, losses) == (info["wins"], info["losses"]), "pair signs")
    for method in ("k6", "k2", "select"):
        print(f"E1    {method}, 20% wrong: {mean(paired(method, i) for i in range(20)):.3f}%")
    clean = mean(scores["clean", "0", "select"]) - mean(scores["clean", "0", "k6"])
    print(f"PASS  E1 select - k6: {mean(main):+.3f} pp ({wins} wins, {losses} losses)")
    print(f"PASS  E1 select - k2: {mean(second):+.3f} pp; clean select - k6: {clean:+.3f} pp")


if __name__ == "__main__":
    digests()
    reproduction()
    robustness()
