"""只读核验本次归档。按协议从逐图计数重建统计，不导入实验和汇总程序。"""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
R, E = ROOT / "R1" / "results", ROOT / "E1" / "outputs"


def check(ok, label):
    if not ok:
        raise ValueError(f"复核失败　{label}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(path, expected):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"{path} SHA-256")


def table(path, keys, n):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, strict=True))
    index = {tuple(row[k] for k in keys.split()): row for row in rows}
    check(len(rows) == len(index) == n, f"{path} 行数或唯一键")
    return index


def compare(row, label, **values):
    for key, want in values.items():
        got = row[key]
        valid = got == "" if want is None else math.isclose(float(got), want, abs_tol=1e-9, rel_tol=0)
        check(valid, f"{label} {key} 存档 {got}，复算 {want}")


cfg, protocol = read(R.parent / "config.json"), read(E.parent / "protocol.json")
run, manifest = read(R / "run.json"), read(E / "manifest.json")
author = ROOT.parent / cfg["author"]["directory"]
check(run["packages"] == manifest["packages"] and run["interpreter"] == manifest["python"],
      "R1 和 E1 的运行版本记录不一致")
check(cfg["author"]["commit"] in protocol["origin"], "作者代码版本不同")
for name, sha in cfg["author"]["sha256"].items():
    fingerprint(author / name, sha)
for name, sha in run["sha256"].items():
    fingerprint(R.parent / name, sha)
    fingerprint(R / name, sha)
for line in (R.parent / "SHA256SUMS").read_text().splitlines():
    sha, name = line.split(maxsplit=1)
    fingerprint(R.parent / name, sha)
fingerprint(E.parent / "protocol.json", manifest["protocol_sha256"])
fingerprint(E.parent / "run_e1.py", manifest["run_script_sha256"])
fingerprint(author / cfg["seedgnn"]["checkpoint"], manifest["weights_sha256"])
# 复核时另行记录的 E1 输入快照，供之后检查归档是否变化。
fingerprint(E / "per_pair.csv", "91e491c95f5b58212c7df358d90f983fd0edb008fcf6e6c9de24cdfc698ee205")
fingerprint(E.parent / "summarize_e1.py", "6fad00ad8f3fc7a88efdb43b388b42c3cf8b8ca2ea55ceb94780dbc9281c9eb7")

dataset = cfg["dataset"]
n, repeats = dataset["n"], dataset["n_pairs_per_level"]
raw = table(R / "per_pair.csv", "theta_pct method repeat", 220)
summary = table(R / "summary.csv", "theta_pct method", 22)
readme = (author / "README.md").read_text().splitlines()
for i, pct in enumerate(dataset["theta_pct"]):
    for method in ("seedgnn", "hop2"):
        key = str(pct), method
        rows = [raw[key + (str(j),)] for j in range(repeats)]
        acc = np.array([int(r["correct"]) for r in rows]) / n
        other = np.array([int(r["other_correct"]) for r in rows]) / (n - n*pct//100)
        ref = float(readme[cfg["author"]["readme_lines"][method]-1].split("|")[i+2])
        compare(summary[key], key, n_pairs=repeats, mean_accuracy=acc.mean(), std_accuracy=acc.std(),
                mean_other_accuracy=other.mean(), std_other_accuracy=other.std(),
                reference_pct=ref, diff_pp=acc.mean()*100-ref)
print("归档指纹、版本记录和 R1 逐图 220 行对应的 22 项汇总一致。")

n, s = protocol["n"], protocol["initial_count"]
g = protocol["graph_ids"][1] + 1
methods = protocol["methods"]
raw = table(E / "per_pair.csv", "condition error_pct method graph_id", 900)
summary = table(E / "summary.csv", "condition error_pct method", 45)
support = table(E / "support.csv", "condition error_pct", 9)
per_graph = table(E / "primary_per_graph.csv", "graph_id", g)
p = read(E / "primary.json")
check(g == 20 and p["bootstrap_unit"] == "one independent graph pair, 20 units", "配对单位")
compare(p, "抽样", bootstrap_seed=protocol["bootstrap_seed"], draws=protocol["bootstrap_draws"])
draws = np.random.default_rng(p["bootstrap_seed"]).choice(g, (p["draws"], g))


def paired(d):
    low, high = np.quantile(d[draws].mean(axis=1), [.025, .975])
    return dict(diff_pp=d.mean(), sd_pp=d.std(ddof=1), ci_low=low, ci_high=high,
                wins=(d > 0).sum(), ties=(d == 0).sum(), losses=(d < 0).sum())


hits, times = {}, {m: [] for m in methods}
for kind, pct in protocol["conditions"]:
    c = kind, str(pct)
    bad = s * pct // 100
    good = s - bad

    def column(m, field):
        return np.array([float(raw[c + (m, str(i))][field]) for i in range(g)])

    supported = column("select", "supported").mean()
    compare(support[c], c, wrong=bad, supported_mean=supported, supported_pct=100*supported/s,
            good_support_pct=column("select", "good_supported").mean()*100/good,
            wrong_support_pct=column("select", "wrong_supported").mean()*100/bad if bad else None)
    for m in methods:
        k = c + (m,)
        total, other, rec, kept = [column(m, f) for f in ("correct", "other_correct", "recovered", "retained")]
        check(np.array_equal(total, other + rec + kept), f"{k} 分项计数")
        hits[k] = total
        ms = (column(m, "forward_s") + column(m, "support_s")) * 1000
        times[m].extend(ms)
        compare(summary[k], k, n_graphs=g, accuracy_pct=total.mean()*100/n,
                accuracy_sd_pct=total.std(ddof=1)*100/n, other_pct=other.mean()*100/(n-s),
                recovered_mean=rec.mean(), recovery_pct=rec.mean()*100/bad if bad else None,
                lost_mean=good-kept.mean(), retention_pct=kept.mean()*100/good,
                outside_change_mean=(other-column("k6", "other_correct")).mean(),
                mean_fixed=column(m, "fixed_after_two").mean(), mean_time_ms=ms.mean(),
                **paired((total-column("k6", "correct"))*100/n))

# 每个图对先在两类错配下合并正确数，再换算百分点。用整数差避免胜平负受舍入影响。
combined = {}
for m in methods:
    ds = {noise: hits[noise, "20", m] - hits[noise, "20", "k6"] for noise in ("cycle", "external")}
    combined[m] = ds["cycle"] + ds["external"]
    for i in range(g):
        row = {f"{kind}_{m}_diff_pp": d[i]*100/n for kind, d in ds.items()}
        row[m+"_avg_diff_pp"] = combined[m][i]*50/n
        compare(per_graph[str(i),], (i, m), **row)
    if m == "select":
        for kind, d in ds.items():
            compare(p["select_minus_k6_by_noise"][kind], kind, **paired(d*100/n))
    compare(p["cost_mean_ms_among_180_conditions"], "用时", **{m: np.mean(times[m])})

print("E1 逐图 900 行、45 项汇总、9 项支持率及 20 个图对差值一致。以下为百分点和配对 95% 区间。")
for m in ("k6", "k2", "random", "k0", "clean"):
    if m == "clean":
        d = (hits["clean", "0", "select"] - hits["clean", "0", "k6"])*100/n
        saved = p["clean_select_minus_k6"]
    else:
        d = (combined["select"] - combined[m])*50/n
        saved = p["primary_select_minus_k6"] if m == "k6" else p["secondary_select_minus_control"][m]
    stats = paired(d)
    compare(saved, m, **stats)
    label = "干净输入下 select − k6" if m == "clean" else f"20% 错配时 select − {m}"
    print(f"{label} {d.mean():+.3f} [{stats['ci_low']:+.3f}, {stats['ci_high']:+.3f}]")
