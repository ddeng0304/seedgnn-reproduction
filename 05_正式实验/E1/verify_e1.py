"""只读复算 E1 存档。只检查已保存的指派及计数，不加载模型或改写结果。"""

import csv
import math
import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


OUT = Path(__file__).resolve().parent / "outputs"
N, S, F, L, G = 500, 40, 10, 6, 20
CONDITIONS = [("clean", 0)] + [
    (kind, pct) for kind in ("cycle", "external") for pct in (10, 20, 30, 40)
]
METHODS = ("k6", "k0", "k2", "random", "select")
HARD_LAYERS = {"k6": 6, "k0": 0, "k2": 2, "random": 2, "select": 2}
COUNTS = ("correct", "other_correct", "recovered", "retained",
          "supported", "wrong_supported", "good_supported")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_table():
    records = {}
    with (OUT / "per_pair.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        names = reader.fieldnames or []
        required = {"graph_id", "condition", "error_pct", "method", *COUNTS}
        check(required <= set(names) and len(set(names)) == len(names), "CSV 表头缺列或重复")
        for r in reader:
            key = (int(r["graph_id"]), r["condition"], int(r["error_pct"]), r["method"])
            check(key not in records, f"重复记录 {key}")
            records[key] = r
    check(len(records) == G * len(CONDITIONS) * len(METHODS), "CSV 应有 900 条方法记录")
    return records


def load_graph(path):
    c, m = len(CONDITIONS), len(METHODS)
    shapes = {
        "A1": (N, N), "A2": (N, N), "truth": (N,), "seed_src": (S,), "fold": (S,),
        "seed_dst": (c, S), "fold_pred": (c, F, N), "support": (c, S),
        "random_keep": (c, S), "pred": (c, m, L, N),
    }
    with np.load(path, allow_pickle=False) as data:
        a = {name: data[name] for name in shapes}
    for name, x in a.items():
        check(x.shape == shapes[name], f"{name} 形状错误 {x.shape}")
        if name in ("A1", "A2"):
            check(x.dtype == np.uint8 and x.max() <= 1 and not x.diagonal().any()
                  and np.array_equal(x, x.T), f"{name} 应为无自环、对称、二值 uint8 矩阵")
        elif name in ("support", "random_keep"):
            check(x.dtype == np.bool_, f"{name} 应为布尔掩码")
        else:
            check(x.dtype.kind in "iu" and x.min() >= 0 and x.max() < N,
                  f"{name} 编号类型或范围错误")
    for name in ("truth", "fold_pred", "pred"):
        valid = np.all(np.sort(a[name], axis=-1) == np.arange(N), axis=-1)
        if not np.all(valid):
            raise ValueError(f"{name} 存在非置换，前置维下标 {np.argwhere(~valid)[0].tolist()}")
    check(np.unique(a["seed_src"]).size == S, "初始种子源点重复")
    check(np.array_equal(np.sort(a["fold"]), np.repeat(np.arange(F), S // F)),
          "留出折必须为 0–9 各 4 对")
    return a


def check_noise(g, destinations, expected):
    # E1-1.0 冻结的随机序列。错位目标直接按源点在序列中的前驱计算。
    rng = np.random.default_rng(300000 + g)
    source_order = rng.permutation(S)
    outside = rng.permutation(np.flatnonzero(~np.isin(np.arange(N), expected)))
    wrong = destinations != expected
    for j, (kind, pct) in enumerate(CONDITIONS):
        label = f"{kind}{pct}"
        dst, errors = destinations[j], wrong[j]
        check(np.unique(dst).size == S, f"{label} 目标不唯一")
        size = S * pct // 100
        selected = source_order[:size]
        check(np.array_equal(np.flatnonzero(errors), np.sort(selected)), f"{label} 错配源点不符")
        if kind == "cycle":
            check(all(dst[pos] == expected[selected[i-1]] for i, pos in enumerate(selected)),
                  f"{label} 循环错位不符")
        elif kind == "external":
            check(np.array_equal(dst[selected], outside[:size]), f"{label} 外部目标不符")
    return wrong


def verify_row(key, record, ok, src, other, err, supported, locks):
    m = int(err.sum())
    recovered = int(ok[src[err]].sum())
    retained = int(ok[src[~err]].sum())
    n_correct = int(ok.sum())
    outside = int(ok[other].sum())
    counts = (n_correct, outside, recovered, retained, supported.sum(),
              supported[err].sum(), supported[~err].sum())
    values = dict(zip(COUNTS, counts))
    values.update(wrong=m, rng_seed=200000 + key[0], fixed_after_two=locks[2].sum())
    for field, count in values.items():
        if field in record:
            check(int(record[field]) == count, f"{key} {field} 表中 {record[field]}，复算 {count}")
    rates = dict(accuracy=n_correct / N, other_accuracy=outside / (N - S),
                 retention_rate=retained / (S - m), recovery_rate=recovered / m if m else None)
    for field, rate in rates.items():
        if field in record:
            value = record[field]
            if rate is None:
                check(value in ("", "NA"), f"{key} 干净档纠正率应为空或 NA")
            else:
                check(math.isclose(float(value), rate, abs_tol=1e-12, rel_tol=0),
                      f"{key} {field} 表中 {value}，复算 {rate}")
    return n_correct


def verify_graph(g, table):
    a = load_graph(OUT / f"graph_{g:02d}.npz")
    truth, src, fold = a["truth"], a["seed_src"], a["fold"]
    other = np.ones(N, dtype=bool)
    other[src] = False
    wrong = check_noise(g, a["seed_dst"], truth[src])
    fold_order = np.random.default_rng(400000 + g).permutation(S)
    check(np.array_equal(fold, fold_order % F), "留出折和冻结随机数不符")
    keep_order = np.random.default_rng(500000 + g).permutation(S)
    delta = {}
    for j, (kind, pct) in enumerate(CONDITIONS):
        dst, err = a["seed_dst"][j], wrong[j]
        fold_match = a["fold_pred"][j][:, src] == dst
        held_out = np.arange(F)[:, None] == fold
        check(fold_match[~held_out].all(), f"{kind}{pct} 留出折之外的种子未固定")
        supported = fold_match[fold, np.arange(S)]
        random_keep = a["random_keep"][j]
        check(np.array_equal(supported, a["support"][j]), f"{kind}{pct} 折外支持掩码不符")
        check(np.array_equal(np.flatnonzero(random_keep), np.sort(keep_order[:supported.sum()])),
              f"{kind}{pct} 随机保留数或位置不符")
        correct = {}
        for index, method in enumerate(METHODS):
            key = (g, kind, pct, method)
            layers = a["pred"][j, index]
            locks = np.zeros((L, S), dtype=bool)
            locks[:HARD_LAYERS[method]] = True
            if method == "random":
                locks[2:] = random_keep
            elif method == "select":
                locks[2:] = supported
            check(np.all((layers[:, src] == dst)[locks]), f"{key} 固定位置被改动")
            if method in ("k2", "random", "select"):
                check(np.array_equal(layers[:2], a["pred"][j, 0, :2]), f"{key} 前两层与 k6 不同")
            ok = layers[-1] == truth
            correct[method] = verify_row(key, table[key], ok, src, other, err, supported, locks)
        if pct == 20:
            delta[kind] = (correct["select"] - correct["k6"]) * 100 / N
    return delta["cycle"], delta["external"]


def main():
    table = read_table()
    paired = []
    for g in range(G):
        try:
            paired.append(verify_graph(g, table))
        except (ValueError, KeyError, OSError, EOFError, BadZipFile) as exc:
            raise ValueError(f"graph_{g:02d} {exc}") from exc
    # 先等权合并同图的两种 20% 污染，再以图对为单位统计。
    differences = np.array(paired)
    per_graph = differences.mean(axis=1)
    cycle, external = differences.mean(axis=0)
    resamples = np.random.default_rng(600000).choice(per_graph, size=(10000, G), replace=True)
    lower, upper = np.percentile(resamples.mean(axis=1), [2.5, 97.5])
    print(f"E1 复核通过，{G} 个图对、{len(table)} 条记录。污染、留出支持、逐层指派及计数一致。")
    print(f"20% 错配的全体准确率差 select − k6（百分点）"
          f" cycle {cycle:+.4f}，external {external:+.4f}，图内等权后均值 {per_graph.mean():+.4f}，"
          f"95% 图对重抽样区间 [{lower:+.4f}, {upper:+.4f}]")


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, BadZipFile, csv.Error, ValueError, KeyError, TypeError, OverflowError) as exc:
        sys.exit(f"E1 复核失败　{exc}")
