"""Post hoc re-partitioning of E1. The original graphs, noise and weights stay fixed."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
E1 = HERE.parent / "E1"
ORIG = E1 / "outputs"
P = json.loads((HERE / "protocol.json").read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(value, msg):
    if not value:
        raise ValueError(msg)


def now():
    return datetime.now().astimezone().isoformat()


def eval_graph(net, e, rep, g, out):
    with np.load(ORIG / f"graph_{g:02d}.npz", allow_pickle=False) as inp:
        a, b = [torch.from_numpy(inp[x]).float() for x in ("A1", "A2")]
        src = torch.from_numpy(inp["seed_src"]).long()
        indices = [e.CONDS.index(c) for c in P["conditions"]]
        supplied = inp["seed_dst"][indices]
        truth = inp["truth"]
        # Use stored E1 predictions for all fixed baselines and for replicate zero.
        original = inp["pred"][indices][:, [e.METHODS.index(m) for m in P["methods"]]]
        if not rep:
            fold, fold_pred = inp["fold"], inp["fold_pred"][indices]
            support, random_keep = inp["support"][indices], inp["random_keep"][indices]
    offset = (rep - 1) * 100 + g
    fs = (P["fold_base"] + offset) if rep else 400000 + g
    rs = (P["random_base"] + offset) if rep else 500000 + g
    expected = np.random.default_rng(fs).permutation(40) % 10
    order = np.random.default_rng(rs).permutation(40)
    if rep:
        fold = expected
        fold_pred = np.empty((2, 10, 500), dtype=np.int64)
        support = np.empty((2, 40), dtype=bool)
        random_keep = np.empty_like(support)
    else:
        check(np.array_equal(fold, expected), "E1 folding")
    pred = original.copy()
    rows = []
    for i, (kind, pct) in enumerate(P["conditions"]):
        dst = torch.from_numpy(supplied[i]).long()
        if rep:
            fold_pred[i], support[i] = e.held_out(net, a, b, src, dst, fold)
            random_keep[i] = np.argsort(order) < support[i].sum()
            for m, keep in (("select", support[i]), ("random", random_keep[i])):
                _, pred[i, P["methods"].index(m)] = e.staged(
                    net, a, b, src, dst, [np.ones(40, dtype=bool)]*2 + [keep]*4)
        check(np.array_equal(random_keep[i], np.argsort(order) < support[i].sum()), "control count")
        valid = truth[src.numpy()] == supplied[i]
        check(valid.sum() == 32, "expected 32 correct + 8 incorrect")
        for j, m in enumerate(P["methods"]):
            hit = pred[i, j, -1] == truth
            known = hit[src.numpy()]
            rows.append(dict(repeat=rep, graph_id=g, condition=kind, error_pct=pct, method=m,
                             source="E1" if not rep or j < 2 else "D3",
                             fold_seed=fs, random_seed=rs, supported=int(support[i].sum()),
                             correct=int(hit.sum()), accuracy_pct=int(hit.sum())/5,
                             harmed=int((valid & ~known).sum()), recovered=int((~valid & known).sum()),
                             other_correct=int(hit.sum()-known.sum())))
    np.savez_compressed(out / "evidence" / f"r{rep}_g{g:02d}.npz", fold=fold, order=order,
                        fold_pred=fold_pred.astype(np.int16), support=support, random_keep=random_keep,
                        pred=pred.astype(np.int16), supplied=supplied, seed_src=src.numpy(), truth=truth)
    return rows


def run(out, log):
    check(sha(E1/"run_e1.py") == P["E1_run_sha256"] and
          sha(E1/"protocol.json") == P["E1_protocol_sha256"], "E1 source mismatch")
    sys.path.insert(0, str(E1))
    import run_e1 as e
    ck = e.SRC / "model/SeedGNN-model.pth"
    meta = dict(start=now(), command=" ".join([".venv/bin/python -I -B -u 05_正式实验/D3/run_d3.py",
                                               *sys.argv[1:]]), python=platform.python_version(),
                torch=torch.__version__, numpy=np.__version__, scipy=e.version("scipy"),
                run_sha256=sha(Path(__file__)), protocol_sha256=sha(HERE/"protocol.json"),
                weights_sha256=sha(ck), inputs={p.name:sha(p) for p in sorted(ORIG.glob("graph_??.npz"))})
    check(len(meta["inputs"]) == 20, "missing E1 graphs")
    (out/"manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False)+"\n")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    net = e.SeedGNN(6, 4)
    net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True), strict=True)
    net.requires_grad_(False)
    net.eval()
    log("Verified frozen E1, original weights, 20 saved graph pairs. No graph is regenerated.")
    with (out/"per_pair.csv").open("x", newline="", encoding="utf8") as f, torch.inference_mode():
        for rep in [0, *P["new_repeats"]]:
            totals = np.zeros(4, dtype=int)
            for g in range(20):
                rows = eval_graph(net, e, rep, g, out)
                if not rep and not g:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                w.writerows(rows)
                f.flush()
                totals += np.array([r["correct"] for r in rows]).reshape(2, 4).sum(0)
                if g % 5 == 4:
                    log(f"r{rep} finished {g+1}/20")
            pct = totals / 200
            log(f"r{rep} k6 k2 random select (pct) {pct}, select minus controls (pp) {pct[-1]-pct[:3]}")
    log("Completed 800 rows, 20 graph pairs, 5 partitions, 2 noise types, 4 methods.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs")
    out = (HERE / p.parse_args().out).resolve()
    check(out.parent == HERE, "out path")
    out.mkdir(exist_ok=False)
    (out/"evidence").mkdir()
    with (out/"run.log").open("x", encoding="utf8") as stream:
        def log(msg):
            line = now() + " " + msg
            print(line, flush=True)
            print(line, file=stream, flush=True)
        log("D3 started; post hoc analysis only. " + sha(HERE/"protocol.json"))
        try:
            run(out, log)
        except Exception as ex:
            log(repr(ex))
            raise
