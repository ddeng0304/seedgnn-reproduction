"""R1. Evaluate only the published SeedGNN and 2-hop on matched sparse ER pairs."""
import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
import time
import traceback
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


HERE = Path(__file__).resolve().parent
COURSE = HERE.parents[1]
METHODS = ("seedgnn", "hop2")
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
DATA, MODEL = CFG["dataset"], CFG["seedgnn"]
AUTHOR = COURSE / CFG["author"]["directory"]
N = DATA["n"]
NODES = np.arange(N)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now().astimezone().isoformat()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def read_references():
    lines = (AUTHOR / "README.md").read_text(encoding="utf-8").splitlines()
    ref = {}
    for name, line_no in CFG["author"]["readme_lines"].items():
        cells = lines[line_no-1].strip().strip("|").split("|")
        ref[name] = [float(x.strip().rstrip("%")) for x in cells[1:]]
    require(ref["theta_pct"] == DATA["theta_pct"], "unexpected reference grid")
    require(all(len(r) == 11 for r in ref.values()), "incomplete reference rows")
    return ref


def setup():
    for filename, expected in CFG["author"]["sha256"].items():
        require(digest(AUTHOR / filename) == expected, f"source mismatch: {filename}")
    sys.path.insert(0, str(AUTHOR))
    import GMAlgorithms as gm
    import SeedGNN as network
    for module in (gm, network):
        require(Path(module.__file__).resolve().parent == AUTHOR.resolve(), "source path")
    rt = CFG["runtime"]
    torch.set_num_threads(rt["torch_threads"])
    torch.set_num_interop_threads(rt["interop_threads"])
    torch.use_deterministic_algorithms(rt["deterministic"])
    torch.manual_seed(CFG["rng"]["model_init"])
    model = network.SeedGNN(num_layers=MODEL["layers"], hid=MODEL["hid"]).cpu()
    state = torch.load(AUTHOR / MODEL["checkpoint"], map_location="cpu", weights_only=True)
    require(len(state) == 24 and all(v.dtype == torch.float32 and torch.isfinite(v).all()
                                     for v in state.values()), "unexpected weights")
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    model.eval()
    return model, gm


def assignment(scores):
    rows, cols = linear_sum_assignment(-scores.numpy())
    require(np.array_equal(rows, NODES), "unexpected assignment row order")
    return cols


def seedgnn(model, a1, a2, seeds, truth):
    start = time.perf_counter()
    last, scores = model(a1, a2, seeds)
    pred = assignment(last)
    elapsed = time.perf_counter() - start
    require(len(scores) == MODEL["layers"] and torch.equal(last, scores[-1]), "layer count")
    src, dst = seeds
    for y in scores:
        require(y.shape == (N, N) and y.dtype == torch.float32 and
                torch.isfinite(y).all() and y.min() >= 0 and y.max() <= 1, "scores")
        require((y[src, dst] == 1).all() and y[src].count_nonzero() == len(src)
                and y[:, dst].count_nonzero() == len(src), "seed clamp")
    require(int(model.acc(last, [torch.arange(N), truth])) == int((pred == truth.numpy()).sum()),
            "author accuracy check")
    history = np.stack([assignment(y) for y in scores[:-1]] + [pred])
    return history, elapsed


def hop2(gm, a1, a2, seeds):
    start = time.perf_counter()
    # TestER.py lines 57-58, 71-74, including the removal of self and one-hop edges.
    d1, d2 = [(((a @ a > 0).float() - a - torch.eye(N)) > 0).float() for a in (a1, a2)]
    result = seeds
    rounds = []
    for _ in range(CFG["hop2"]["rounds"]):
        result = gm.MultiHop(d1, d2, result)
        require(np.array_equal(result[0].numpy(), NODES), "2-hop row order")
        rounds.append(result[1].numpy().copy())
    return np.stack(rounds), time.perf_counter() - start


def metrics(history, truth, src):
    require(np.all(np.sort(history, axis=1) == NODES), "non-permutation")
    mask = np.zeros(N, dtype=bool)
    mask[src] = True
    ok = history[-1] == truth
    return dict(correct=int(ok.sum()), seed_correct=int(ok[mask].sum()),
                other_correct=int(ok[~mask].sum()), accuracy=float(ok.mean()),
                other_accuracy=float(ok[~mask].mean()))


def run_pair(out, gm, model, level, pct, rep):
    rng = CFG["rng"]
    seed = rng["base"] + level * rng["stride"] + rep
    key = f"R1_{pct:02d}_{rep:02d}"
    folder = out / "pairs" / key
    folder.mkdir()
    torch.manual_seed(seed)
    a1, a2, seeds, truth = gm.SynGraph(N, DATA["parent_p"], DATA["s"], pct / 100,
                                      degreesort=DATA["degreesort"])
    for a in (a1, a2):
        require(a.shape == (N, N) and a.dtype == torch.float32 and torch.equal(a, a.T)
                and not a.diag().any() and ((a == 0) | (a == 1)).all(), "adjacency")
    src, dst = seeds
    require(torch.equal(truth.sort().values, torch.arange(N)), "invalid truth")
    require(src.unique().numel() == dst.unique().numel() == len(src) == len(dst) ==
            N * pct // 100 and torch.equal(truth[src], dst), "invalid initial seeds")
    inputs = folder / "inputs.npz"
    np.savez_compressed(inputs, A1=a1.numpy().astype(np.uint8), A2=a2.numpy().astype(np.uint8),
                        seed_src=src.numpy(), seed_dst=dst.numpy(), truth=truth.numpy())
    with torch.inference_mode():
        net, net_sec = seedgnn(model, a1, a2, seeds, truth)
        base, base_sec = hop2(gm, a1, a2, seeds)
    require(np.all(net[:, src.numpy()] == dst.numpy()), "seed was not preserved")
    assignments = folder / "assignments.npz"
    np.savez_compressed(assignments, seedgnn=net[-1].astype(np.int16), hop2=base[-1].astype(np.int16),
                        seedgnn_layers=net.astype(np.int16), hop2_rounds=base.astype(np.int16))
    common = dict(graph_id=key, rng_seed=seed, theta=pct/100, theta_pct=pct, repeat=rep,
                  n_seeds=len(src), edges1=int(a1.sum()/2), edges2=int(a2.sum()/2),
                  input_sha256=digest(inputs), assignments_sha256=digest(assignments))
    return [dict(**common, method=name, **metrics(history, truth.numpy(), src.numpy()),
                 elapsed_sec=round(sec, 8))
            for name, history, sec in (("seedgnn", net, net_sec), ("hop2", base, base_sec))]


def summarize(all_rows, references):
    for i, pct in enumerate(DATA["theta_pct"]):
        for name in METHODS:
            data = [r for r in all_rows if r["theta_pct"] == pct and r["method"] == name]
            require(len(data) == DATA["n_pairs_per_level"], "group size")
            values = np.array([[r["accuracy"], r["other_accuracy"]] for r in data])
            a, b = values.mean(axis=0)
            sd, other_sd = values.std(axis=0, ddof=CFG["measurement"]["std_ddof"])
            ref = references[name][i]
            yield dict(theta=pct/100, theta_pct=pct, method=name, n_pairs=len(data),
                       mean_accuracy=round(float(a), 12), std_accuracy=round(float(sd), 12),
                       mean_other_accuracy=round(float(b), 12),
                       std_other_accuracy=round(float(other_sd), 12),
                       reference_pct=ref, diff_pp=round(float(a*100-ref), 10))


def run(out, log):
    start = time.perf_counter()
    (out / "pairs").mkdir()
    for name in ["config.json", "protocol.md", "run_r1.py"]:
        shutil.copyfile(HERE / name, out / name)
    meta = dict(stage="R1", started=now(), command=" ".join(
        [".venv/bin/python", "-I", "-B", "-u", "05_正式实验/R1/run_r1.py", *sys.argv[1:]]),
        interpreter=platform.python_version(), platform=platform.platform(),
        packages={k: version(k) for k in ("numpy", "scipy", "torch", "torch-geometric")},
        sha256={name: digest(out / name) for name in ["config.json", "protocol.md", "run_r1.py"]},
        status="running")
    write_json(out / "run.json", meta)
    log(json.dumps(meta, ensure_ascii=False, indent=2))
    model, gm = setup()
    ref = read_references()
    log("SHA-256 verified for all five author files. CPU, published checkpoint, strict=True.")
    log("R1 only. No retraining. No corrupted seeds. Same input per method.")
    records = []
    with (out / "per_pair.csv").open("x", encoding="utf-8", newline="") as f:
        for level, pct in enumerate(DATA["theta_pct"]):
            for rep in range(DATA["n_pairs_per_level"]):
                pair = run_pair(out, gm, model, level, pct, rep)
                if not records:
                    writer = csv.DictWriter(f, fieldnames=list(pair[0]))
                    writer.writeheader()
                writer.writerows(pair)
                f.flush()
                records.extend(pair)
                log(f"{pair[0]['graph_id']} rng={pair[0]['rng_seed']} "
                    f"seedgnn={pair[0]['correct']}/{N} hop2={pair[1]['correct']}/{N}")
    summary = list(summarize(records, ref))
    with (out / "summary.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    require(len({r["input_sha256"] for r in records}) == 110 and len(records) == 220,
            "repeated or missing pairs")
    meta.update(status="complete", finished=now(), elapsed_sec=time.perf_counter()-start,
                graph_pairs=110, method_rows=len(records), summary_rows=len(summary))
    write_json(out / "run.json", meta)
    log(f"Completed {len(records)} method records on 110 pairs in {meta['elapsed_sec']:.2f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results", help="New subdirectory within R1")
    args = parser.parse_args()
    out = (HERE / args.output).resolve()
    require(out.parent == HERE, "output must be a subdirectory of R1")
    out.mkdir(exist_ok=False)
    with (out / "run.log").open("x", encoding="utf-8") as f:
        def log(message):
            print(message, flush=True)
            print(message, file=f, flush=True)
        try:
            run(out, log)
        except BaseException:
            log(traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
