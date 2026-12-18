"""Replay R1/E1 in an empty directory and compare every stored array and count."""
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime
from tempfile import TemporaryDirectory
import numpy as np

HERE = Path(__file__).resolve().parent
def write(s):
    print(s,flush=True)

def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return [{k:v for k,v in r.items() if k not in
                 ("elapsed_sec","forward_s","support_s","total_s","input_sha256","assignments_sha256")}
                 for r in csv.DictReader(f)]
def main():
    if not __debug__:
        raise RuntimeError("Please enable assertions")
    write("Replay starts "+datetime.now().astimezone().isoformat())
    with TemporaryDirectory(prefix="seedgnn_replay_") as tmp:
        base=Path(tmp)
        pub=Path("01_选题依据/SeedGNN_作者材料_721fb7b")
        shutil.copytree(HERE.parent/pub,base/pub)
        for tag,out in [("R1","results"),("E1","outputs")]:
            src=HERE/tag
            repl=base/HERE.name/tag
            repl.mkdir(parents=True)
            for f in src.iterdir():
                if f.suffix in (".py",".json",".md"):
                    shutil.copy2(f,repl/f.name)
            for action in ("run","verify"):
                script=action+"_"+tag.lower()+".py"
                write(f"{tag} {script} SHA256 "+hashlib.sha256((repl/script).read_bytes()).hexdigest())
                subprocess.run([sys.executable,"-I","-B","-u",script],cwd=repl,check=True)
            original,copy=src/out,repl/out
            a,b=rows(original/"per_pair.csv"),rows(copy/"per_pair.csv")
            assert a==b, "Non-timing records differ"
            paths=lambda d:sorted(p.relative_to(d) for p in d.rglob("*.npz"))
            ff=paths(original)
            assert ff==paths(copy) and len(ff)==(220 if tag=="R1" else 20)
            count=0
            for name in ff:
                with np.load(original/name,allow_pickle=False) as x, np.load(copy/name,allow_pickle=False) as y:
                    assert sorted(x.files)==sorted(y.files)
                    for k in x.files:
                        assert x[k].dtype==y[k].dtype and np.array_equal(x[k],y[k]),(name,k)
                        count+=1
            write(f"PASS {tag}: all {count} arrays in {len(ff)} files match, all {len(a)} non-timing records match (hash columns excluded).")
    write("Replay ends "+datetime.now().astimezone().isoformat())

if __name__=="__main__":
    main()
