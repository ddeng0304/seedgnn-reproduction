"""Download the five pinned upstream files, or validate and import an offline copy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import ssl
import urllib.request

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "05_正式实验/R1/config.json").read_text(encoding="utf-8"))["author"]
COMMIT = "721fb7b413a13d53ecbdf113d121fa5ef63f606b"
FOLDER = Path("01_选题依据/SeedGNN_作者材料_721fb7b")
PAPER = Path("01_选题依据/SeedGNN_ICML2023_原文.pdf")


def get_sources(paper):
    if CFG["commit"] != COMMIT or CFG["directory"] != FOLDER.as_posix():
        raise ValueError("The configured version does not match the course experiment.")
    for name, digest in CFG["sha256"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(name)
        yield FOLDER / name, f"https://raw.githubusercontent.com/Leron33/SeedGNN/{COMMIT}/{name}", digest
    if paper:
        yield PAPER, "https://proceedings.mlr.press/v202/yu23h/yu23h.pdf", (
            "e019771b2e0097bc614b979eb4c49ae7dc48edafe13b15d22ca3786ee35f3395")


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--from-dir", type=Path, help="offline evidence folder containing 01_选题依据")
    cmd.add_argument("--paper", action="store_true", help="also obtain the paper for reading Fig. 6(a)")
    args = cmd.parse_args()
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        pass
    else:
        context.load_verify_locations(cafile=certifi.where())
    for rel, url, digest in get_sources(args.paper):
        target = ROOT / rel
        if not target.resolve().is_relative_to(ROOT):
            raise ValueError("Source path leaves repository")
        if target.exists():
            data = target.read_bytes()
        elif args.from_dir is not None:
            data = (args.from_dir / rel).read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=45, context=context) as response:
                data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {rel}. No file was overwritten.")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                output.write(data)
        print("SHA-256 OK", rel)


if __name__ == "__main__":
    main()
