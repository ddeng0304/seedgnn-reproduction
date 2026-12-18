"""Read the two Fig. 6(a) curves from the pinned PMLR PDF, separately from R1."""
import csv
import hashlib
from pathlib import Path

from pypdf import PdfReader


HERE = Path(__file__).resolve().parent
SOURCES = HERE.parents[1] / "01_选题依据"
PDF = SOURCES / "SeedGNN_ICML2023_原文.pdf"
README = SOURCES / "SeedGNN_作者材料_721fb7b" / "README.md"
OUTPUT = HERE / "figure6a_vs_readme.csv"
# Visual identification from the legend on p. 8 (/Im7). RGB is the PDF stroke color.
CURVES = (
    ("SeedGNN", "0.12207 0.467041 0.705078 RG", 46, "SeedGNN"),
    ("2-hop", "0.839844 0.153076 0.156982 RG", 48, "2-hop (_T=3_)"),
)


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify_file(path, expected):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
          f"File differs from the reviewed version: {path.name}")


def table_row(lines, n, label):
    fields = [cell.strip() for cell in lines[n - 1].strip().strip("|").split("|")]
    check(fields[0] == label and len(fields) == 12, f"Unexpected README line {n}")
    return [float(v.rstrip("%")) for v in fields[1:]]


def extract_path(lines, color):
    # In this PDF each line series is a move-to, ten line-to vertices and a stroke.
    start = [i + 1 for i, s in enumerate(lines) if s == color]
    check(len(start) == 1, f"Duplicate or missing curve {color}")
    pos = start[0]
    points = [s.split() for s in lines[pos:pos + 11]]
    check([p[-1] for p in points] == ["m"] + ["l"] * 10 and lines[pos + 11] == "S",
          f"Unexpected PDF polyline {color}")
    return pos + 1, [(float(x), float(y)) for x, y, _ in points]


def main():
    verify_file(PDF, "e019771b2e0097bc614b979eb4c49ae7dc48edafe13b15d22ca3786ee35f3395")
    verify_file(README, "de6d07d46b6945943300d96985f438df47e9ce73918bb561034ed3e44c84b1f1")
    doc = PdfReader(PDF)
    objects = doc.pages[7]["/Resources"]["/XObject"]
    plot = objects["/Im5"].get_data().decode("latin1").splitlines()
    legend = objects["/Im7"].get_data().decode("latin1").splitlines()
    # The white plot rectangle has its origin at theta=0 and accuracy=0.
    # Its width spans 0..20% seeds and its height spans 0..100% accuracy.
    rect = "542.895 458.469 2511 1630.8 re"
    check(rect in plot and "542.895 2089.27 m" in plot, "Plot bounds changed")
    left, bottom, width, height = map(float, rect.split()[:4])
    readme = README.read_text(encoding="utf-8").splitlines()
    grid = table_row(readme, 44, "Fraction of Seeds")
    check(grid == list(range(0, 21, 2)), "Unexpected README grid")
    rows = []
    for name, color, line_no, label in CURVES:
        check(color in legend, f"Missing legend color {name}")
        start, vertices = extract_path(plot, color)
        refs = table_row(readme, line_no, label)
        for i, (x, y) in enumerate(vertices):
            theta = 20 * (x - left) / width
            pct = 100 * (y - bottom) / height
            check(abs(theta - grid[i]) < 0.001 and 0 <= pct <= 100, "Off-grid point")
            delta = round(pct - refs[i], 2) or 0.0
            rows.append([name, int(grid[i]), start + i, x, y, f"{pct:.2f}",
                         line_no, refs[i], f"{delta:.2f}"])
    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["method", "theta_pct", "Im5_line", "x", "y", "figure_approx_pct",
                         "readme_line", "readme_pct", "figure_minus_readme_pp"])
        writer.writerows(rows)
    print(f"{len(rows)} points written to {OUTPUT.name}")
    for row in rows:
        if abs(float(row[-1])) >= 0.5:
            print(f"{row[0]} theta={row[1]}%  figure~{row[5]}%  README={row[7]}%  "
                  f"delta={row[8]} pp")


if __name__ == "__main__":
    main()
