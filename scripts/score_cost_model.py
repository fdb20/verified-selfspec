"""Fit the cost model per GPU and score it on the held-out configurations.

    python scripts/score_cost_model.py [--figure predicted.tex]

Reads results/cost_model/references.csv (full-KV runs) and cells.csv (speculative runs,
with their measured speedups and a calibration flag), prints each GPU's constants and how
many held-out predictions land within 15% of the measurement, and can write the
predicted-against-measured figure of the report as a pgfplots file.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from lckv.speedup_model import fit

DATA = Path(__file__).resolve().parents[1] / "results/cost_model"
INTS = {"context", "batch", "gamma", "budget", "rounds", "full_rounds", "calibration", "allocation"}
FLOATS = {
    "full_ms",
    "full_host_ms",
    "draft_ms",
    "verify_ms",
    "host_ms",
    "measured_ratio",
    "predicted_ratio_archive",
}
STYLE = {
    "L4": ("square*", "217;154;0"),
    "L40S": ("*", "53;99;176"),
    "A100-80GB": ("diamond*", "27;175;122"),
    "H100": ("triangle*", "214;69;69"),
}


def load(name):
    with open(DATA / name, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in row.keys() & INTS:
            row[key] = int(row[key])
        for key in row.keys() & FLOATS:
            row[key] = float(row[key])
    return rows


def figure(cells):
    lines = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[width=\columnwidth, height=0.82\columnwidth, xmin=0.4, xmax=1.5,"
        r" ymin=0.4, ymax=1.5, xlabel={predicted decode speedup},"
        r" ylabel={measured decode speedup}, xmajorgrids, ymajorgrids,"
        r" legend pos=north west, legend cell align=left]",
        r"\addplot[gray, domain=0.4:1.5, forget plot] {x};",
        r"\addplot[gray, dashed, domain=0.4:1.3043, forget plot] {1.15*x};",
        r"\addplot[gray, dashed, domain=0.4706:1.5, forget plot] {0.85*x};",
    ]
    held = [c for c in cells if not c["calibration"]]
    for gpu, (mark, rgb) in STYLE.items():
        points = [c for c in held if c["gpu"] == gpu]
        coords = " ".join(f"({c['predicted']:.3f},{c['measured_ratio']:.3f})" for c in points)
        lines.append(
            rf"\addplot[only marks, mark={mark}, mark size=1.6pt,"
            rf" color={{rgb,255:red,{rgb.split(';')[0]};green,{rgb.split(';')[1]};"
            rf"blue,{rgb.split(';')[2]}}}] coordinates {{{coords}}};"
        )
        lines.append(rf"\addlegendentry{{{gpu} ({len(points)})}}")
    coords = " ".join(
        f"({c['predicted']:.3f},{c['measured_ratio']:.3f})" for c in cells if c["calibration"]
    )
    lines += [
        rf"\addplot[only marks, mark=o, mark size=1.8pt, color=gray] coordinates {{{coords}}};",
        r"\addlegendentry{calibration}",
        r"\end{axis}",
        r"\end{tikzpicture}",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    references, cells = load("references.csv"), load("cells.csv")
    models = fit(references, cells)
    for gpu, m in models.items():
        print(
            f"{gpu:10s} a {m.a:6.2f} ms  s {m.s * 1e9:.3f} ms/GB  a_d {m.a_d:6.2f} ms"
            f"  q {m.q:.4f}  host {m.h_round:.2f} ms/round"
        )
    for cell in cells:
        cell["predicted"] = models[cell["gpu"]].predicted_speedup(cell)
    held = [c for c in cells if not c["calibration"]]
    within = [c for c in held if abs(c["measured_ratio"] / c["predicted"] - 1) <= 0.15]
    print(f"held out: {len(within)} of {len(held)} within 15% of the measured speedup")
    for c in held:
        if c not in within:
            print(
                f"  miss: {c['gpu']} {c['label']} B{c['batch']} gamma {c['gamma']}"
                f" K {c['budget']}: predicted {c['predicted']:.3f}, measured"
                f" {c['measured_ratio']:.3f}, draft {c['draft_ms']:.1f} ms"
            )
    if args.figure:
        args.figure.write_text(figure(cells))


if __name__ == "__main__":
    main()
