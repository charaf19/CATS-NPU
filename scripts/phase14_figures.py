"""Create vector figures and editable table fragments from offline analysis."""

import csv
import os
from pathlib import Path
import sys
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scripts.phase14_common import BASE, VERSIONS, NAMES, read

os.environ["SOURCE_DATE_EPOCH"] = "1797686921"
mpl.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "phase14",
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
labels = ["FP16", "Promotion", "TopK only", "Reshape only", "Combined", "INT32"]
captions = [
    "Observed environment and compiled-model properties by package release.",
    "Overlapping failure counts per panel. The failures column counts distinct failing inputs.",
    "Paired input transitions by endpoint. The reference outcome is first.",
    "Cross-tile subset. Hits and omissions are summed across six calls per setting.",
    "Adjacent row failures by input region. The all row includes every region.",
    "Failure-set overlap and bitwise changes. Empty unions have undefined Jaccard similarity.",
    "Execution accounting per release and configuration. Compilation counts refer to distinct signatures per session.",
    "Checked SIFT panel latency by release.",
]


def table(rows, j, folder):
    name = f"P14-{j}"
    with (folder / (name + ".csv")).open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def cell(x):
        if x is None:
            return "--"
        if isinstance(x, float):
            return f"{x:.4f}"
        return str(x).replace("_", r"\_")

    with (folder / (name + ".tex")).open("x", encoding="utf8", newline="\n") as f:
        # Each block fits on a separate landscape or full-width page.
        for i in range(0, len(rows), 24):
            title = captions[j - 1] + (f" Block {i // 24 + 1}." if len(rows) > 24 else "")
            print(
                r"\begin{table*}[p]\centering\small",
                r"\caption{" + title + r"}",
                r"\label{tab:p14-" + str(j) + "-" + str(i // 24 + 1) + "}",
                r"\resizebox{\textwidth}{!}{\begin{tabular}{l" + "r" * (len(rows[0]) - 1) + "}",
                r"\toprule",
                sep="\n",
                file=f,
            )
            print(" & ".join(map(cell, rows[0])), r"\\ \midrule", file=f)
            for r in rows[i : i + 24]:
                print(" & ".join(map(cell, r.values())), r"\\", file=f)
            print(r"\bottomrule\end{tabular}}", r"\end{table*}", sep="\n", file=f)


def render(out):
    out.mkdir(parents=True)
    data = {j: read(BASE / f"analysis/P14-{j}.json") for j in range(1, 8)}
    for j, rows in data.items():
        table(rows, j, out)

    def emit(fig, j):
        for ext in ("svg", "pdf", "png"):
            fig.savefig(out / f"P14-{j}.{ext}", dpi=175, bbox_inches="tight", pad_inches=0.09)
        plt.close(fig)

    def axes():
        fig, axs = plt.subplots(1, 3, figsize=(10, 2.8), layout="constrained")
        for ax, v in zip(axs, VERSIONS, strict=True):
            ax.set_title(v, weight="bold", fontsize=10, pad=9)
        return fig, axs

    def grid(ax, m, lab, columns, maxval, fs=9):
        arr = np.array(m, dtype=float)
        cmap = mpl.colormaps["Blues"].copy()
        cmap.set_bad("#e9c994")
        ax.imshow(arr, aspect="auto", vmin=0, vmax=maxval, cmap=cmap)
        for (i, j), x in np.ndenumerate(arr):
            ax.text(
                j,
                i,
                "NA" if np.isnan(x) else f"{x:.0f}",
                ha="center",
                va="center",
                color="white" if x > maxval * 0.59 else "#122338",
                fontsize=fs,
            )
        ax.set_yticks(range(len(lab)), lab if ax is axs[0] else [])
        ax.set_xticks(range(len(columns)), columns, fontsize=8)

    fig, axs = axes()
    for ax, v in zip(axs, VERSIONS, strict=True):
        rows = [r for r in data[2] if r["version"] == v]
        grid(
            ax,
            [
                [
                    r[f] if r["calls"] == 324 else None
                    for f in ["membership", "values", "stable", "complete"]
                ]
                for r in rows
            ],
            labels,
            ["Member", "Value", "Stable", "Any"],
            324,
        )
    fig.supxlabel("Failures per 324 NPU calls  ·  diagnostics overlap", fontsize=9)
    emit(fig, 1)

    fig, axs = axes()
    for ax, v in zip(axs, VERSIONS, strict=True):
        m = [
            [
                r["complete"] if r["calls"] == 6 else None
                for r in data[4]
                if r["version"] == v and r["config"] == n
            ]
            for n in NAMES
        ]
        grid(ax, m, labels, ["1", "10", "100"] * 3, 6)
        for j in (2.5, 5.5):
            ax.axvline(j, color="white", lw=2)
        for j, w in enumerate((128, 256, 512)):
            ax.text((j + 0.5) / 3, -0.17, f"W = {w}", ha="center", transform=ax.transAxes, fontsize=8)
    fig.supxlabel("Complete failures per six calls  ·  columns give K within width W", fontsize=9)
    emit(fig, 2)

    calls = read(BASE / "analysis/calls.json")
    fig, axs = axes()
    for ax, v in zip(axs, VERSIONS, strict=True):
        m = [list(range(128, 138))]
        for n in NAMES:
            matches = [
                r["ids"]
                for r in calls
                if r["version"] == v
                and r["config"] == n
                and r["id"] == "cross_tile_boundary_W128_K10"
                and "ids" in r
            ]
            m.append(
                matches[0]
                if len(matches) == 6 and all(x == matches[0] for x in matches)
                else [None] * 10
            )
        z = np.array(m, dtype=float)
        ax.imshow(
            np.where(np.isnan(z), 2, z != z[0]),
            aspect="auto",
            cmap=ListedColormap(["#deedf3", "#f3b973", "#bbb"]),
            vmin=0,
            vmax=2,
        )
        for (i, j), x in np.ndenumerate(z):
            ax.text(j, i, "NA" if np.isnan(x) else f"{x:.0f}", ha="center", va="center", fontsize=7)
        ax.set_yticks(range(7), ["Expected", *labels] if ax is axs[0] else [])
        ax.set_xticks(range(10), range(1, 11), fontsize=8)
        ax.axhline(0.5, color="white", lw=2)
    fig.supxlabel(
        "Output position  ·  each cell shows the ID across six calls  ·  orange marks disagreement",
        fontsize=9,
    )
    emit(fig, 3)

    fig, axs = axes()
    for ax, v in zip(axs, VERSIONS, strict=True):
        rows = [r for r in data[5] if r["version"] == v and r["region"] != "all"]
        m = np.array([r["complete"] for r in rows], dtype=float).reshape(4, 6).T
        sizes = np.array([r["rows"] for r in rows[:6]])
        ax.imshow(m / sizes[:, None], aspect="auto", cmap="Blues", vmin=0, vmax=1)
        for (i, j), x in np.ndenumerate(m):
            ax.text(
                j,
                i,
                "NA" if np.isnan(x) else f"{x:.0f}",
                ha="center",
                va="center",
                color="white" if x > sizes[i] * 0.59 else "#122338",
                fontsize=8,
            )
        ax.set_yticks(
            range(6),
            [
                f"{a} ({b:,})"
                for a, b in zip(
                    [
                        "Negative",
                        "Positive",
                        "−normal edge",
                        "+normal edge",
                        "Signed zero",
                        "Other normal",
                    ],
                    sizes,
                    strict=True,
                )
            ]
            if ax is axs[0]
            else [],
        )
        ax.set_xticks(range(4), ["D", "P", "D + T", "P + T"])
    fig.supxlabel(
        "Complete failures  ·  shading gives fraction within region  ·  D direct, P promoted, T TopK preservation",
        fontsize=9,
    )
    emit(fig, 4)


if __name__ == "__main__":
    render(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "figures")
