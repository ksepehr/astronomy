# SPDX-FileCopyrightText: 2026 Sepehr Karimi
# SPDX-License-Identifier: MIT

"""Plot the two absolute tests. Optionally export a compact three-test event file."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from verify import HERE, TABLES, read, windows


def rows():
    """Single-purpose export. Primary timings in each original forecast frame."""
    for r in read("first", TABLES):
        yield (
            8,
            r["sector"],
            r["n"],
            r["window"],
            r["offset_s"],
            r["se_s"],
            r["model_s"],
            r["delay_s"],
            "",
        )
    for n, ref, rival in [(28, "base_rgb_m000", "light"), (4, "direct", "gaia")]:
        p, pred = windows(n)
        for r, m in zip(p, pred, strict=True):
            yield (
                n,
                r["sector"],
                r["n"],
                r["window"],
                r["offset_s"],
                r["se_s"],
                m[ref],
                m[rival],
                m["ellipse"] if n == 4 else "",
            )


def export(out):
    with out.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "batch",
                "sector",
                "cycle",
                "window_tdb",
                "observed_s",
                "error_s",
                "dynamics_s",
                "delay_s",
                "free_s",
            ]
        )
        w.writerows(rows())


def figure():
    ink, dim, hair = "#142e40", "#425e6b", "#d9e2e6"
    blue, rust, plum = "#006286", "#b74910", "#72469a"
    fig = plt.figure(figsize=(7.1, 7.25), dpi=165, facecolor="white")
    fig.text(
        0.046,
        0.952,
        "TIC 259237597     /     TESS PRIMARY ECLIPSES",
        fontsize=10.4,
        weight="bold",
        color=blue,
    )
    fig.text(0.043, 0.892, "How close were the forecasts?", fontsize=20.7, color=ink, weight="bold")
    fig.text(
        0.046,
        0.851,
        "Each curve counts the eclipses predicted within a given error.",
        fontsize=11,
        color=dim,
    )
    for n, y, title, controls in [
        (
            28,
            0.516,
            "28 sectors  ·  258 eclipses",
            [
                ("base_rgb_m000", "Three bodies", blue, "-"),
                ("light", "Fixed Gaia delay", rust, "-."),
            ],
        ),
        (
            4,
            0.134,
            "4 later sectors  ·  33 eclipses",
            [
                ("direct", "Three bodies", blue, "-"),
                ("gaia", "Gaia-constrained delay", rust, "-."),
                ("ellipse", "Free delay", plum, (0, (3, 2))),
            ],
        ),
    ]:
        p, a = windows(n)
        ax = fig.add_axes([0.123, y, 0.815, 0.227])
        fig.text(0.046, y + 0.266, title, fontsize=13.4, weight="bold", color=ink)
        ax.set(
            xlim=(0, 500),
            ylim=(0, 1.025),
            yticks=[0, 0.25, 0.5, 0.75, 1],
            xticks=np.arange(0, 501, 100),
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color(dim)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="both", colors=dim, labelsize=9.8, length=2.2, pad=4)
        ax.axhline(0.5, color=dim, linestyle=(0, (2, 3)), lw=1)
        ax.grid(axis="y", color=hair, lw=0.6)
        ax.set_axisbelow(True)
        ax.text(
            0.987,
            0.406,
            "Median absolute error",
            transform=ax.transAxes,
            color=dim,
            ha="right",
            fontsize=9,
        )
        for i, (col, name, colour, ls) in enumerate(controls):
            e = np.sort(np.abs(p["offset_s"] - a[col]))
            median = np.median(e)
            ax.step(
                np.r_[0, e, max(510, e[-1])],
                np.r_[0, np.arange(1, len(e) + 1) / len(e), 1.0],
                where="post",
                color=colour,
                lw=1.9,
                ls=ls,
            )
            yt = 0.312 - 0.113 * i
            ax.plot([0.50, 0.568], [yt, yt], transform=ax.transAxes, color=colour, lw=2.1, ls=ls)
            ax.text(
                0.585,
                yt,
                name,
                transform=ax.transAxes,
                color=ink,
                ha="left",
                va="center",
                fontsize=9.2,
            )
            ax.text(
                0.987,
                yt,
                f"{median:.1f} s",
                transform=ax.transAxes,
                color=colour,
                ha="right",
                va="center",
                weight="bold",
                fontsize=9.6,
            )
    fig.text(0.53, 0.065, "Absolute timing error (seconds)", fontsize=11, color=ink, ha="center")
    fig.text(
        0.046,
        0.015,
        "Sepehr Karimi    ·    NASA TESS / STScI / MAST    ·    ESA / Gaia / DPAC    ·    CC BY 4.0",
        fontsize=8.7,
        color=dim,
    )
    fig.savefig(HERE / "figures" / "timing.png", metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events", type=Path, help="Also write a compact event CSV here")
    args = p.parse_args()
    if args.events:
        export(args.events)
    figure()
