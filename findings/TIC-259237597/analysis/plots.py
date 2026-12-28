# SPDX-FileCopyrightText: 2026 Sepehr Karimi
# SPDX-License-Identifier: MIT

"""Regenerate the six article figures locally with NumPy and Matplotlib.

Run from the extracted package. No network, interactive backend or font
downloads. See data/README.md for the numerical inputs.
"""

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator
from verify import HERE, TABLES, check, read, windows

FULL = 174 / 25.4
ONE = 84 / 25.4
INK = "#162634"
BLUE = "#006591"
PALE = "#5a829f"
RUST = "#ad4804"
VIOLET = "#75418c"
GREY = "#63727b"
HAIR = "#bac6cb"
LOOK = {
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.63,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.labelpad": 2.8,
    "text.color": INK,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.titlepad": 5,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "xtick.major.pad": 2.8,
    "ytick.major.pad": 2.8,
    "legend.fontsize": 7.7,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.borderpad": 0.05,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.32,
    "legend.columnspacing": 1.15,
    "lines.linewidth": 1.15,
}


def save(fig, name):
    dst = HERE / "figures"
    dst.mkdir(exist_ok=True)
    fig.canvas.draw()
    # Reject accidentally clipped labels and legends at the final publication width.
    area = fig.get_tightbbox(fig.canvas.get_renderer())
    page = fig.bbox_inches
    if min(area.x0, area.y0, page.x1 - area.x1, page.y1 - area.y1) < -0.005:
        raise ValueError((name, area.bounds, page.bounds))
    fig.savefig(dst / f"{name}.pdf", metadata={"CreationDate": None, "Creator": "Matplotlib"})
    plt.close(fig)


def pair(fig, cell, height=3):
    gs = cell.subgridspec(2, 1, height_ratios=[height, 1], hspace=0.06)
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1], sharex=a)
    a.tick_params(labelbottom=False)
    b.axhline(0, color=GREY, lw=0.65, ls="--", zorder=0)
    b.xaxis.set_minor_locator(AutoMinorLocator(2))
    return a, b


def profiles():
    fig = plt.figure(figsize=(ONE, 3.47))
    gs = fig.add_gridspec(2, 1, left=0.171, right=0.971, top=0.929, bottom=0.126, hspace=0.49)
    data = read("profiles")
    for j, name in enumerate(("(a)  Primary eclipse", "(b)  Secondary eclipse")):
        d = data[data["j"] == j]
        a, b = pair(fig, gs[j], 2.45)
        a.set_title(name, loc="left")
        a.axhline(0, lw=0.55, color=HAIR)
        a.errorbar(
            d["t"], d["obs"], d["err"], fmt="o", color=INK, ms=2.85, mew=0, lw=0.73, zorder=3
        )
        a.plot(d["t"], d["model"], color=RUST, lw=1.45, zorder=2)
        a.set(
            ylabel="Loss (ppt)",
            ylim=((0.73, -0.14) if j else (6.9, -0.89)),
            yticks=(np.arange(4) * 0.2 if j else [0, 2, 4, 6]),
        )
        b.errorbar(
            d["t"],
            d["residual"] * 1000,
            d["err"] * 1000,
            fmt="o",
            color=BLUE,
            ms=2.2,
            lw=0.58,
            mew=0,
        )
        b.set(xticks=np.arange(-3, 4), xlim=(-3.18, 3.18), yticks=[-80, 80], ylim=(-125, 125))
        b.set_ylabel("ppm", labelpad=3)
        if j:
            b.set_xlabel("Time from model conjunction (h)")
    save(fig, "profiles")


def sector_means(batch):
    """Each model and the data use the very same cycles and weights within sector."""
    if batch == 8:
        p = read("first", TABLES)
        m = [p["model_s"], p["delay_s"]]
        wt = 1 / (p["se_s"] ** 2 + 125**2)
    else:
        p, a = windows(batch)
        m = (
            [a["base_rgb_m000"], a["light"]]
            if batch == 28
            else [a["direct"], a["gaia"], a["ellipse"]]
        )
        wt = np.maximum(125.0, p["se_s"]) ** -2
    s = np.unique(p["sector"])
    w = wt * (s[:, None] == p["sector"])
    sd = np.sqrt(1 / w.sum(axis=1) + 45**2)
    avg = w / w.sum(axis=1)[:, None]
    y = avg @ np.column_stack([p["offset_s"], *m])
    if batch == 8:
        x = np.column_stack([np.ones(len(s)), avg @ p["n"]])
        y -= x @ np.linalg.lstsq(x / sd[:, None], y / sd[:, None], rcond=None)[0]
    return s, y.T, sd


def forecasts():
    fig = plt.figure(figsize=(FULL, 5.56))
    g = fig.add_gridspec(
        3,
        2,
        top=0.885,
        bottom=0.084,
        left=0.102,
        right=0.973,
        hspace=0.54,
        wspace=0.315,
        height_ratios=[1, 1.16, 1.12],
    )
    axes = [fig.add_subplot(v) for v in (g[0, :], g[1, :], g[2, 0], g[2, 1])]
    for ax, batch, title, dx in zip(
        axes[:3],
        [8, 28, 4],
        [
            "(a)  Curvature after a fitted epoch and period",
            "(b)  Absolute times within the training span",
            "(c)  Absolute times beyond the training span",
        ],
        [0.103, 0.237, 0.119],
        strict=True,
    ):
        s, y, err = sector_means(batch)
        x = np.arange(len(s))
        ax.set_title(title, loc="left")
        ax.axhline(0, lw=0.58, color=HAIR, zorder=-1)
        for k in np.flatnonzero(np.diff(s) > 1):
            ax.axvline(k + 0.5, lw=0.55, color=HAIR, ls=(0, (2, 2)), zorder=0)
        ax.errorbar(
            x,
            y[0],
            yerr=err,
            color=INK,
            fmt="o",
            ms=3.15,
            lw=0.86,
            capsize=1.9,
            capthick=0.8,
            zorder=2,
        )
        ax.plot(x - dx, y[1], "s", color=BLUE, ms=4.05, mew=0.48, mec="white", zorder=4)
        ax.plot(x + dx, y[2], "^", color=RUST, ms=4.55, mew=0.48, mec="white", zorder=3)
        if batch == 4:
            ax.plot(x + dx * 2, y[3], "D", mfc="white", mec=VIOLET, ms=3.75, mew=1.0)
            ax.set(ylim=(-390, 239), yticks=[-300, -150, 0, 150], xlabel="TESS sector")
        else:
            ax.set(
                ylim=(-750, 750) if batch == 8 else (-805, 805), yticks=[-600, -300, 0, 300, 600]
            )
        ax.set_xlim(-0.52, len(x) - 0.48)
        ax.set_xticks(x, labels=s)
        ax.set_ylabel("O − C (s)")
    p, a = windows(4)
    d = axes[3]
    for model, c, ls in [
        ("gaia", RUST, "--"),
        ("ellipse", VIOLET, (0, (1.8, 1.8))),
        ("direct", BLUE, "-"),
    ]:
        v = np.sort(np.abs(p["offset_s"] - a[model]))
        d.step(
            np.r_[0, v, 450],
            np.r_[0, np.arange(1, len(v) + 1), len(v)],
            where="post",
            c=c,
            ls=ls,
            lw=1.18,
        )
    d.set_title("(d)  All 33 extrapolated eclipses", loc="left")
    d.set(
        xlim=(0, 450),
        ylim=(-1.5, 35.5),
        xticks=[0, 100, 200, 300, 400],
        yticks=[0, 10, 20, 30],
        xlabel="Absolute error (s)",
        ylabel="Cumulative count",
    )
    handles = [
        Line2D([], [], color=c, marker=m, ls=ls, mfc=fc, ms=4.15, label=label)
        for c, m, ls, fc, label in [
            (INK, "o", "", INK, "Observed"),
            (BLUE, "s", "-", BLUE, "Three bodies"),
            (RUST, "^", "--", RUST, "Delay only"),
            (VIOLET, "D", (0, (1.8, 1.8)), "white", "Free ellipse (c, d)"),
        ]
    ]
    fig.legend(handles=handles, ncols=4, loc="upper center", bbox_to_anchor=(0.53, 0.999))
    save(fig, "forecasts")


def orbit():
    fig = plt.figure(figsize=(FULL, 4.96))
    grid = fig.add_gridspec(
        2,
        2,
        top=0.948,
        left=0.095,
        right=0.973,
        bottom=0.092,
        height_ratios=[1.03, 1.04],
        hspace=0.52,
        wspace=0.325,
    )
    a, ar = pair(fig, grid[0, :], 3.1)
    x = read("path")
    p = read("primary", TABLES)
    t = p["observed"]
    eph = read("ephemeris")
    oc = (t - eph["t0"][0] - p["n"] * eph["period"][0]) * 1440
    err = np.hypot(np.maximum(p["se_s"], 125), 45) / 60
    a.set_title("(a)  Primary eclipse times", loc="left")
    a.errorbar(t, oc, err, fmt="o", mew=0, ms=2.35, lw=0.47, color=PALE, alpha=0.62, zorder=1)
    a.plot(x["tdb"], x["fit_s"] / 60, color=INK, lw=1.35, label="Total")
    a.plot(x["tdb"], x["prop_s"] / 60, color=RUST, ls=(0, (4, 2)), label="Light travel")
    a.plot(x["tdb"], x["rest_s"] / 60, color=BLUE, ls=(0, (1.6, 1.7)), label="Remainder")
    a.set(ylabel="O − C (min)", yticks=[-15, -10, -5, 0, 5, 10, 15], ylim=(-22.6, 20))
    a.legend(ncols=3, loc="lower right", bbox_to_anchor=(0.988, 0.012))
    ar.scatter(t, p["residual_s"] / 60, s=4.0, lw=0, color=BLUE, alpha=0.74)
    ar.set(
        ylabel="Δ (min)",
        xlabel=r"BJD$_{\rm TDB}$ − 2 400 000 (d)",
        xlim=(58630, 60715),
        ylim=(-17, 17),
        yticks=[-10, 0, 10],
        xticks=np.arange(58800, 60650, 200),
    )
    b, br = pair(fig, grid[1, 0], 2.85)
    b.set_title("(b)  Radial velocities", loc="left")
    track, r = read("rv_curve"), read("velocities")
    phase = (r["phase"] + 0.15) % 1.0 - 0.15
    b.plot(track["phase"], track["giant"], color=INK, lw=1.25, label="Giant")
    b.plot(track["phase"], track["pair"], color=RUST, ls="--", label="Pair")
    b.errorbar(
        phase,
        r["fit"] + r["residual"],
        r["error"],
        color=BLUE,
        fmt="o",
        ms=3.5,
        mec="white",
        mew=0.41,
        lw=0.6,
        zorder=3,
    )
    b.set(ylabel=r"Velocity (km s$^{-1}$)", ylim=(-49, 26), yticks=[-40, -20, 0, 20])
    b.legend(loc="lower center", bbox_to_anchor=(0.49, 0.013), ncols=2)
    br.errorbar(phase, r["residual"], r["error"], fmt="o", color=BLUE, ms=2.4, mew=0, lw=0.7)
    br.set(
        ylabel=r"Δ (km s$^{-1}$)",
        ylim=(-1.24, 1.24),
        yticks=[-1, 0, 1],
        xlim=(-0.15, 0.85),
        xticks=[0, 0.2, 0.4, 0.6, 0.8],
        xlabel="Outer phase from periastron",
    )
    c, cr = pair(fig, grid[1, 1], 2.85)
    c.set_title("(c)  Along-scan displacement", loc="left")
    w = read("scans")
    line = np.linspace(-1.8, 1.8)
    c.plot(line, line, ls="--", color=RUST, label="Giant alone")
    slope = w["single"] @ w["orb_fit"] / (w["single"] @ w["single"])
    c.plot(line, slope * line, color=INK, label="Photocentre")
    c.errorbar(w["single"], w["orb_obs"], w["error"], fmt="o", color=BLUE, ms=2.55, mew=0, lw=0.67)
    c.set(ylabel="Observed (mas)", ylim=(-1.85, 1.85), yticks=[-1, 0, 1])
    c.legend(loc="upper left", labelspacing=0.2)
    cr.errorbar(
        w["single"], w["residual"], yerr=w["error"], fmt="o", ms=2.15, lw=0.56, color=BLUE, mew=0
    )
    cr.set(
        ylabel="Δ (mas)",
        xlim=(-1.8, 1.8),
        ylim=(-0.159, 0.159),
        yticks=[-0.1, 0, 0.1],
        xticks=[-1.5, -1, -0.5, 0, 0.5, 1, 1.5],
        xlabel="Giant alone, model (mas)",
    )
    save(fig, "orbit")


def modes():
    fig = plt.figure(figsize=(ONE, 3.91))
    g = fig.add_gridspec(
        2, 1, left=0.172, right=0.97, top=0.938, bottom=0.113, hspace=0.53, height_ratios=[1, 1.48]
    )
    a, b = [fig.add_subplot(cell) for cell in g]
    a.set_title("(a)  Oscillation envelope", loc="left")
    v = read("envelope")
    a.plot(v["freq"], v["observed"] / 1000, color=PALE, lw=0.62)
    a.plot(v["freq"], (v["bg"] + v["gaussian"]) / 1000, color=RUST, lw=1.27, label="Total")
    a.plot(v["freq"], v["bg"] / 1000, color=INK, ls="--", lw=0.95, label="Background")
    a.legend(loc="upper right", handlelength=1.35)
    a.set(
        xlabel="Frequency (μHz)",
        ylabel=r"PSD ($10^3$ ppm$^2$ μHz$^{-1}$)",
        xlim=(14, 75),
        ylim=(0.1, 24),
        yscale="log",
        yticks=[0.2, 1, 5, 20],
        yticklabels=["0.2", "1", "5", "20"],
    )
    a.xaxis.set_minor_locator(AutoMinorLocator(2))
    b.set_title("(b)  Five consecutive orders", loc="left")
    z = read("orders")
    f0 = 1 / (0.0864 * (2.52837575 - 44.81292505 / 86400.0))
    centres = 42.32843 + np.arange(-2, 3) * 4.23235
    for j, nu in enumerate(centres):
        y = np.log1p(z[f"order{j}"]) / np.log(32)
        b.fill_between(z["offset"], j, j + y, lw=0, color="#d6e5ee")
        b.plot(z["offset"], j + y, lw=0.64, color=BLUE)
        for x in np.arange(6, 14) * f0 - nu:
            if -1.4 < x < 4.23235 - 1.4:
                b.plot(x, j + 0.10, "^", color=RUST, ms=3.5, mew=0, zorder=3)
    for v, degree in [(-0.55, 2), (0.0, 0)]:
        b.axvline(v, color=INK, ls=":", lw=0.86, ymax=0.89)
        b.text(v, 5.16, rf"$\ell={degree}$", ha="center", fontsize=7.7)
    b.set(
        xticks=[-1, 0, 1, 2],
        xlim=(-1.4, 4.23235 - 1.4),
        ylim=(-0.15, 5.62),
        yticks=np.arange(5),
        yticklabels=[f"{x:.1f}" for x in centres],
        xlabel="Offset from radial-mode reference (μHz)",
        ylabel="Reference (μHz)",
    )
    b.xaxis.set_minor_locator(AutoMinorLocator(2))
    save(fig, "modes")


def spectra():
    fig = plt.figure(figsize=(FULL, 3.73))
    gs = fig.add_gridspec(
        2,
        1,
        top=0.933,
        left=0.101,
        right=0.974,
        bottom=0.12,
        hspace=0.67,
        height_ratios=[1.0, 1.13],
    )
    lines = gs[0].subgridspec(1, 3, wspace=0.13)
    stack = read("lines")
    for i, w in enumerate(np.unique(stack["wavelength"])):
        z = stack[stack["wavelength"] == w]
        a = fig.add_subplot(lines[i])
        a.set_title(f"({'abc'[i]})  {w:.3f} nm", loc="left")
        a.axhline(0, color=HAIR, lw=0.58)
        a.errorbar(
            z["offset"],
            1000 * z["measured"],
            1000 * z["jack"],
            fmt="o",
            ms=2.46,
            color=BLUE,
            mew=0,
            lw=0.64,
        )
        a.plot(z["offset"], 1000 * z["model"], color=RUST, lw=1.22)
        a.set(
            ylim=(-18, 14), yticks=[-15, -10, -5, 0, 5, 10], xlim=(-150, 150), xticks=[-100, 0, 100]
        )
        if i == 0:
            a.set_ylabel("Residual flux (ppt)")
        if i == 1:
            a.set_xlabel(r"Velocity in predicted frame of A (km s$^{-1}$)")
        if i > 0:
            a.tick_params(labelleft=False)
    gs2 = gs[1].subgridspec(1, 2, width_ratios=[1.08, 1], wspace=0.32)
    d, e = [fig.add_subplot(c) for c in gs2]
    d.set_title("(d)  Held-out spectral groups", loc="left")
    z = read("contrasts")
    r = z[z["sample"] == "locked"]
    d.axhline(0, color=GREY, lw=0.65)
    d.vlines(r["tdb"], 0, r["native"], color=PALE, lw=0.85)
    d.plot(r["tdb"], r["native"], "o", color=BLUE, ms=3.4, mew=0.38, mec="white")
    bad = np.argmin(r["native"])
    d.plot(r["tdb"][bad], r["native"][bad], "D", color=RUST, ms=4.0, mew=0)
    d.set(
        ylabel="Score difference",
        xlabel=r"BJD$_{\rm TDB}$ − 2 400 000 (d)",
        xlim=(56800, 58850),
        xticks=[57000, 57500, 58000, 58500],
        ylim=(-14.2, 5.4),
        yticks=[-10, -5, 0, 5],
    )
    e.set_title("(e)  Sensitivity to spectral model", loc="left")
    e.axvline(0, color=GREY, lw=0.7, ls="--")
    for yoff, m, c, fc, name, s in [
        (0.095, "o", BLUE, BLUE, "29 spectra", "locked"),
        (-0.095, "s", INK, "white", "27 spectra", "unflagged"),
    ]:
        rows = z[z["sample"] == s]
        e.plot(
            [rows["native"].sum(), rows["free"].sum()],
            np.array([1, 0]) + yoff,
            color=c,
            mfc=fc,
            marker=m,
            ms=4.55,
            ls="",
            label=name,
        )
    e.set(
        xlim=(-25, 25),
        ylim=(-0.35, 1.88),
        yticks=[0, 1],
        yticklabels=["Learned", "Fixed"],
        xlabel="Summed score difference",
        xticks=[-20, -10, 0, 10, 20],
    )
    e.legend(
        ncols=2,
        loc="upper center",
        frameon=True,
        framealpha=1,
        facecolor="white",
        edgecolor="none",
        handlelength=0.8,
        columnspacing=1.25,
        borderpad=0.1,
    )
    save(fig, "spectra")


def secondary():
    """Profile signed sums at the fitted orbit, without choosing individual peaks."""
    from profiles import curves

    fig, axes = plt.subplots(2, 1, figsize=(ONE, 3.18), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.157, right=0.976, top=0.813, bottom=0.155, hspace=0.36)
    for ix, (ax, sample, label) in enumerate(
        zip(axes, ("archive", "box"), ("(a) Main aperture", r"(b) $5\times5$ box"), strict=True)
    ):
        ax.set_title(label, loc="left", fontsize=8.1, pad=3)
        ax.set(xlim=(-500, 1500), ylim=(-16, 0.85), yticks=[-16, -12, -8, -4, 0])
        ax.set_xticks([-400, 0, 400, 800, 1200])
        ax.axvline(0, color=HAIR, lw=0.7)
        ax.grid(axis="y", lw=0.4, color=HAIR, alpha=0.7)
        for (x, y, n), (colour, ls, tag) in zip(
            curves(sample),
            [
                (BLUE, "-", "Other 34 sectors"),
                (RUST, "-", "Selected 7 sectors"),
                (VIOLET, (0, (3.2, 1.8)), "Selected, two eclipses omitted"),
            ],
            strict=True,
        ):
            ax.plot(x, y, lw=1.35, color=colour, linestyle=ls, label=tag)
        ax.tick_params(axis="both", direction="in", length=2.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[:2], l[:2], loc="upper center", bbox_to_anchor=(0.53, 1.00), ncol=2)
    fig.legend(h[2:], l[2:], loc="upper center", bbox_to_anchor=(0.53, 0.948))
    fig.text(0.013, 0.49, r"$2\,\Delta\ln \mathcal{L}$", rotation=90, va="center", fontsize=8.6)
    axes[1].set_xlabel("Lag from fitted secondary conjunction (s)")
    save(fig, "secondary")


def main():
    check()
    with plt.rc_context(LOOK):
        profiles()
        forecasts()
        orbit()
        secondary()
        modes()
        spectra()


if __name__ == "__main__":
    main()
