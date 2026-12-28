# SPDX-FileCopyrightText: 2026 Sepehr Karimi
# SPDX-License-Identifier: MIT

"""Numerical checks on independent reductions and the conditional inferences.

The joint likelihood was evaluated before export. We reconstruct the weights
and quantiles, including the two-proposal deletion calculation. The last
routines distinguish model predictions from actual velocity measurements.
"""

import csv
import runpy

import numpy as np
import profiles
from verify import DATA, TABLES, read, refit_ellipse, windows


def close(x, target, tol):
    np.testing.assert_allclose(x, target, rtol=0, atol=tol)


def compressed(name):
    return np.genfromtxt(
        DATA / (name + ".csv.gz"), delimiter=",", names=True, encoding="utf8", dtype=None, ndmin=1
    )


def masks():
    p = read("primary", TABLES)
    a = read("checks/coverage")
    b = read("checks/first_mask")
    early = read("first", TABLES)
    pick = (b["kind"] == 0) & b["kept"]
    assert pick.sum() == 69 and (b["kind"] == 1).sum() == 71
    assert (b["kept"] & (b["kind"] == 1)).sum() == 23
    np.testing.assert_array_equal(sorted(b["cycle"][pick]), sorted(early["n"]))
    locator = read("checks/first_locator")
    for key in ("sector", "n"):
        np.testing.assert_array_equal(locator[key], early[key])
    for sec in np.unique(locator["sector"]):
        q = locator[locator["sector"] == sec]
        assert np.ptp(q["sector_shift_s"]) == 0
        assert abs(q["sector_shift_s"][0]) < 0.31 * 86400
        assert len(q) >= 3
    assert np.all(abs(locator["local_shift_s"]) < 0.59 * 0.077468382844167 * 86400)
    close(locator["sector_shift_s"] + locator["local_shift_s"], early["offset_s"], 1e-6)
    print("Reconstructed all 69 initial offsets from sector searches and local centres")
    pri = a["n"] % 1 == 0
    assert np.sum(pri & (a["batch"] == 28)) == 293
    assert np.sum(pri & (a["batch"] == 4)) == 41
    for k, meta in [
        (pri, np.column_stack([p["sector"], p["n"]])),
        (~pri, profiles.read("archive")[1][:, :2]),
    ]:
        mask = k & a["retained"]
        expected = sorted(zip(a["sector"][mask], a["n"][mask], strict=True))
        np.testing.assert_array_equal(expected, sorted(map(tuple, meta)))
    with (DATA / "inputs.csv").open(encoding="utf8") as f:
        data = list(csv.DictReader(f))
    t = [r for r in data if r["mission"] == "TESS" and r["role"] == "science"]
    assert len(t) == 41 and len(data) == 45
    assert {int(r["sector"]) for r in t} == set(p["sector"])
    assert len({r["sha256"] for r in data}) == 45
    scans = read("checks/scan_mask")
    rv = read("checks/velocity_mask")
    assert len(scans) == 69 and sum(scans["n_ccd"]) == 551 and min(scans["n_ccd"]) >= 5
    mask = np.column_stack([scans[f"af{k}"] for k in range(1, 10)])
    assert np.isin(mask, [0, 1]).all()
    np.testing.assert_array_equal(mask.sum(axis=1), scans["n_ccd"])
    np.testing.assert_array_equal(mask.sum(axis=0), [63, 58, 65, 62, 61, 65, 63, 63, 51])
    np.testing.assert_array_equal(rv["unflagged"], rv["outlier_status"] == 0)
    assert np.all(rv["rv_validity_flag"])
    assert dict(zip(*np.unique(rv["outlier_status"], return_counts=True))) == {0: 27, 8: 8, 12: 1}
    assert len(rv) == 36 and sum(rv["unflagged"]) == 27
    close(scans["tcb_ast"], read("scans")["tcb_ast"], 1.0e-8)
    close(rv["tcb"][rv["unflagged"]], read("velocities")["tcb"], 1.0e-8)
    print("Gaia AF1–AF9 detections", mask.sum(axis=0), "total", mask.sum())
    print("Gaia valid velocities", sum(rv["rv_validity_flag"]), "zero status", sum(rv["unflagged"]))
    px = read("checks/parallax")[0]
    baseline = read("gaia")
    close(px["parallax_mas"], baseline[baseline["name"] == "parallax"]["value"][0], 1e-10)
    pi = px["parallax_mas"] - px["tentative_parallax_bias_mas"]
    sigma = np.hypot(px["formal_mas"], px["extra_colour_scatter_mas"])
    close([pi, sigma], [2.000607, 0.021703], 0.000001)
    print("Colour estimates, corrected parallax and adopted scatter (mas)", round(pi, 6), round(sigma, 6))


def second_aperture():
    raw = read("checks/box_times")
    orig = read("primary", TABLES)
    assert len(raw) == 375
    lookup = dict(zip(raw["cycle"], raw["observed"], strict=True))
    diff = 86400 * (np.array([lookup[n] for n in orig["n"]]) - orig["observed"])
    close(np.median(abs(diff)), 58, 0.51)
    f = raw[raw["batch"] == 8]
    init = compressed("orbits/grid8")
    z = init[np.searchsorted(init["cycle"], f["cycle"])]
    np.testing.assert_array_equal(z["cycle"], f["cycle"])
    v = np.rec.fromarrays(
        [
            f["sector"],
            f["cycle"],
            f["error"],
            (f["observed"] - z["window"]) * 86400,
            z["oc"],
            z["ltte"],
        ],
        names="sector,n,se_s,offset_s,model_s,delay_s",
    )
    q = [s[2] for s in runpy.run_path(str(TABLES / "check.py"))["early"](v)[:2]]
    assert len(f) == 64
    close(q, [5.78, 41.86], 0.005)
    print("Box extraction, 8 sectors, two projected chi squares", np.round(q, 3))
    for n, count, models, target in [
        (28, 266, ["base_rgb_m000", "light"], [86.5, 255.3]),
        (4, 36, ["direct", "gaia", "ellipse"], [108.9, 191.6, 111.8]),
    ]:
        grid = compressed("orbits/grid28") if n == 28 else read("orbits/grid4")
        subset = raw[raw["batch"] == n]
        assert len(subset) == count
        r = grid[np.searchsorted(grid["n"], subset["cycle"])]
        np.testing.assert_array_equal(r["n"], subset["cycle"])
        oc = 86400 * (subset["observed"] - r["nominal"])
        med = [np.median(abs(oc - r[m])) for m in models]
        close(med, target, 0.05001)
        # Common cycles must use the same predictions as in the scoring tables.
        held, saved = windows(n)
        j = np.searchsorted(grid["n"], held["n"])
        np.testing.assert_array_equal(grid["n"][j], held["n"])
        for key in models:
            close(grid[key][j], saved[key], 0.00001)
        print("Box extraction", n, "sectors, median absolute errors (s)", np.round(med, 3))
    ensemble = np.loadtxt(DATA / "orbits/final_draws.csv.gz", delimiter=",", skiprows=1)
    assert ensemble.shape == (128, len(grid))
    cov = np.genfromtxt(TABLES / "last_cov.csv.gz", names=True, delimiter=",")
    v = cov[cov["index"] == saved.dtype.names[1:].index("direct")]
    archived = np.column_stack([v[f"n{int(k)}"] for k in held["n"]])
    close(np.cov(ensemble[:, j], rowvar=False), archived, 0.0002)
    fit = refit_ellipse(28)
    close(fit[-1], 293.79, 0.005)
    close(fit[-2], 85.038, 0.00051)
    print("Retrospective free delay on 28 sectors, median abs (s), D", np.round(fit[-2:], 3))


def normalise(logw):
    w = np.exp(logw - logw.max())
    return w / w.sum()


def quantiles(x, w, qs=(0.16, 0.5, 0.84)):
    j = np.argsort(x)
    return np.interp(qs, (np.cumsum(w[j]) - 0.5 * w[j]) / w.sum(), x[j])


def masses():
    sol = read("solutions")
    for mode in dict.fromkeys(sol["mode"]):
        d = compressed("weights/" + mode)
        w = normalise((d["proposal"] - d["cost"]) / 2 + d["ld"])
        ess = 1 / (w @ w)
        if mode == "direct":
            assert len(d) == 6622 and round(ess) == 5564
        close(d["mass_G"] / d["mass_EB"], d["ratio"], 0.00000001)
        for key, want in [
            (r["name"], [r[k] for k in ("p16", "p50", "p84")]) for r in sol if r["mode"] == mode
        ]:
            close(quantiles(d[key], w), want, 0.000005)
        print(
            mode,
            "G, AB [16,50,84]% (solar) and effective N",
            *(quantiles(d[key], w).round(4) for key in ("mass_G", "mass_EB")),
            round(ess),
        )

    for tag, target in [("main", [1.619, 1.590]), ("box", [1.531, 1.512])]:
        d = compressed("weights/lag_" + tag)
        w = normalise(d["log_weight"])
        # These gains are twice the signed, conditional log likelihood in that sector set.
        h = normalise(d["log_weight"] - 0.5 * (d["first_gain"] + d["second_gain"]))
        a, b = [np.array([quantiles(d[k], x)[1] for x in (w, h)]) for k in ("mass_G", "mass_EB")]
        close(a, target, 0.00051)
        print(
            tag,
            "G and AB before/after dropping the seven sectors' secondaries",
            a.round(4),
            b.round(4),
        )
        if tag == "main":
            close(b, [1.854, 1.834], 0.00051)
            shifts = np.array([a[1] - a[0], b[1] - b[0]])
            close(shifts, [-0.02842, -0.02011], 0.00001)
            print("Selected-secondary deletion, changes in G and AB mass medians", shifts.round(5))
            delta = quantiles(d["midpoint_both_minus_other_s"], h, [0.025, 0.5, 0.975])
            close(delta, [-168, -59, 52], 0.51)
            print(
                "Modelled secondary offset relative to adjacent primary midpoint (s)",
                delta.round(2),
            )


def spacing():
    f = np.loadtxt(DATA / "weights/radial.csv.gz", skiprows=1, delimiter=",")
    close(np.median(f, axis=0), [33.929, 38.031, 42.328, 46.530, 50.843], 0.000501)
    rng = np.random.default_rng(1220259 + 60)
    nu = np.array([col[rng.permutation(len(col))] for col in f.T])
    slope = np.arange(-2, 3) @ nu / 10
    d, std = np.median(slope), np.std(slope)
    close([d, std], [4.2324, 0.0095], 0.00005)
    rho = (d / (0.9777 * 135.1)) ** 2
    # The density comparison in the text uses the fitted optimum, rounded to 1.628.
    r = (1.628 / rho) ** (1 / 3)
    close(r, 11.66, 0.005)
    print(
        "Five-order spacing and scatter (microHz), density and radius (solar)",
        np.round([d, std, rho, r], 7),
    )


def secondary():
    profiles.check()
    s58 = read("secondary/s58")
    w = s58["weight"]
    close(
        [w @ s58[k] for k in ("target_x", "target_y", "other_x", "other_y", "box", "sap")],
        [-42.06, 4.08, -41.61, 1.97, 2579.16, -56.83],
        0.0051,
    )
    z = read("secondary/s76")
    close(z["z_my"][np.isin(z["cadence"], [927231, 927232])], [16.60, 16.31], 0.0051)
    a = read("secondary/s76_rows")
    for key in ["change_927231", "change_927232"]:
        assert a[key][4] > 0 and a[key][5] < 0 and a[key][6] > 0
    # These are regression checks of exported nonlinear refits. They are
    # distinct from the fixed-orbit likelihood profiles computed above.
    d = read("secondary/refits")
    close(d["s"], [670, 590, 846, 674, 608, 555], 0.501)
    close(d["s_err"], [170, 172, 232, 229, 159, 168], 0.501)
    close(d["s1"], [442, 460, 1095, 816, 403, 416], 0.501)
    close(d["s2"], [824, 677, 639, 570, 748, 653], 0.501)
    close([d[k][-1] for k in ("p1", "p1_err", "p2", "p2_err")], [26, 31, 23, 28], 0.501)
    a = read("secondary/rivals")
    close(a["cost_minus_direct"][a["model"] == "ellipse"], [-0.60, -0.18], 0.005)
    # The orbital parameters, secondary depth and other nuisance terms have
    # already been reoptimised at every point of these one-dimensional grids.
    # Recover the minimum and its local error without using the fitted lag.
    cost = read("secondary/lag_cost")
    for r in d[d["reduction"] != "disc"]:
        name, mask = r["reduction"], r["selection"]
        take = (cost["reduction"] == name) & (cost["selection"] == mask)
        time, value = cost["lag_s"][take], cost["delta_cost"][take]
        assert len(time) == 59 and min(value) == 0 and np.all(np.diff(time) > 0)
        centre = time[np.argmin(value)]
        use = abs(time - centre) <= 15
        np.testing.assert_array_equal(time[use] - centre, np.arange(-15, 16, 5))
        _, b, a = np.polynomial.polynomial.polyfit(time[use] - centre, value[use], 2)
        lag, err = centre - b / (2 * a), 1 / np.sqrt(a)
        close(lag, r["s"], 0.1)
        close(err, r["s_err"], 0.65)
        print("Joint lag profile (s)", name, mask, round(lag, 2), "+/-", round(err, 2))
    print("Tabulated disc refit after both omissions (s)", d["s"][-1], "+/-", d["s_err"][-1])


def spectra():
    scores = read("checks/spectral_groups")
    for sample, target in [("clean", 18.46), ("valid", 1.85)]:
        h = scores[scores["sample"] == sample]
        e, l = (h[h["orbit"] == m] for m in ("ellipse", "linked"))
        np.testing.assert_array_equal(e["id"], l["id"])
        diff = e["score"] - l["score"]
        close(diff.sum(), target, 0.005)
        print(
            "Fixed template with retrained giant, free minus linked",
            "29 spectral visits" if sample == "clean" else "27 status-zero visits", round(diff.sum(), 3)
        )
    a = read("checks/simulation_costs")
    c = a["Cpri"] + a["Csec"] + a["Cmult"]
    v = a["C_al"] + a["C_rv"]
    close(c, [83769.31, 83769.47], 0.005)
    close(v, [79.39, 84.17], 0.005)
    print("Simulation comparison, flux and Gaia costs (linked, split)", c.round(3), v.round(3))

    d = read("checks/synthetic_visits")
    close(d["tdb"], read("illustration")["tdb"], 1.0e-7)
    # Work in relative velocities and complex sky coordinates, allowing a
    # photospheric offset, drift and inner amplitude. Only the stress test
    # allows a June step in A minus G. A common zero point would cancel.
    design = np.column_stack([np.ones(len(d)), (d["tdb"] - d["tdb"].mean()) / 365.25])

    def rms(y, x=design):
        delta = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        return np.sqrt(np.mean(abs(delta) ** 2))

    delta = (d["alt_A"] - d["alt_G"]) - (d["link_A"] - d["link_G"])
    relative = np.column_stack([design, d["inner"]])
    ordinary = rms(delta, relative)
    shifted = np.column_stack([relative, d["june"]])
    step = np.linalg.lstsq(shifted, delta, rcond=None)[0][-1]
    vel = rms(delta, shifted)
    close([ordinary, step], [1.361401, -2.666757], 0.000001)
    sep = len(d) * (vel / 2) ** 2
    link = d["link_N"] + 1j * d["link_E"]
    alt = d["alt_N"] + 1j * d["alt_E"]
    motion = d["ax_N"] + 1j * d["ax_E"]
    sky = rms(alt - link)
    free = rms(alt - link, np.column_stack([design, motion]))
    # Complex multiplication rescales and rotates the competing sky orbit.
    # This comparison does not re-fit the physical system.
    factor = 1 - np.linalg.lstsq(np.column_stack([design, motion]), alt - link, rcond=None)[0][-1]
    rotation = rms(alt - link + (factor / abs(factor) - 1) * motion)
    angle = np.angle(factor, deg=True)
    close([rotation, abs(factor), angle], [0.245577, 0.646603, -82.537368], 0.000002)
    close([vel, sep, sky, free], [0.2831324, 0.1603279, 0.6792786, 0.1256550], 0.000001)
    bounds = [abs(link).min(), abs(link).max(), abs(alt).min(), abs(alt).max()]
    close(bounds, [0.4, 3.2, 5.5, 10.2], 0.05)
    print("Synthetic A-G velocity rms before and after fitting June step, step (km/s)",
          np.round([ordinary, vel, step], 5))
    print("Squared separation at 2 km/s, before and after", np.round([len(d)*(ordinary/2)**2, sep], 5))
    print("Geometric sky rms (mas), then rotation alone, then rotation and scale",
          np.round([sky, rotation, free], 5))
    print("Unconstrained scale, angle in degrees", np.round([abs(factor), angle], 5))


def check():
    masks()
    second_aperture()
    masses()
    spacing()
    secondary()
    spectra()


if __name__ == "__main__":
    check()
