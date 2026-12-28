# SPDX-FileCopyrightText: 2026 Sepehr Karimi
# SPDX-License-Identifier: MIT

"""Independent calculations for the short article, using NumPy and exported data.

No access to raw images or a numerical integrator is needed. The earlier event
scorer in ../tables/check.py addresses the recorded tests. All additional fits
here are retrospective diagnostics. They do not change any prediction.
"""

import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
TABLES = HERE / "tables"
DATA = HERE / "data"
DAY = 86400.0
C = 299792.458  # km/s
SOLAR_GM = 1.3271244e11  # IAU nominal solar mass parameter, km^3/s^2
LB = 1.550519768e-8
TCB_ZERO = 43144.0003725
TDB_ZERO = -6.55e-5 / DAY


def read(name, folder=DATA):
    return np.genfromtxt(
        folder / (name + ".csv"), names=True, delimiter=",", encoding="utf-8", dtype=None, ndmin=1
    )


def windows(batch):
    p = read("primary", TABLES)
    p = p[p["batch"] == batch]
    a = read({28: "middle", 4: "last"}[batch], TABLES)
    np.testing.assert_array_equal(a["n"], p["n"])
    return p, a


def covariance(p):
    return np.diag(np.maximum(p["se_s"], 125.0) ** 2) + 45**2 * np.equal.outer(
        p["sector"], p["sector"]
    )


def solve(p, design, y):
    chol = np.linalg.cholesky(covariance(p))
    x, b = (np.linalg.solve(chol, v) for v in (design, y))
    params = np.linalg.lstsq(x, b, rcond=None)[0]
    return params, np.linalg.inv(x.T @ x), np.linalg.norm(b - x @ params) ** 2


def extrapolation():
    p, a = windows(4)
    x = np.column_stack((np.ones(len(p)), p["n"] - p["n"].mean()))
    d = a["direct"] - a["gaia"]
    raw = d @ np.linalg.solve(covariance(p), d)
    local = [solve(p, x, p["offset_s"] - a[m])[-1] for m in ("direct", "gaia")]
    return np.array([raw, solve(p, x, d)[-1], *local])


def cadence():
    p, a = windows(28)
    comp = a["base_rgb_m000"] - a["light"]
    data = p["offset_s"] - a["light"]
    k = p["cadence_s"] != 1800
    x = np.column_stack((np.ones(k.sum()), p["n"][k], comp[k]))
    beta, cov, _ = solve(p[k], x, data[k])
    z = (data - comp)[~k]
    return np.array(
        [
            k.sum(),
            len(np.unique(p["sector"][k])),
            beta[-1],
            np.sqrt(cov[-1, -1]),
            len(z),
            np.sqrt(np.mean(z**2)),
        ]
    )


def mass_ratios():
    """Fit L and B with separate columns and a floating line per equation in the article."""
    gaia = read("gaia")
    g = dict(zip(gaia["name"], gaia["value"], strict=True))
    p = read("primary", TABLES)
    p = p[p["sector"] != 57]
    t = p["window"]
    # Work with BJD minus 2,400,000 throughout. Convert Gaia catalogue TCB to TDB.
    tau = 57936.875 + g["t_periastron"]
    tau = tau - LB * (tau - TCB_ZERO) + TDB_ZERO
    p2 = g["period"] * (1.0 - LB)
    e = g["eccentricity"]
    w = np.deg2rad(g["arg_periastron"])
    mean = (2 * np.pi * (t - tau) / p2 + np.pi) % (2 * np.pi) - np.pi
    ecc = mean.copy()
    for _ in range(9):
        ecc -= (ecc - e * np.sin(ecc) - mean) / (1 - e * np.cos(ecc))
    x, y = np.cos(ecc) - e, np.sqrt(1.0 - e**2) * np.sin(ecc)
    true = np.arctan2(y, x)
    path = -(x * np.sin(w) + y * np.cos(w))
    gravity = true - mean + e * np.sin(true)
    s = p["sector"]
    np.testing.assert_allclose(fixed_amplitude(path, p), 388.107367, atol=0.000001, rtol=0)
    weights = (np.unique(s)[:, None] == s) / np.maximum(125.0, p["se_s"]) ** 2
    err = np.sqrt(1 / weights.sum(axis=1) + 45**2)
    avg = weights / weights.sum(axis=1)[:, None]
    mat = avg @ np.column_stack((np.ones(len(t)), p["n"], path, gravity))
    design, data = mat / err[:, None], (avg @ p["offset_s"]) / err
    coef = np.linalg.lstsq(design, data, rcond=None)[0]
    light, b = coef[-2:]
    k = g["semi_amplitude_primary"]
    ql = light * C * 2 * np.pi / (k * p2 * DAY * np.sqrt(1 - e**2))
    frac = b * 2 * np.pi * p2 * (1 - e**2) ** 1.5 / ((2.52837575 - 44.81292505 / DAY) ** 2 * DAY)
    f = p2 * DAY * k**3 * (1.0 - e**2) ** 1.5 / (2.0 * np.pi * SOLAR_GM)
    base = np.linalg.lstsq(design[:, :2], data, rcond=None)[1][0]
    return np.array(
        [light, b, ql, frac / (1 - frac), f, 1 - np.sum((data - design @ coef) ** 2) / base]
    )


def fixed_amplitude(path, p):
    """Find the projected scale in the stored predictions, before any ephemeris fit."""
    rows, pred = windows(28)
    m = p["batch"] == 28
    np.testing.assert_array_equal(rows["n"], p["n"][m])
    x = path[m]
    value = (x @ pred["kepler_ltte"]) / (x @ x)
    np.testing.assert_allclose(x * value, pred["kepler_ltte"], atol=1e-6, rtol=0)
    return value


def residual_rms(matrix, vector):
    res = vector - matrix @ np.linalg.lstsq(matrix, vector, rcond=None)[0]
    return np.linalg.norm(res) / np.sqrt(len(res))


def velocity_checks():
    """Separate the 37-sector template, 41-sector linked and epoch orbit contrasts."""
    x, y, fits = (read(k) for k in ("tracks", "illustration", "rivals"))
    ok = x["unflagged"]
    np.testing.assert_array_equal(
        [ok.sum(), x["spectral"].sum(), (ok & x["spectral"]).sum()], [27, 29, 26]
    )
    sep = x["linked37_EB"] - x["ellipse_EB"]
    ss = (sep - sep.mean()) ** 2
    np.testing.assert_allclose(
        [sep.std(), sep[ok].std(), ss.max() / ss.sum()], [15.43542, 3.37692, 0.89524], atol=0.00001
    )
    np.testing.assert_allclose(np.min(abs(y["epoch_A"] - y["epoch_G"])), 56.4323, atol=0.0001)
    result = []
    for row in fits:
        name = row["label"]
        old = (x["linked_A"] - x[name + "_A"])[ok]
        v = y["epoch_A"] - y[name + "_AB"]
        design = np.column_stack([np.ones(len(v)), y[name + "_unit"], y["tdb"] - y["tdb"].mean()])

        result.append(
            [
                row["cost"] - row["linked_cost"],
                old.std(),
                residual_rms(design, v),
                residual_rms(np.column_stack([design, y["june"]]), v),
            ]
        )
    return np.array(result)


def ellipse_basis(events, orbit):
    """Linear sine/cosine coefficients plus an epoch and slope, in the TCB system."""
    period, e, tau = orbit
    t = (events["window"] - TDB_ZERO - LB * TCB_ZERO) / (1 - LB)
    mean = (t - 57936.875 - tau) * (2 * np.pi / period)
    ecc = mean + 0.85 * e * np.sign(np.sin(mean))
    for _ in range(14):
        ecc -= (ecc - e * np.sin(ecc) - mean) / (1 - e * np.cos(ecc))
    np.testing.assert_allclose(ecc - e * np.sin(ecc), mean, atol=1e-12, rtol=0)
    return np.column_stack(
        (np.ones(len(t)), events["n"] / 250, e - np.cos(ecc), -np.sqrt(1 - e**2) * np.sin(ecc))
    )


def ellipse_jac(events, orbit, beta):
    # Differentiate through the Kepler solver with complex displacements.
    return np.column_stack(
        [
            (ellipse_basis(events, orbit + 1j * step * 1e-15) @ beta).imag / 1e-15
            for step in np.eye(3)
        ]
    )


def refit_ellipse(batch=4):
    """Reconstruct the free-delay challenge with variable projection, starting at Gaia.

    Only training events determine the ellipse. Test observations enter after
    convergence. Only the last test has preserved free-ellipse forecasts.
    This is a local calculation. It does not repeat the search over starting points.
    """
    p = read("primary", TABLES)
    if batch == 4:
        a = p[p["batch"] != 4]
        assert len(a) == 330 and a["sector"].max() == 82
    elif batch == 28:
        a = p[np.isin(p["batch"], [0, 8])]
        assert len(a) == 72 and len(set(a["sector"])) == 9
    else:
        raise ValueError("Unknown test")
    gaia = read("gaia")
    g = dict(zip(gaia["name"], gaia["value"], strict=True))
    orbit = np.array([g["period"], g["eccentricity"], g["t_periastron"]])
    w = np.linalg.inv(np.linalg.cholesky(covariance(a)))
    y = w @ a["offset_s"]

    def project(o):
        x = w @ ellipse_basis(a, o)
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        return x, beta, y - x @ beta

    for _ in range(80):
        x, beta, r = project(orbit)
        j = w @ ellipse_jac(a, orbit, beta)
        dj = j - x @ np.linalg.lstsq(x, j, rcond=None)[0]
        step = np.linalg.lstsq(dj, r, rcond=None)[0]
        if np.max(abs(dj @ step)) < 1e-8:
            break
        for k in range(24):
            trial = orbit + step * (0.5**k)
            if 0 < trial[1] < 0.97 and np.linalg.norm(project(trial)[-1]) < np.linalg.norm(r):
                orbit = trial
                break
        else:
            break
    x, beta, r = project(orbit)
    j = np.column_stack((x, w @ ellipse_jac(a, orbit, beta)))
    v = np.linalg.inv(j.T @ j)
    s, c = beta[2:]
    angle = np.rad2deg(np.arctan2(s, c)) % 360
    d = np.rad2deg(np.array([c, -s]) / (c * c + s * s))
    errors = np.sqrt(np.r_[np.diag(v)[4:], d @ v[2:4, 2:4] @ d])
    future, saved = windows(batch)
    yhat = ellipse_basis(future, orbit) @ beta
    u = np.column_stack((ellipse_basis(future, orbit), ellipse_jac(future, orbit, beta)))
    if batch == 28:
        # This particular comparator was evaluated retrospectively.
        base = covariance(future)
        cov = base + u @ v @ u.T
        err = future["offset_s"] - yhat
        chol = np.linalg.cholesky(cov)
        z = np.linalg.solve(chol, err)
        dev = z @ z + 2 * np.log(np.diag(chol) / np.diag(np.linalg.cholesky(base))).sum()
        return np.r_[orbit, angle, r @ r, np.median(np.abs(err)), dev]
    test_cov = np.genfromtxt(TABLES / "last_cov.csv.gz", delimiter=",", names=True)
    idx = saved.dtype.names[1:].index("ellipse")
    g = test_cov[test_cov["index"] == idx]
    np.testing.assert_array_equal(g["n"], future["n"])
    archived = np.column_stack([g[f"n{int(i)}"] for i in future["n"]])
    return (
        np.r_[orbit, angle, np.hypot(s, c), r @ r],
        errors,
        np.max(abs(yhat - saved["ellipse"])),
        np.max(abs(u @ v @ u.T - archived)),
    )


def check():
    early = runpy.run_path(str(TABLES / "check.py"))
    primaries, stacks = early["calculate"](TABLES)
    expected = {
        (8, "base_rgb_m000"): 3.99,
        (8, "ltte"): 53.71,
        (8, "quadratic"): 162.16,
        (28, "base_rgb_m000"): 291.94,
        (28, "light"): 635.25,
        (28, "light_free"): 614.80,
        (4, "direct"): 17.81,
        (4, "gaia"): 51.30,
        (4, "ellipse"): 18.29,
        (4, "same_period"): 18.11,
        (4, "angle"): 19.25,
    }
    medians = {
        (28, "base_rgb_m000"): 81.478,
        (28, "light"): 241.047,
        (4, "direct"): 68.975,
        (4, "gaia"): 207.220,
        (4, "ellipse"): 66.600,
        (4, "angle"): 72.016,
    }
    for n, name, q, d, median in primaries:
        if (n, name) in medians:
            np.testing.assert_allclose(median, medians.pop((n, name)), atol=0.00051, rtol=0)
        if (n, name) in expected:
            assert round(q if d is None else d, 2) == expected.pop((n, name))
    assert not expected and not medians
    np.testing.assert_allclose([v[3] for v in stacks], [0.515, 0.004, 0.522, 0.004], atol=0.0005)
    np.testing.assert_allclose(extrapolation(), [54.244, 0.022, 17.165, 17.217], atol=0.001)
    np.testing.assert_allclose(cadence(), [162, 18, 1.032, 0.0815, 96, 203.736], atol=0.001)
    np.testing.assert_allclose(mass_ratios()[:2], [371.825, 187.546], atol=0.001)
    np.testing.assert_allclose(
        mass_ratios()[2:], [0.84930, 0.87147, 0.51553, 0.97725], atol=0.000006
    )
    fit, errors, delta, covdiff = refit_ellipse()
    np.testing.assert_allclose(
        fit, [418.05644, 0.832112, -118.7751, 233.0745, 582.5882, 315.49593], atol=0.0002, rtol=0
    )
    np.testing.assert_allclose(
        errors, [1.792316, 0.066112, 10.97797, 6.14040], atol=0.00002, rtol=0
    )
    if delta > 0.001 or covdiff > 0.005:
        raise ValueError("Check the final free-ellipse forecasts and training covariance")
    # The density comparison uses the optimum, whereas Table 3 gives marginal quantiles.
    density = (4.2324 / (0.9777 * 135.1)) ** 2
    np.testing.assert_allclose(density, 0.001027, atol=0.0000005)
    np.testing.assert_allclose((1.628 / density) ** (1 / 3), 11.66, atol=0.005)
    solutions = read("solutions")
    family = solutions[solutions["mode"] == "direct"]
    sol = dict(zip(family["name"], family["p50"], strict=True))
    np.testing.assert_allclose(
        [sol[k] for k in ("ratio", "mass_G", "mass_EB")], [0.874, 1.620, 1.854], atol=0.0005, rtol=0
    )
    ac = read("acoustic")
    assert (ac["gain"] > 0).sum() == 4 and round(ac["gain"].sum(), 2) == 14.34
    d = read("contrasts")
    for name, n, target in [
        ("locked", 24, [-20.20, 19.08, 14.61, -10.25]),
        ("unflagged", 22, [-2.13, 0.33, 1.13, 1.66]),
    ]:
        v = d[d["sample"] == name]
        assert len(v) == n
        np.testing.assert_allclose([v[c].sum() for c in v.dtype.names[2:]], target, atol=0.005)
    np.testing.assert_allclose(
        velocity_checks(),
        [
            [-3.09, 2.13, 0.92, 0.71],
            [1.11, 0.90, 2.18, 0.21],
            [8.06, 2.43, 8.24, 0.93],
            [6.72, 1.80, 4.63, 0.33],
            [7.02, 1.76, 3.29, 0.17],
        ],
        atol=0.005,
    )
    return len(primaries), len(stacks)


if __name__ == "__main__":
    print("Absolute and detrended squared separation, then local chi squares", extrapolation())
    print("Faster cadence N, sectors, scale, SE, then 1800 s N and rms", cadence())
    print("L and B in seconds, q_L, q_B, f in solar units, fractional gain", mass_ratios())
    print("Table 4 changes in cost, 27/8-date differences, 8 with a differential June step", velocity_checks())
    print("Free orbit P, e, tau, omega, L, chi square and local errors for P, e, tau, omega")
    print("Then largest forecast and covariance differences in s and s^2", refit_ellipse())
    print("Primary and secondary score counts", check())
