# SPDX-FileCopyrightText: 2026 Sepehr Karimi
# SPDX-License-Identifier: MIT

"""Recompute the three primary timing comparisons and secondary stacks with NumPy.

Run this file with Python 3 and NumPy, even outside the analysis repository.
All offsets and formal time errors are in seconds. Covariances are in seconds squared.
The fit and residual columns in primary.csv are never used in the forecasting tests.
"""

from pathlib import Path

import numpy as np


def read(folder, name):
    return np.genfromtxt(folder / name, names=True, delimiter=",", ndmin=1)


def early(x):
    """Eight sector means. Remove an independent line from every waveform."""
    visits = []
    for s in np.unique(x["sector"]):
        k = x[x["sector"] == s]
        w = 1.0 / (k["se_s"] ** 2 + 125**2)
        a = np.column_stack([k[f] for f in ("n", "offset_s", "model_s", "delay_s")])
        visits.append([*np.average(a, axis=0, weights=w), np.sqrt(1 / w.sum() + 45**2)])
    n, y, model, delay, sd = np.array(visits).T
    scores = []
    for key, m, order in [
        ("base_rgb_m000", model, 1),
        ("ltte", delay, 1),
        ("line", 0, 1),
        ("quadratic", 0, 2),
    ]:
        r = (y - m) / sd
        h = np.vander(n, order + 1, increasing=True) / sd[:, None]
        b = np.linalg.lstsq(h, r, rcond=None)[0]
        q = np.sum((r - h @ b) ** 2)
        scores.append((8, key, q, None, None))
    return scores


def measurement(rows):
    """In the two absolute tests, local error floors replace addition in quadrature."""
    s = rows["sector"]
    return np.diag(np.maximum(125.0, rows["se_s"]) ** 2) + 45**2 * np.equal.outer(s, s)


def design(rows, clocks, model):
    n = rows["n"] / 250.0
    x = [np.ones(len(rows)), n]
    if model == "quadratic":
        x.append(n * n)
    if model == "light_free":
        x.append(clocks["kepler_ltte"] / 500.0)
    return np.column_stack(x)


def absolute(folder, batch, held):
    """Use the original predictive covariance. No fitting to held times."""
    if batch == 28:
        train, rows = held[np.isin(held["batch"], [0, 8])], held[held["batch"] == 28]
        pred, old = read(folder, "middle.csv"), read(folder, "training.csv")
        np.testing.assert_array_equal(train["n"], old["n"])
        models = pred.dtype.names[2:]
    elif batch == 4:
        rows = held[held["batch"] == 4]
        pred = read(folder, "last.csv")
        models = pred.dtype.names[1:]
        cov = read(folder, "last_cov.csv.gz")
    else:
        raise ValueError("Unknown batch")
    np.testing.assert_array_equal(rows["n"], pred["n"])
    v = measurement(rows)
    logv = 2 * np.log(np.diag(np.linalg.cholesky(v))).sum()
    scores = []
    for j, model in enumerate(models):
        r = rows["offset_s"] - pred[model]
        if batch == 28:
            x = design(train, old, model)
            h = design(rows, pred, model)
            precision = x.T @ np.linalg.solve(measurement(train), x)
            f = h @ np.linalg.solve(precision, h.T)
        else:
            g = cov[cov["index"] == j]
            np.testing.assert_array_equal(g["n"], rows["n"])
            f = np.column_stack([g[f"n{int(i)}"] for i in rows["n"]])
            np.testing.assert_allclose(f, f.T, atol=1e-7)
        chol = np.linalg.cholesky(v + f)
        q = np.sum(np.linalg.solve(chol, r) ** 2)
        d = q + 2 * np.log(np.diag(chol)).sum() - logv
        scores.append((batch, model, q, d, np.median(np.abs(r))))
    return scores


def secondary(x):
    """Use signed depth likelihoods at the assigned times, without lag fitting."""
    result = []
    for batch in (28, 4):
        for displaced in (0, 1):
            g = x[(x["batch"] == batch) & (x["displaced"] == displaced)]
            h = np.equal.outer(np.unique(g["sector"]), g["sector"])
            u, i = h @ g["U"], h @ g["I"]
            depth = u.sum() / i.sum()
            formal = 1 / np.sqrt(i.sum())
            group = np.linalg.norm(u - depth * i) / i.sum() * np.sqrt(len(i) / (len(i) - 1))
            result.append((batch, displaced, len(g), depth, formal, group, (u > 0).sum()))
    return result


def calculate(folder=None):
    if folder is None:
        folder = Path(__file__).resolve().parent
    first, series = read(folder, "first.csv"), read(folder, "primary.csv")
    ns = np.concatenate(
        [
            np.unique(g["sector"])
            for g in (first, series[series["batch"] == 28], series[series["batch"] == 4])
        ]
    )
    if len(ns) != 40 or len(np.unique(ns)) != 40 or 17 in ns or 57 in ns:
        raise ValueError("Sector partition")
    np.testing.assert_equal((len(first), len(series)), (69, 363))
    for t in (first, series):
        np.testing.assert_allclose(
            (t["observed"] - t["window"]) * 86400, t["offset_s"], atol=1e-4, rtol=0
        )
    p = early(first) + absolute(folder, 28, series) + absolute(folder, 4, series)
    return p, secondary(read(folder, "secondary.csv"))


if __name__ == "__main__":
    primary, stacks = calculate()
    print("New sectors  Model                      Q            D   Median abs (s)")
    for batch, m, q, d, med in primary:
        later = f"{d:12.4f}  {med:12.3f}" if d is not None else "    Fitted on sector means"
        print(f"{batch:>11d}  {m:<17} {q:10.4f} {later}")
    print("New sectors  Shifted     N   Depth (ppt)      Formal  By sector  Positive sectors")
    for batch, c, n, depth, err, group, k in stacks:
        print(f"{batch:>11d} {c:>8} {n:5d}  {depth:12.5f} {err:11.5f} {group:10.5f} {k:>9}")
