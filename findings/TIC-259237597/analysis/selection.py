# SPDX-FileCopyrightText: 2026 Sepehr Karimi
# SPDX-License-Identifier: MIT

"""Reproduce the paired-run control for the main extraction after two exclusions.

Data-dependent search on the 41 observed sectors. The benchmark is conditional
on the grid, noise choices, extraction, depth, event mask and timing solution.
It is neither a survey-wide p-value nor a probability for the association.
"""

import csv
import gzip

import numpy as np
from profiles import DATA, read

DRAWS = 16384
SEED = 259237597


def inputs():
    with gzip.open(DATA.with_name("noise.csv.gz"), "rt", encoding="utf8") as f:
        rows = csv.reader(f)
        lags = np.array(next(rows)[3:], int)
        a = list(rows)
    sectors = np.unique([int(row[0]) for row in a])
    assert len(sectors) == 41

    def block(k, n):
        b = [r for r in a if r[1] == k]
        np.testing.assert_array_equal(np.array([r[0] for r in b], int), np.repeat(sectors, n))
        np.testing.assert_array_equal(np.array([r[2] for r in b], int), np.tile(np.arange(n), 41))
        return np.array([r[3:] for r in b], float).reshape(len(sectors), n, -1)

    obs, root, off = block("real", 1)[:, 0], block("root", 51), block("noise", 18)
    grid, meta, u, info = read("archive")
    # The lag search uses a fixed 513 ppm depth, unlike the profiled depth in the figure.
    idx = np.searchsorted(grid, lags)
    np.testing.assert_array_equal(grid[idx], lags)
    keep = ~np.isin(meta[:, 1], [11.5, 199.5])
    q = 2 * 513 * u[:, idx] - 513**2 * info[:, idx]
    valid = (sectors[:, None] == meta[:, 0]) & keep[None, :]
    actual = valid @ q
    np.testing.assert_allclose(actual - actual[:, [25]], obs, atol=0.0003, rtol=0)
    # Freeze centres before the additional S76 deletion as in the original scan.
    t = np.array([meta[(meta[:, 0] == s) & (meta[:, 1] != 11.5), 2].mean() for s in sectors])
    return sectors, t, obs, root, off


def runs_and_pairs(sectors, t):
    runs = np.stack(
        [
            (sectors >= s) & (sectors < s + length)
            for length in range(1, 6)
            for s in sectors
            if np.count_nonzero((sectors >= s) & (sectors < s + length)) == length
        ]
    )
    centres = runs @ t / runs.sum(axis=1)
    i, j = np.where(np.abs(centres[None, :] - centres[:, None] - 418.22) < 42)
    ids, codes = np.unique(np.r_[i, j], return_inverse=True)
    runs = runs[ids]
    i, j = codes.reshape(2, -1)
    assert len(i) == 185 and not np.any(runs[i] & runs[j])
    chosen = np.flatnonzero(
        (runs[i] == np.isin(sectors, [58, 59, 60])).all(axis=1)
        & (runs[j] == np.isin(sectors, [73, 74, 75, 76])).all(axis=1)
    ).item()
    return runs, i, j, chosen


def gains(curves, runs, i, j):
    total = curves.sum(axis=1, keepdims=True)
    sums = runs.astype(curves.dtype) @ curves
    peak, k = sums.max(2), sums.argmax(2)
    alone = (total - sums).max(2)
    joint = sums[:, i] + sums[:, j]
    outside = total - joint
    b, kb = outside.max(2), outside.argmax(2)
    g1 = np.maximum(0, peak[:, i] + b - alone[:, j])
    g2 = np.maximum(0, peak[:, j] + b - alone[:, i])
    agree = (k[:, i] - kb) * (k[:, j] - kb) > 0
    return {
        "weaker": np.where(agree, np.minimum(g1, g2), 0.0),
        "pooled": joint.max(2) + b - total.max(2),
    }


def check():
    sectors, t, obs, root, off = inputs()
    runs, i, j, chosen = runs_and_pairs(sectors, t)
    score = gains(obs[None], runs, i, j)
    with DATA.with_name("search.csv").open(encoding="utf8") as f:
        expected = {(r["method"], r["statistic"]): r for r in csv.DictReader(f)}
    drift = -np.square(root).sum(1)
    for k, name in enumerate(("gaussian", "translated", "mirror")):
        rng = np.random.default_rng(SEED + 13 * k)
        hist = {key: [] for key in score}
        for _ in range(DRAWS // 64):
            if k == 0:
                z = rng.standard_normal((41, 64, 51))
                x = 2 * (z @ root).transpose(1, 0, 2) + drift
            elif k == 1:
                index = rng.integers(off.shape[1], size=(64, 41))
                x = off[np.arange(41), index] + drift
            else:
                x = np.where(rng.integers(2, size=(64, 41, 1)), obs, obs[:, ::-1])
            for kind, values in gains(x.astype(np.float32), runs, i, j).items():
                hist[kind].append(values.max(axis=1))
        numbers = []
        for kind, ref in score.items():
            maximum = np.concatenate(hist[kind])
            threshold = ref[0, chosen] if kind == "weaker" else ref.max()
            count = int(np.sum(maximum >= threshold - 0.0002))
            column = "exceed_selected" if kind == "weaker" else "exceed_best"
            if abs(count - int(expected[(name, kind)][column])) > 2:
                raise ValueError((name, kind, count))
            numbers.append(f"{kind} {count}/{DRAWS} ({100 * count / DRAWS:.2f}%)")
        print("185-pair scan", name, *numbers)


if __name__ == "__main__":
    check()
