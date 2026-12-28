# SPDX-FileCopyrightText: 2026 Sepehr Karimi
# SPDX-License-Identifier: MIT

"""Fixed-orbit, signed secondary profiles on the 30-second grid."""

import csv
import gzip
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "secondary" / "profiles.csv.gz"
GROUP = {58, 59, 60, 73, 74, 75, 76}


def read(sample):
    with gzip.open(DATA, "rt", encoding="utf8") as f:
        rows = csv.reader(f)
        grid = np.array(next(rows)[7:], float)
        a = [r for r in rows if r[0] == sample]

    def field(k):
        keep = [r for r in a if r[6] == k]
        return np.array([r[1:6] for r in keep], float), np.array([r[7:] for r in keep], float)

    meta, u = field("U")
    other, info = field("I")
    np.testing.assert_array_equal(meta, other)
    assert np.all(info > 0) and np.isfinite(u).all()
    np.testing.assert_array_equal(grid, np.arange(-2400, 2401, 30))
    return grid, meta, u, info


def curves(sample):
    grid, meta, u, info = read(sample)
    selected = np.isin(meta[:, 0], list(GROUP))
    affected = np.isin(meta[:, 1], [11.5, 199.5])
    assert sorted(meta[affected, 0]) == [58, 76]
    for use in (~selected, selected, selected & ~affected):
        # One common depth per curve. Preserve all negative contributions in the sum.
        score = np.maximum(0, u[use].sum(axis=0)) ** 2 / info[use].sum(axis=0)
        yield grid, score - score.max(), int(use.sum())


def check():
    for sample, counts, peaks in [
        ("archive", [308, 64, 62], [-90, 510, 420]),
        ("box", [316, 66, 64], [-90, 720, 540]),
    ]:
        result = [(n, int(x[y.argmax()])) for x, y, n in curves(sample)]
        assert result == list(zip(counts, peaks, strict=True))
        print(sample, "fixed-trajectory (N, peak in s), other, selected, after omissions", result)


if __name__ == "__main__":
    check()
