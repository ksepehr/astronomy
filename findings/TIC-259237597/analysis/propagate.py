# SPDX-FileCopyrightText: 2026 Sepehr Karimi
# SPDX-License-Identifier: MIT

"""Reintegrate the archived states. No orbit is refitted to measured eclipse times.

The two C99 kernels preserve the observation conventions at the time of each test.
Both have the same 6th order symmetric Newtonian integrator. The second also
models precession and solves for separate emission times. Distances are au,
times TDB days and masses nominal solar masses. Positive z points away from us.
"""

import ctypes as ct
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from verify import TABLES, covariance, read, windows

D = 86400.0
C = 173.14463267424034  # au/day
G = 0.00029591220819207774  # au^3 per nominal solar mass per day^2
REF = 58459.4  # BJD_TDB minus 2400000
SOURCE = Path(__file__).resolve().parent


@lru_cache(maxsize=2)
def kernel(kind):
    if kind not in ("early", "retarded"):
        raise ValueError(kind)
    with TemporaryDirectory() as work:
        lib = Path(work) / "orbit.so"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-std=c99",
                "-ffp-contract=off",
                "-fPIC",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                str(SOURCE / (kind + ".c")),
                "-lm",
                "-o",
                str(lib),
            ],
            check=True,
        )
        code = ct.CDLL(str(lib))
    a = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    code.conjunctions.argtypes = [a, a, ct.c_double, ct.c_int, ct.c_double, a]
    code.conjunctions.restype = ct.c_int
    return code


def trajectory(row):
    """The returned row index is 2*(cycle+480), including half-integer cycles."""
    q = np.array([row[f"q{i}"] for i in range(13)], float)
    m = np.array([row["mass_A"], row["mass_B"], q[12]])
    dt = 322.0 / row["steps"]  # step denominator uses a fixed numerical scale
    kind = "early" if row["stage"] in ("shape8", "absolute28") else "retarded"
    mu = G * m
    if kind == "retarded":
        gm = G * sum(m[:2])
        a = np.cbrt(gm * (q[1] / (2 * np.pi)) ** 2)
        e2 = q[2] ** 2 * (1 - q[3] ** 2) + q[3] ** 2
        f = (1 + 1.5 * e2 + 0.125 * e2**2) / (1 - e2) ** 5
        rate = 360 * 365.25 / q[1]
        mu = np.r_[mu, 3 * gm / C**2, a**5 * row["aps"] / (15 * f * rate)]
    result = []
    for sign, count in [(-1, 961), (1, 651)]:
        out = np.empty((count, 14))
        if kernel(kind).conjunctions(q, mu, sign * dt, count, C, out) != count:
            raise ArithmeticError("Incomplete conjunction sequence")
        result.append(out)
    x = np.vstack([result[0][:0:-1], result[1]])
    if not ((x[::2, 1] > 0).all() and (x[1::2, 1] < 0).all()):
        raise ArithmeticError("Unexpected eclipse order")
    return REF + q[0] + x[:, 0], x


def compare(name, expected, result, tolerance=0.01):
    largest = np.max(np.abs(expected - result))
    print(f"{name:30s} max |difference| {largest:.6f} s")
    np.testing.assert_allclose(expected, result, atol=tolerance, rtol=0)


def index(n):
    i = np.rint(2 * n).astype(int) + 960
    np.testing.assert_array_equal(i / 2 - 480, n)
    if min(i) < 0 or max(i) > 1610:
        raise ValueError("Cycle outside integration")
    return i


def check():
    states = {r["stage"]: r for r in read("orbits/states")}
    p = read("first", TABLES)
    a, v = trajectory(states["shape8"])
    use = index(p["n"])
    compare("Eight-sector waveform", p["model_s"], (a[use] - p["window"]) * D)
    compare("Eight-sector path delay", p["delay_s"], v[use, 5] * D / C)
    for n, stage, col in [(28, "absolute28", "base_rgb_m000"), (4, "absolute4", "direct")]:
        p, pred = windows(n)
        a, _ = trajectory(states[stage])
        compare(f"{n}-sector waveform", pred[col], (a[index(p["n"])] - p["window"]) * D)

    p = read("primary", TABLES)
    i = index(p["n"])
    a, _ = trajectory(states["fit_direct"])
    compare("Epoch fit, all 363 primaries", np.zeros(len(p)), (a[i] - p["fit"]) * D)

    # Remove the GLS line on the same cycles for the total, path, internal
    # propagation and geometric terms of the retrospective catalogue fit.
    design = np.column_stack([np.ones(len(p)), p["n"] / 250])
    xtw = np.linalg.solve(covariance(p), design).T
    projector = np.linalg.solve(xtw @ design, xtw)
    for row in read("components"):
        name = row["label"]
        a, v = trajectory(states[name])
        path = v[i, 5] * D / C
        inner = v[i, 4] * D - path
        total = (a[i] - p["window"]) * D
        raw = np.column_stack([total, path, inner, total - inner - path])
        detrended = raw - design @ (projector @ raw)
        rms = np.sqrt(np.mean(detrended**2, axis=0))
        print(name, "total, path, inner delay and geometric rms (s)", np.round(rms, 3))
        expected = [row[k + "_rms"] for k in ("total", "path", "inner", "geometric")]
        np.testing.assert_allclose(rms, expected, atol=0.002, rtol=0)


if __name__ == "__main__":
    check()
