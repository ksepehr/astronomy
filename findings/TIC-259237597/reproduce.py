# SPDX-FileCopyrightText: 2026 Sepehr Karimi
# SPDX-License-Identifier: MIT

"""Run the paper's numerical checks from the extracted directory, without network access."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def integrity():
    count = 0
    for row in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name = row.split("  ", 1)
        file = (ROOT / name).resolve()
        if ROOT not in file.parents or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError("Missing or changed file " + name)
        count += 1
    print("Verified", count, "packaged files", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--no-compiler", action="store_true", help="Omit the C99 orbit reintegrations")
    p.add_argument("--skip-hashes", action="store_true", help="Use for a modified working copy")
    p.add_argument(
        "--build",
        action="store_true",
        help="Also regenerate figures and paper with cached TeX resources",
    )
    args = p.parse_args()
    if not args.skip_hashes:
        integrity()
    with TemporaryDirectory() as temp:
        env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
            MKL_NUM_THREADS="1",
            MPLBACKEND="Agg",
            MPLCONFIGDIR=temp,
            SOURCE_DATE_EPOCH="1798070400",
        )

        def run(file):
            print("\nRunning", file, flush=True)
            subprocess.run(
                [sys.executable, "-B", "-W", "error", file], cwd=ROOT, env=env, check=True
            )

        run("tables/check.py")
        run("analysis/verify.py")
        run("analysis/evidence.py")
        if not args.no_compiler:
            run("analysis/propagate.py")
        else:
            print("Skipped orbit integration by request", flush=True)
        run("analysis/selection.py")
        if args.build:
            run("analysis/plots.py")
            run("analysis/forecast_card.py")
            subprocess.run(
                [
                    "tectonic",
                    "-Z",
                    "deterministic-mode",
                    "--only-cached",
                    "--outdir",
                    temp,
                    "paper.tex",
                ],
                cwd=ROOT / "paper",
                env=env,
                check=True,
            )
            target = ROOT / "output/pdf/TIC_259237597.pdf"
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(Path(temp) / "paper.pdf", target)
            print("Rebuilt", target.name, flush=True)
    print("\nAll requested checks passed.")


if __name__ == "__main__":
    main()
