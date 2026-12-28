# SPDX-FileCopyrightText: 2026 Sepehr Karimi
# SPDX-License-Identifier: MIT

"""Repeat a documented roster check on a local table or the listed ZIP.

No network calls. Supply the row name in data/checks/prior_work.csv followed by
the local filename. A ZIP is read in memory and only the specified member is used.
"""

import argparse
import csv
import hashlib
import io
import math
import re
import zipfile
from pathlib import Path

INDEX = Path(__file__).resolve().parents[1] / "data/checks/prior_work.csv"
RA, DEC = 292.9784454, 69.2719695
IDENTIFIER = re.compile(
    r"(?<!\d)(?:259237597|2261505172761087872|4444[- _]0?1116[- _]1|"
    r"19315480[+ ]6916194|797[- ]027563)(?!\d)"
)


def distance(ra, dec):
    """Great-circle separation in arcseconds."""
    a, b, c = map(math.radians, (ra - RA, dec - DEC, DEC))
    x = math.sin(b/2)**2 + math.cos(c) * math.cos(b+c) * math.sin(a/2)**2
    return 7200 * math.degrees(math.asin(math.sqrt(max(0.0, min(1.0, x)))))


def value(row, name):
    try:
        return float(row.get(name, ""))
    except (TypeError, ValueError):
        return math.nan


def audit(meta, raw):
    name = meta["name"]
    viz = name == "Czavalinga"
    text = raw.decode("utf-8-sig")
    lines = (s for s in io.StringIO(text) if s.strip() and not s.startswith("#"))
    reader = csv.DictReader(lines, delimiter="\t" if viz else ",")
    if viz:
        next(reader)  # units
        next(reader)  # rules
    elif name == "Tey_control":
        if next(reader)["Period"] != "days":
            raise ValueError("Expected the Tey units record")
    pos, pairs, rows, hits, canonical = [], [], 0, 0, []
    for row in reader:
        rows += 1
        hits += int(any(IDENTIFIER.search(str(v)) for v in row.values()))
        if viz:
            canonical.append("\t".join(row[k].strip() for k in
                                       ("GaiaDR3", "RA_ICRS", "DE_ICRS", "binPer", "Per")))
        ra, dec = value(row, meta["ra"]), value(row, meta["dec"])
        if math.isfinite(ra) and math.isfinite(dec):
            pos.append(distance(ra, dec))
        a, b = value(row, meta["inner"]), value(row, meta["outer"])
        if math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0:
            pairs.append((a, b))
    narrow = sum(abs(b - 418.05) < 3 and min(abs(a/2.52786 - h)
                 for h in (0.5, 1, 2)) < 0.002 for a, b in pairs)
    aliases = sum(min(abs(a/(2.527531*h) - 1) for h in (0.5, 1, 2)) <= 0.005
                  and min(abs(b/(418.04973484*h) - 1) for h in (0.5, 1, 2)) <= 0.02
                  for a, b in pairs)
    return {
        "rows": str(rows),
        "id_rows": str(hits),
        "sky_rows": str(len(pos)),
        "sky_min_arcsec": f"{min(pos):.3f}" if pos else "",
        "period_rows": str(len(pairs)),
        "period_pairs": str(narrow) if pairs else "",
        "broad_pairs": str(aliases) if pairs else "",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "columns_sha256": hashlib.sha256(
            ("\n".join(sorted(canonical)) + "\n").encode("utf-8")
        ).hexdigest() if viz else "",
    }


def main():
    with INDEX.open(encoding="utf-8", newline="") as f:
        catalogue = {r["name"]: r for r in csv.DictReader(f)}
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("name", choices=sorted(catalogue))
    arg.add_argument("path", type=Path)
    opts = arg.parse_args()
    meta = catalogue[opts.name]
    if zipfile.is_zipfile(opts.path):
        with zipfile.ZipFile(opts.path) as z:
            raw = z.read(meta["member"])
    else:
        raw = opts.path.read_bytes()
    results = audit(meta, raw)
    for key, result in results.items():
        if result == meta[key]:
            continue
        if key == "sha256" and meta["columns_sha256"] == results["columns_sha256"] != "":
            print("VizieR file bytes differ. The selected columns match.")
            continue
        raise ValueError(f"{opts.name} {key} differs: {result!r} vs {meta[key]!r}")
    print(opts.name, results)


if __name__ == "__main__":
    main()
