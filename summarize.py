"""Print CSV means for the last third of each run's logged time span."""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path


def summarize(folder):
    cfg = json.loads((folder / "config.json").read_text())
    with (folder / "history.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No logged steps in {folder}")
    start, end = float(rows[0]["t"]), float(rows[-1]["t"])
    tail = [row for row in rows if float(row["t"]) >= (start + 2 * end) / 3]

    def mean(key, scale=1):
        values = [float(row[key]) * scale for row in tail]
        return statistics.fmean(values) if all(map(math.isfinite, values)) else ""

    mat = cfg["material"]
    speed = cfg["flow"]["inlet_speed"] * mat["W0"] / mat["tau_0"]
    return dict(run=folder.name, seed=cfg["domain"]["seed"],
                inlet_m_s=speed if cfg["physics"]["flow"] else 0,
                last_step=rows[-1]["step"], samples=len(tail),
                tip_T=mean("tip_T"), arms=mean("arms"),
                spacing_um=mean("spacing", mat["W0"] * 1e6),
                c_min=mean("c_min"), c_max=mean("c_max"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    results = [summarize(folder) for folder in parser.parse_args().folders]
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)
