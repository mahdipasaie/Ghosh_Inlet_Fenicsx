"""Run or verify the solidification model. See `python main.py --help`."""

import argparse
import sys
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path

from mpi4py import MPI

from solidification.config import Config, Physics
from solidification.log import open_log
from solidification.simulation import Simulation
from solidification.verification import verify


def with_value(cfg, text):
    """Apply one `section.name=value`, for example `domain.seed=1`."""
    try:
        path, value = text.split("=")
        section, name = path.split(".")
        old = getattr(getattr(cfg, section), name)
        if isinstance(old, bool):
            new = {"true": True, "false": False}[value.lower()]
        else:
            new = type(old)(value)
        return replace(cfg, **{section: replace(getattr(cfg, section), **{name: new})})
    except (ValueError, AttributeError, KeyError, TypeError) as error:
        raise SystemExit(f"--set {text}: use section.name=value from config.py") from error


def main():
    switches = [f.name for f in fields(Physics)]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check the weak forms")
    parser.add_argument("--steps", type=int, help="maximum number of time steps")
    parser.add_argument("--restart", help="path to checkpoint.npz")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="save after this many steps, aligned to adaptive mesh updates")
    parser.add_argument("--name", help="added to the name of the run folder")
    parser.add_argument("--output", help="folder that holds all runs")
    parser.add_argument("--on", nargs="+", default=[], choices=switches)
    parser.add_argument("--off", nargs="+", default=[], choices=switches)
    parser.add_argument(
        "--set", nargs="+", default=[], metavar="SECTION.NAME=VALUE", dest="values"
    )
    args = parser.parse_args()

    cfg = Config()
    changes = {name: True for name in args.on} | {name: False for name in args.off}
    cfg = replace(cfg, physics=replace(cfg.physics, **changes))
    for text in args.values:
        cfg = with_value(cfg, text)

    # Every run gets its own folder, the same one on every process.
    comm = MPI.COMM_WORLD
    stamp = comm.bcast(datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    label = args.name or ("verify" if args.verify else "run")
    folder = Path(args.output or cfg.output.folder) / f"{stamp}_{label}"
    cfg = replace(cfg, output=replace(cfg.output, folder=str(folder)))

    title = "VERIFICATION" if args.verify else "SIMULATION"
    log = open_log(folder, comm, title)
    try:
        if args.verify:
            return 0 if verify(log, comm) else 1
        Simulation(cfg, comm, log, args.restart, args.checkpoint_every).run(args.steps)
        return 0
    except Exception:
        log.exception("\nRUN FAILED")
        raise


if __name__ == "__main__":
    sys.exit(main())
