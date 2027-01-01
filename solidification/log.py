"""Log of one run. Everything goes to log.txt and to the screen."""

import json
import logging
import platform
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import dolfinx
import petsc4py

RULE = "=" * 100


def open_log(folder, comm, title):
    """Write to `folder`/log.txt. Only the first MPI process writes."""
    log = logging.getLogger("solidification")
    log.setLevel(logging.INFO)
    log.propagate = False
    log.handlers.clear()
    if comm.rank != 0:
        log.addHandler(logging.NullHandler())
        return log
    Path(folder).mkdir(parents=True, exist_ok=True)
    for handler in (
        logging.FileHandler(Path(folder) / "log.txt", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ):
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
    log.info(
        "\n%s\n%s   %s   MPI processes: %d\n%s",
        RULE,
        title,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        comm.size,
        RULE,
    )
    log.info(
        "command   python %s\nmachine   %s, Python %s, DOLFINx %s, PETSc4py %s",
        " ".join(sys.argv),
        platform.platform(),
        platform.python_version(),
        dolfinx.__version__,
        petsc4py.__version__,
    )
    return log


def write_block(log, title, values):
    """Aligned list of names and values."""
    log.info("\n%s", title)
    for name, value in values.items():
        text = f"{value:.6g}" if isinstance(value, float) else str(value)
        log.info("  %-32s %s", name, text)


def save_config(cfg):
    """All inputs of the run in config.json, next to log.txt."""
    text = json.dumps(asdict(cfg), indent=2)
    (Path(cfg.output.folder) / "config.json").write_text(text, encoding="utf-8")


def write_config(log, cfg):
    switches = asdict(cfg.physics)
    write_block(
        log, "PHYSICS", {k: "on" if v else "off" for k, v in switches.items()}
    )
    for name in ("material", "flow", "domain", "mesh", "solver"):
        write_block(log, name.upper(), asdict(getattr(cfg, name)))


class Table:
    """Fixed-width table. The header repeats every 20 rows."""

    def __init__(self, log, columns):
        self.log, self.columns, self.rows = log, columns, 0

    def write(self, values):
        if self.rows % 20 == 0:
            self.log.info(
                "\n%s", " ".join(f"{name:>10}" for name in self.columns)
            )
        self.rows += 1
        cells = []
        for name in self.columns:
            value = values[name]
            cells.append(
                f"{value:>10.3e}" if isinstance(value, float) else f"{value:>10}"
            )
        self.log.info(" ".join(cells))
