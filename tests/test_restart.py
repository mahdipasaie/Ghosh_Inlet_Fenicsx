"""Compare a resumed adaptive run with the uninterrupted solution."""
import logging
from dataclasses import replace

import numpy as np
from mpi4py import MPI

from solidification.simulation import Simulation
from solidification.verification import small_config


def test_restart(tmp_path):
    comm = MPI.COMM_WORLD
    folder = comm.bcast(tmp_path if comm.rank == 0 else None)
    cfg = small_config()
    cfg = replace(cfg, mesh=replace(cfg.mesh, coarse_cells=7, levels=1, interval=2),
                  output=replace(cfg.output, folder=str(folder)),
                  solver=replace(cfg.solver, flow_interval=5))
    log = logging.getLogger("restart")
    original = Simulation(cfg, comm, log, checkpoint_every=2)
    for _ in range(2):
        original.advance()
        original.accept()
    original.adapt_mesh()
    resumed = Simulation(cfg, comm, log, restart=folder / "checkpoint.npz")
    for sim in (original, resumed):
        sim.advance()
        sim.accept()
    assert original.t == resumed.t and resumed.step_number == 3
    for key, value in original.measured.items():
        np.testing.assert_allclose(resumed.measured[key], value, atol=1e-10, rtol=1e-9)
    for key in ("w", "s"):
        np.testing.assert_allclose(getattr(original.problem, key).x.array,
                                   getattr(resumed.problem, key).x.array, atol=1e-9)
