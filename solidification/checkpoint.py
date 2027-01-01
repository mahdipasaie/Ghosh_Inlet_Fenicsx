"""Restart at a mesh update, where the next step always solves flow."""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .mesh import refined_mesh
from .problem import Problem


def settings(cfg):
    data = asdict(cfg)
    del data["output"]
    return json.dumps(data, sort_keys=True)


def fields(problem):
    for name, function, i in (("phi", problem.w, 0), ("U", problem.w, 1),
                              ("velocity", problem.s, 0), ("pressure", problem.s, 1)):
        space, dofs = function.function_space.sub(i).collapse()
        yield name, function, space, dofs


def save(sim, interface, steep):
    comm = sim.comm
    data = dict(settings=settings(sim.cfg), interface=interface, steep=steep,
                step=sim.step_number, t=sim.t, dt=sim.dt, flow_time=sim.flow_time)
    for name, f, space, dofs in fields(sim.problem):
        n = space.dofmap.index_map.size_local
        xy = space.tabulate_dof_coordinates()[:n, :2]
        values = f.x.array[dofs].reshape(-1, space.dofmap.index_map_bs)[:n]
        parts = comm.gather(np.column_stack((xy, values)), root=0)
        if comm.rank == 0:
            data[name] = np.concatenate(parts)
    error = None
    if comm.rank == 0:
        target = Path(sim.cfg.output.folder) / "checkpoint.npz"
        temp = target.with_suffix(".tmp.npz")
        try:
            np.savez(temp, **data)
            temp.replace(target)
        except OSError as exc:
            error = str(exc)
    error = comm.bcast(error)
    if error:
        raise OSError(error)
    sim.log.info("Checkpoint saved at step %d", sim.step_number)


def restore(sim, path):
    with np.load(path, allow_pickle=False) as data:
        if str(data["settings"]) != settings(sim.cfg):
            raise ValueError("Restart requires the original physics, domain, mesh and solver settings")
        mesh = refined_mesh(sim.comm, sim.cfg, data["interface"], data["steep"])
        problem = Problem(mesh, sim.cfg)
        for name, f, space, dofs in fields(problem):
            table = data[name]
            xy = space.tabulate_dof_coordinates()[:, :2]
            distance, index = cKDTree(table[:, :2]).query(xy)
            mismatch = (space.dofmap.index_map.size_global != len(table)
                        or distance.max(initial=0) > 1e-10)
            if sim.comm.allreduce(int(mismatch)):
                raise ValueError(f"Restart mesh mismatch for {name}")
            f.x.array[dofs] = table[index, 2:].ravel()
        problem.commit()
        sim.t = float(data["t"])
        sim.dt = float(data["dt"])
        sim.flow_time = float(data["flow_time"])
        sim.step_number = int(data["step"])
        problem.t.value = sim.t
        sim.problem = problem
        sim.log.info("Resumed step %d from %s", sim.step_number, path)
