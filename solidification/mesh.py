"""Rectangle mesh, refined again from the coarse mesh at every update."""

import numpy as np
from dolfinx import mesh
from scipy.spatial import cKDTree


def gather(comm, array):
    """Concatenate a local array from all processes on every process."""
    return np.concatenate(comm.allgather(array))


def refined_mesh(comm, cfg, interface, steep=None):
    """Refine cells near the interface points and cells containing steep points."""
    d, m = cfg.domain, cfg.mesh
    cells_y = round(m.coarse_cells * d.Ly / d.Lx)
    msh = mesh.create_rectangle(
        comm, [(0.0, 0.0), (d.Lx, d.Ly)], (m.coarse_cells, cells_y)
    )
    interface_tree = cKDTree(interface)
    steep_tree = cKDTree(steep) if steep is not None and len(steep) else None

    for _ in range(m.levels):
        topology = msh.topology
        topology.create_entities(1)
        topology.create_connectivity(2, 1)
        topology.create_connectivity(1, 2)
        cells = np.arange(topology.index_map(2).size_local, dtype=np.int32)
        middle = mesh.compute_midpoints(msh, 2, cells)[:, :2]
        size = msh.h(2, cells)
        marked = interface_tree.query(middle)[0] < m.band + size
        if steep_tree is not None:
            marked |= steep_tree.query(middle)[0] < size
        edges = mesh.compute_incident_entities(topology, cells[marked], 2, 1)
        # By default refined cells stay on the process of their parent, which
        # overloads the processes that hold the interface.
        msh = mesh.refine(
            msh,
            edges,
            partitioner=mesh.create_cell_partitioner(mesh.GhostMode.none, 2),
            option=mesh.RefinementOption.none,
        )[0]
    return msh


def initial_mesh(comm, cfg):
    d = cfg.domain
    x = np.linspace(0, d.Lx, 4 * cfg.mesh.coarse_cells + 1)
    return refined_mesh(
        comm, cfg, np.column_stack([x, np.full_like(x, d.solid_height)])
    )


def mesh_size(msh):
    """Smallest and largest triangle leg (longest edge / sqrt(2))."""
    cells = np.arange(msh.topology.index_map(2).size_local, dtype=np.int32)
    size = gather(msh.comm, msh.h(2, cells)) / np.sqrt(2)
    return size.min(), size.max(), size.size
