"""Fields, boundary conditions and solvers on one mesh."""

import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import default_scalar_type, fem
from mpi4py import MPI

from .mesh import gather
from .solver import NewtonSolver
from .weak_forms import (
    frozen_temperature,
    navier_stokes,
    phase_field,
    solute,
)


class Problem:
    """Holds (phi, U) in `w` and (velocity, pressure) in `s`.

    `w_0` and `s_0` are the values at the previous time step.
    """

    def __init__(self, msh, cfg):
        self.mesh, self.cfg = msh, cfg
        self.dt = fem.Constant(msh, default_scalar_type(cfg.solver.dt))
        self.flow_dt = fem.Constant(msh, default_scalar_type(cfg.solver.dt))
        self.t = fem.Constant(msh, default_scalar_type(0.0))  # end of the step

        cell = msh.basix_cell()
        p1 = element("Lagrange", cell, 1)
        p2 = element("Lagrange", cell, 2, shape=(2,))
        W = fem.functionspace(msh, mixed_element([p1, p1]))
        X = fem.functionspace(msh, mixed_element([p2, p1]))
        self.w, self.w_0 = fem.Function(W), fem.Function(W)
        self.s, self.s_0 = fem.Function(X), fem.Function(X)

        self.scalar_space, self.phi_dofs = W.sub(0).collapse()
        self.U_dofs = W.sub(1).collapse()[1]
        self.velocity_space, self.velocity_dofs = X.sub(0).collapse()
        self.nodes = self.scalar_space.tabulate_dof_coordinates()[:, :2]
        self.owned = self.scalar_space.dofmap.index_map.size_local

        self.phase_solver = self._phase_solver(W)
        self.flow_solver = self._flow_solver(X) if cfg.physics.flow else None

    @property
    def solvers(self):
        return [s for s in (self.phase_solver, self.flow_solver) if s is not None]

    def _phase_solver(self, W):
        mat, physics = self.cfg.material, self.cfg.physics
        phi, U = ufl.split(self.w)
        phi_0, U_0 = ufl.split(self.w_0)
        velocity = ufl.split(self.s_0)[0]
        v, q = ufl.TestFunctions(W)
        y = ufl.SpatialCoordinate(self.mesh)[1]
        domain = self.cfg.domain
        self.solidus = (
            domain.solid_height - domain.start_temperature * mat.thermal_length
        )
        theta = frozen_temperature(y, self.t, self.solidus, mat)
        normal = ufl.FacetNormal(self.mesh)

        phase = phase_field(
            phi, phi_0, U, velocity, theta, v, self.dt, mat, physics
        )
        concentration = solute(
            U, U_0, phi, phi_0, velocity, normal, q, self.dt, mat, physics
        )
        terms = {f"phi.{k}": f for k, f in phase.items()}
        terms |= {f"U.{k}": f for k, f in concentration.items()}
        return NewtonSolver("phase", terms, self.w, [], self.cfg.solver)

    def _flow_solver(self, X):
        cfg = self.cfg
        u, p = ufl.split(self.s)
        u_0 = ufl.split(self.s_0)[0]
        phi = ufl.split(self.w)[0]
        v, q = ufl.TestFunctions(X)
        terms = navier_stokes(
            u, p, u_0, phi, v, q, self.flow_dt, cfg.material, cfg.flow, cfg.physics
        )

        # Inlet on the left, no slip at the bottom. The top moves with the liquid
        # in a shear flow and is a fixed wall otherwise. The right side is a free
        # outlet: nu*du/dn - p*n = 0 is the natural condition.
        V = X.sub(0)
        self.inlet = fem.Function(self.velocity_space)
        no_slip = fem.Function(self.velocity_space)
        lid = fem.Function(self.velocity_space)
        lid_speed = cfg.flow.inlet_speed if cfg.flow.shear else 0.0
        lid.interpolate(lambda x: np.vstack([0 * x[0] + lid_speed, 0 * x[0]]))
        Ly = cfg.domain.Ly

        def dofs(marker):
            return fem.locate_dofs_geometrical((V, self.velocity_space), marker)

        left = dofs(lambda x: np.isclose(x[0], 0.0))
        bottom = dofs(lambda x: np.isclose(x[1], 0.0))
        top = dofs(lambda x: np.isclose(x[1], Ly))
        bcs = [
            fem.dirichletbc(self.inlet, left, V),  # first, the walls win at corners
            fem.dirichletbc(no_slip, bottom, V),
            fem.dirichletbc(lid, top, V),
        ]
        return NewtonSolver("flow", terms, self.s, bcs, cfg.solver)

    # Values at mesh nodes

    @property
    def phi(self):
        return self.w.x.array[self.phi_dofs]

    @property
    def U(self):
        return self.w.x.array[self.U_dofs]

    @property
    def velocity(self):
        return self.s.x.array[self.velocity_dofs].reshape(-1, 2)

    def height(self, level):
        """Largest y where phi > level."""
        inside = self.phi[: self.owned] > level
        y = self.nodes[: self.owned, 1][inside]
        return self.mesh.comm.allreduce(y.max(initial=0.0), op=MPI.MAX)

    # Time stepping

    def set_initial_conditions(self):
        d = self.cfg.domain
        x, y = self.nodes.T
        # Random sum of cosines, the same on every process and mesh.
        modes = np.arange(1, int(2 * d.Lx / d.perturbation_wavelength) + 1)
        weights = np.random.default_rng(d.seed).standard_normal(len(modes))
        wave = weights @ np.cos(np.pi * np.outer(modes, x) / d.Lx)
        wave *= np.sqrt(2 / len(modes))
        front = d.solid_height + d.perturbation_amplitude * wave
        self.w.x.array[self.phi_dofs] = np.tanh((front - y) / np.sqrt(2))
        self.w.x.array[self.U_dofs] = self.cfg.material.U_initial
        self.w.x.scatter_forward()
        self.commit()

    def solve(self, with_flow):
        """Solve phi and U with the old velocity, then the flow with the new phi."""
        self.phase_solver.solve()
        if with_flow:
            top = self.height(-0.99)
            speed, Ly = self.cfg.flow.inlet_speed, self.cfg.domain.Ly

            def profile(x):
                shape = 1.0
                if self.cfg.flow.shear:
                    shape = (x[1] - top) / (Ly - top)
                return np.vstack([np.where(x[1] > top, speed * shape, 0.0), 0 * x[1]])

            self.inlet.interpolate(profile)
            self.inlet.x.scatter_forward()
            self.flow_solver.solve()

    def commit(self):
        self.w_0.x.array[:] = self.w.x.array
        self.s_0.x.array[:] = self.s.x.array

    def restore(self):
        self.w.x.array[:] = self.w_0.x.array
        self.s.x.array[:] = self.s_0.x.array

    # Mesh adaptation

    def interface_points(self):
        near = np.abs(self.phi[: self.owned]) < 0.95
        return gather(self.mesh.comm, self.nodes[: self.owned][near])

    def steep_points(self):
        """Centers of the cells with the steepest U and velocity."""
        Q = fem.functionspace(self.mesh, ("DG", 0))
        owned = Q.dofmap.index_map.size_local
        centers = gather(
            self.mesh.comm, Q.tabulate_dof_coordinates()[:owned, :2]
        )
        selected = np.zeros(len(centers), dtype=bool)
        for field in (ufl.split(self.w)[1], ufl.split(self.s)[0]):
            g = ufl.grad(field)
            size = fem.Function(Q)
            size.interpolate(
                fem.Expression(
                    ufl.sqrt(ufl.inner(g, g)), Q.element.interpolation_points
                )
            )
            values = gather(self.mesh.comm, size.x.array[:owned])
            if values.max() > 1e-10:
                limit = np.percentile(values, self.cfg.mesh.gradient_percentile)
                selected |= values > limit
        return centers[selected]

    def copy_from(self, other):
        """Interpolate the solution of a problem on another mesh."""
        _interpolate(other.w, self.w)
        _interpolate(other.s, self.s)
        self.commit()


def _interpolate(source, target):
    topology = target.function_space.mesh.topology
    index_map = topology.index_map(topology.dim)
    cells = np.arange(index_map.size_local + index_map.num_ghosts, dtype=np.int32)
    for i in range(2):
        old = source.sub(i).collapse()
        V, dofs = target.function_space.sub(i).collapse()
        new = fem.Function(V)
        data = fem.create_interpolation_data(
            V, old.function_space, cells, padding=1e-8
        )
        new.interpolate_nonmatching(old, cells, data)
        new.x.scatter_forward()
        target.x.array[dofs] = new.x.array
    target.x.scatter_forward()
