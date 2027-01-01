"""Checks that the weak forms are correct (method of manufactured solutions).

For each physics, a smooth exact solution is chosen and inserted in the strong
equation, written here by hand and independently of `weak_forms.py`. The
residual becomes a source term. If the weak form matches the strong equation,
the error falls at the theoretical rate when the mesh is refined: order 2 for
P1 fields and the pressure, order 3 for the P2 velocity.

The sensitivity column repeats the finest solve with the tested term switched
off in the weak form only. A ratio far above 1 proves the check can see it.
"""

from dataclasses import dataclass, replace
from math import log2, sqrt

import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import default_scalar_type, fem, mesh
from mpi4py import MPI

from .config import Config, Domain, Flow, Material, Mesh, Physics, Solver
from .simulation import Simulation
from .solver import NewtonSolver
from .weak_forms import (
    ds,
    dx,
    frozen_temperature,
    navier_stokes,
    phase_field,
    solute,
)

DT, TIME = 0.1, 0.1  # step size and time at the end of the step

BASE = Physics(
    anisotropy=False,
    solute=True,
    anti_trapping=False,
    thermal_gradient=False,
    flow=False,
    convection=False,
    solid_drag=False,
    buoyancy=False,
    advect_phase=False,
    advect_solute=False,
    solute_inflow=False,
)


def scaled_material():
    """Default material, with every optional term scaled to order one."""
    m = Material()
    return replace(
        m,
        viscosity=m.viscosity / m.nu,
        gravity=m.gravity / m.body_force,
        G=m.G * m.thermal_length / 2,
    )


MATERIAL = scaled_material()
FLOW = Flow(drag=10.0, drag_threshold=0.0, drag_sharpness=3.0)


@dataclass(frozen=True)
class Case:
    title: str
    equation: str  # phase, solute or flow
    switch: str | None = None  # the optional term under test

    @property
    def physics(self):
        if self.switch is None:
            return BASE
        changes = {"flow": True, self.switch: True}
        if self.switch == "solute_inflow":  # it is part of the advection
            changes["advect_solute"] = True
        return replace(BASE, **changes)


CASES = [
    Case("phase field", "phase"),
    Case("phase field + anisotropy", "phase", "anisotropy"),
    Case("phase field + thermal gradient", "phase", "thermal_gradient"),
    Case("phase field + advection", "phase", "advect_phase"),
    Case("solute", "solute"),
    Case("solute + anti-trapping", "solute", "anti_trapping"),
    Case("solute + advection", "solute", "advect_solute"),
    Case("solute + advection + inflow", "solute", "solute_inflow"),
    Case("Stokes flow", "flow"),
    Case("flow + convection", "flow", "convection"),
    Case("flow + solid drag", "flow", "solid_drag"),
    Case("flow + buoyancy", "flow", "buoyancy"),
]


# Exact solutions. The velocity is divergence free.


def exact_phi(x, t):
    return 0.4 * ufl.sin(x[0] + 0.5 * x[1] + t) + 0.3 * x[1] - 0.2


def exact_U(x, t):
    return 0.3 * ufl.cos(x[0] - x[1] + t) - 0.2


def exact_velocity(x, t):
    c = 0.3 * ufl.cos(x[0] + 2 * x[1] + t)
    # A transverse shear keeps divergence zero and makes convection nonzero.
    return ufl.as_vector((2 * c + 0.3 * ufl.sin(x[1] + t), -c))


def exact_pressure(x):
    return ufl.sin(x[0]) * ufl.cos(x[1])


# Strong equations


def strong_phase(phi, phi_0, U, velocity, theta, physics):
    """tau dphi/dt = div(W^2 grad phi + anisotropic flux) + reaction."""
    mat = MATERIAL
    W, flux = 1.0, ufl.as_vector((0.0, 0.0))
    if physics.anisotropy:
        # Written with the interface angle instead of grad(phi) components:
        # W = 1 + e cos(4 a), flux = W W'(a) (-dphi/dy, dphi/dx).
        px, py = phi_0.dx(0), phi_0.dx(1)
        angle = ufl.atan2(py, px)
        W = 1 + mat.epsilon_4 * ufl.cos(4 * angle)
        slope = -4 * mat.epsilon_4 * ufl.sin(4 * angle)
        flux = W * slope * ufl.as_vector((-py, px))
    tau, drive = W**2, U
    if physics.thermal_gradient:
        tau = tau * (1 - (1 - mat.k_eq) * theta)
        drive = U + theta
    left = tau * (phi - phi_0) / DT
    if physics.advect_phase:
        left += tau * (velocity[0] * phi.dx(0) + velocity[1] * phi.dx(1))
    reaction = phi - phi**3 - mat.lamda * (1 - phi**2) ** 2 * drive
    return left - ufl.div(W**2 * ufl.grad(phi) + flux) - reaction


def strong_solute(U, U_0, phi, phi_0, velocity, physics):
    mat, k = MATERIAL, MATERIAL.k_eq
    capacity = ((1 + k) - (1 - k) * phi) / 2
    phi_rate = (phi - phi_0) / DT
    flux = mat.D * (1 - phi) / 2 * ufl.grad(U)
    if physics.anti_trapping:
        length = ufl.sqrt(phi.dx(0) ** 2 + phi.dx(1) ** 2)
        amount = mat.a_t * (1 + (1 - k) * U) * phi_rate
        flux += amount * ufl.grad(phi) / length
    residual = capacity * (U - U_0) / DT - ufl.div(flux)
    residual -= (1 + (1 - k) * U_0) / 2 * phi_rate
    if physics.advect_solute:
        for i in range(2):
            residual += velocity[i] * capacity * U.dx(i)
            residual -= velocity[i] * (1 + (1 - k) * U) / 2 * phi.dx(i)
    return residual


def strong_inflow(U, phi, velocity, normal):
    """Diffusive flux through the boundary plus the exchange with entering liquid."""
    mat, k = MATERIAL, MATERIAL.k_eq
    outward = velocity[0] * normal[0] + velocity[1] * normal[1]
    entering = ufl.conditional(ufl.lt(outward, 0), -outward, 0)
    diffusion = mat.D * (1 - phi) / 2 * (U.dx(0) * normal[0] + U.dx(1) * normal[1])
    capacity = ((1 + k) - (1 - k) * phi) / 2
    return diffusion + entering * capacity * (U - mat.U_initial)


def strong_flow(u, p, u_0, phi, physics):
    components = []
    for i in range(2):
        r = (u[i] - u_0[i]) / DT + p.dx(i)
        r -= MATERIAL.nu * (u[i].dx(0).dx(0) + u[i].dx(1).dx(1))
        if physics.convection:
            r += u[0] * u[i].dx(0) + u[1] * u[i].dx(1)
        if physics.solid_drag:
            s = FLOW.drag_sharpness * (phi - FLOW.drag_threshold)
            r += FLOW.drag / (1 + ufl.exp(-s)) * u[i]
        if physics.buoyancy and i == 1:
            r -= MATERIAL.body_force * (1 + phi) / 2
        components.append(r)
    return ufl.as_vector(components)


# Manufactured solution runs


def _interpolant(expression, V):
    f = fem.Function(V)
    f.interpolate(fem.Expression(expression, V.element.interpolation_points))
    return f


def _on_boundary(x):
    return np.isclose(x[0], 0) | np.isclose(x[0], 1) | _bottom_top(x)


def _not_left(x):
    return np.isclose(x[0], 1) | _bottom_top(x)


def _bottom_top(x):
    return np.isclose(x[1], 0) | np.isclose(x[1], 1)


def _norm(expression, comm):
    form = fem.form(
        ufl.inner(expression, expression) * ufl.dx(metadata={"quadrature_degree": 8})
    )
    return sqrt(comm.allreduce(fem.assemble_scalar(form).real))


def solve_case(case, n, comm, weak_physics=None):
    """Return the L2 errors on an n x n mesh."""
    strong_physics = case.physics
    weak_physics = weak_physics or strong_physics
    msh = mesh.create_unit_square(comm, n, n)
    x = ufl.SpatialCoordinate(msh)
    phi, phi_0 = exact_phi(x, TIME), exact_phi(x, TIME - DT)
    U, U_0 = exact_U(x, TIME), exact_U(x, TIME - DT)
    u, u_0 = exact_velocity(x, TIME), exact_velocity(x, TIME - DT)
    p = exact_pressure(x)
    settings = Solver(relative_tol=1e-10, absolute_tol=1e-11)
    dt = fem.Constant(msh, default_scalar_type(DT))

    if case.equation == "flow":
        cell = msh.basix_cell()
        X = fem.functionspace(
            msh,
            mixed_element(
                [
                    element("Lagrange", cell, 2, shape=(2,)),
                    element("Lagrange", cell, 1),
                ]
            ),
        )
        solution = fem.Function(X)
        u_h, p_h = ufl.split(solution)
        v, q = ufl.TestFunctions(X)
        terms = navier_stokes(
            u_h, p_h, u_0, phi, v, q, dt, MATERIAL, FLOW, weak_physics
        )
        normal = ufl.FacetNormal(msh)
        traction = MATERIAL.nu * ufl.dot(ufl.grad(u), normal) - p * normal
        terms["source"] = -ufl.inner(strong_flow(u, p, u_0, phi, strong_physics), v) * dx
        # Velocity is imposed on three sides. The right side stays free, which
        # also checks the outlet condition.
        terms["traction"] = -ufl.inner(traction, v) * ufl.ds(
            metadata={"quadrature_degree": 6}
        )
        V = X.sub(0)
        V_collapsed, _ = V.collapse()
        dofs = fem.locate_dofs_geometrical(
            (V, V_collapsed), lambda x: np.isclose(x[0], 0) | _bottom_top(x)
        )
        bcs = [fem.dirichletbc(_interpolant(u, V_collapsed), dofs, V)]
        NewtonSolver("verify", terms, solution, bcs, settings).solve()
        return [_norm(u_h - u, comm), _norm(p_h - p, comm)]

    V = fem.functionspace(msh, ("Lagrange", 1))
    v = ufl.TestFunction(V)
    on_boundary = _on_boundary
    if case.equation == "phase":
        exact = phi
        solution = _interpolant(phi_0, V)
        theta = frozen_temperature(x[1], TIME, 0.0, MATERIAL)
        terms = phase_field(
            solution, phi_0, U, u, theta, v, dt, MATERIAL, weak_physics
        )
        source = strong_phase(phi, phi_0, U, u, theta, strong_physics)
    else:
        exact = U
        solution = _interpolant(U_0, V)
        normal = ufl.FacetNormal(msh)
        terms = solute(
            solution, U_0, phi, phi_0, u, normal, v, dt, MATERIAL, weak_physics
        )
        source = strong_solute(U, U_0, phi, phi_0, u, strong_physics)
        if strong_physics.solute_inflow:
            # Free the left side, where the inflow condition acts.
            on_boundary = _not_left
            terms["boundary_source"] = -strong_inflow(U, phi, u, normal) * v * ds
    terms["source"] = -source * v * dx
    dofs = fem.locate_dofs_geometrical(V, on_boundary)
    bcs = [fem.dirichletbc(_interpolant(exact, V), dofs)]
    NewtonSolver("verify", terms, solution, bcs, settings).solve()
    return [_norm(solution - exact, comm)]


def check_case(case, comm, sizes=(8, 16, 32)):
    """Return one result row per unknown."""
    errors = np.array([solve_case(case, n, comm) for n in sizes])
    orders = [log2(a / b) for a, b in zip(errors[-2], errors[-1])]
    sensitivity = float("nan")
    if case.switch is not None:
        without = replace(case.physics, **{case.switch: False})
        wrong = solve_case(case, sizes[-1], comm, weak_physics=without)
        # Compare the main unknown. Buoyancy mostly changes the pressure.
        sensitivity = max(np.array(wrong) / errors[-1])

    names = ("velocity", "pressure") if case.equation == "flow" else (case.equation,)
    rows = []
    for i, name in enumerate(names):
        expected = 3 if name == "velocity" else 2
        passed = orders[i] > expected - 0.25
        if case.switch is not None:
            passed = passed and sensitivity > 2
        rows.append(
            {
                "check": case.title,
                "unknown": name,
                "error": float(errors[-1, i]),
                "order": float(orders[i]),
                "expected": expected,
                "sensitivity": float(sensitivity),
                "result": "PASS" if passed else "FAIL",
            }
        )
    return rows


# Checks of the complete solver on a small box


def small_config(dt=0.05, **switches):
    return Config(
        physics=replace(Physics(), **switches),
        domain=Domain(Lx=20.0, Ly=20.0),
        mesh=Mesh(coarse_cells=26, levels=0),
        solver=Solver(
            dt=dt, flow_interval=1, relative_tol=1e-10, absolute_tol=1e-10
        ),
    )


def run_small(cfg, steps, comm, log):
    simulation = Simulation(cfg, comm, log)
    start = simulation.measured
    for _ in range(steps):
        simulation.advance()
        simulation.accept()
        if cfg.mesh.levels > 0 and simulation.step_number % cfg.mesh.interval == 0:
            simulation.adapt_mesh()
    return start, simulation.measured


def check_conservation(comm, log):
    """Without flow the box is closed, so the total solute cannot change."""
    start, end = run_small(
        small_config(flow=False, anti_trapping=True), 10, comm, log
    )
    drift = abs(end["solute"] / start["solute"] - 1)
    return "solute conservation", "relative drift", drift, drift < 1e-7


def check_solid_drag(comm, log):
    """The liquid must not move inside the solid."""
    _, end = run_small(small_config(), 10, comm, log)
    ratio = end["solid_speed"] / end["speed_max"]
    return "no flow inside the solid", "solid/max speed", ratio, ratio < 1e-2


def check_time_order(comm, log):
    """Halving dt must halve the time error (backward Euler, order 1).

    Without flow and temperature gradient, so that the front moves clearly.
    """
    switches = {"flow": False, "thermal_gradient": False}
    height = [
        run_small(small_config(dt=0.1 / 2**i, **switches), 4 * 2**i, comm, log)[1][
            "mean_y"
        ]
        for i in range(3)
    ]
    order = log2(abs((height[0] - height[1]) / (height[1] - height[2])))
    return "time convergence", "order (1)", order, 0.7 < order < 1.4


def check_equilibrium(comm, log):
    """A flat front at its equilibrium temperature (U + theta = 0) must not move.

    A wrong sign of the temperature moves it by about 5 W0.
    """
    cfg = replace(
        small_config(dt=0.2, flow=False),
        material=Material(U_initial=-0.5, V_pull=0.0),
        domain=Domain(
            Lx=20.0,
            Ly=20.0,
            solid_height=10.0,
            start_temperature=0.5,
            perturbation_amplitude=0.0,
        ),
    )
    start, end = run_small(cfg, 50, comm, log)
    drift = abs(end["mean_y"] - start["mean_y"])
    return "front at equilibrium", "movement [W0]", drift, drift < 0.05


def growth(comm, log, coarse_cells, levels):
    """Distance the front grows with flow in a small box."""
    cfg = replace(
        small_config(dt=0.1, thermal_gradient=False),
        domain=Domain(Lx=20.0, Ly=40.0),
        mesh=Mesh(coarse_cells=coarse_cells, levels=levels, interval=10),
    )
    start, end = run_small(cfg, 40, comm, log)
    return end["mean_y"] - start["mean_y"]


def check_refinement(comm, log):
    """The adaptive mesh must give the same growth as a uniform fine mesh."""
    uniform = growth(comm, log, 28, 0)
    change = abs(growth(comm, log, 7, 2) / uniform - 1)
    return "adaptive and uniform mesh", "growth difference", change, change < 0.05


def check_parallel(comm, log):
    """All processes together must give the same growth as one process."""
    together = growth(comm, log, 7, 2)
    change = abs(together / growth(MPI.COMM_SELF, log, 7, 2) - 1)
    return "parallel and serial run", "growth difference", change, change < 0.01


def verify(log, comm=MPI.COMM_WORLD):
    """Run every check, write the table to the log and return True if all pass."""
    ok = True
    log.info("\nWEAK FORMS, manufactured solutions on 8, 16 and 32 cells per side")
    log.info(
        "  %-6s %-32s %-9s %10s %7s %9s %12s",
        *("result", "check", "unknown", "L2 error", "order", "expected", "sensitivity"),
    )
    for case in CASES:
        for row in check_case(case, comm):
            log.info(
                "  %-6s %-32s %-9s %10.2e %7.2f %9d %12.3g",
                *(
                    row[k]
                    for k in (
                        "result",
                        "check",
                        "unknown",
                        "error",
                        "order",
                        "expected",
                        "sensitivity",
                    )
                ),
            )
            ok = ok and row["result"] == "PASS"

    log.info("\nCOMPLETE SOLVER")
    checks = [
        check_conservation,
        check_solid_drag,
        check_time_order,
        check_equilibrium,
        check_refinement,
    ]
    if comm.size > 1:
        checks.append(check_parallel)
    else:
        log.info("  SKIP  parallel and serial run: start with mpirun -n 4 to check it")
    for check in checks:
        title, quantity, value, passed = check(comm, log)
        log.info(
            "  %-5s %-28s %s = %.3e", "PASS" if passed else "FAIL", title, quantity, value
        )
        ok = ok and passed
    log.info("\nVERIFICATION %s", "PASSED" if ok else "FAILED")
    return ok
