"""Measured quantities, dimensionless numbers and input checks."""

from math import sqrt

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI
from scipy.interpolate import LinearNDInterpolator

from .mesh import gather, mesh_size
from .weak_forms import dx, frozen_temperature


class Monitor:
    """Integrals and extrema of the current solution on one mesh."""

    def __init__(self, problem):
        self.problem = problem
        self.comm = problem.mesh.comm
        self.h_min, self.h_max, self.cells = mesh_size(problem.mesh)
        k = problem.cfg.material.k_eq
        phi, U = ufl.split(problem.w)
        u = ufl.split(problem.s)[0]
        in_solid = ufl.conditional(ufl.gt(phi, 0.9), 1.0, 0.0)
        integrals = {
            "solid": (1 + phi) / 2 * dx,
            # c / c_l0, conserved when there is no flow
            "solute": (1 + k - (1 - k) * phi) / 2 * (1 + (1 - k) * U) * dx,
            "divergence": ufl.div(u) ** 2 * dx,
            "core": in_solid * dx,
            "core_speed": in_solid * ufl.inner(u, u) * dx,
        }
        self.forms = {name: fem.form(form) for name, form in integrals.items()}

    def integral(self, name):
        return self.comm.allreduce(fem.assemble_scalar(self.forms[name]).real)

    def measure(self):
        p = self.problem
        d = p.cfg.domain
        speed = np.linalg.norm(p.velocity, axis=1)

        def low(values):
            return self.comm.allreduce(values.min(), op=MPI.MIN)

        def high(values):
            return self.comm.allreduce(values.max(), op=MPI.MAX)

        return {
            "tip_y": p.height(0.0),
            "mean_y": self.integral("solid") / d.Lx,
            "solute": self.integral("solute"),
            "phi_min": low(p.phi),
            "phi_max": high(p.phi),
            "U_min": low(p.U),
            "U_max": high(p.U),
            "speed_max": high(speed),
            "solid_speed": sqrt(
                self.integral("core_speed") / max(self.integral("core"), 1e-30)
            ),
            "divergence": sqrt(self.integral("divergence")),
        }


def microstructure(problem, tip, t):
    """Tip temperature, and arms on a horizontal line below the highest tip.

    An arm is a stretch of solid. One arm means that the front is still flat.
    c_min and c_max are the lowest and highest concentration on the line over
    the alloy concentration.
    """
    cfg, comm = problem.cfg, problem.mesh.comm
    d, k = cfg.domain, cfg.material.k_eq
    result = {
        "tip_T": float(frozen_temperature(tip, t, problem.solidus, cfg.material)),
        "arms": 0,
        "spacing": float("nan"),
        "c_min": float("nan"),
        "c_max": float("nan"),
    }
    level = tip - cfg.output.arm_depth
    if level <= 0:
        return result
    n = problem.owned
    near = np.abs(problem.nodes[:n, 1] - level) < 2 * d.Lx / cfg.mesh.coarse_cells
    nodes = gather(comm, problem.nodes[:n][near])
    values = np.column_stack([problem.phi[:n][near], problem.U[:n][near]])
    line = np.linspace(0, d.Lx, int(2 * d.Lx) + 1)
    phi, U = LinearNDInterpolator(nodes, gather(comm, values))(
        line, np.full_like(line, level)
    ).T
    solid = phi > 0
    concentration = (1 + k - (1 - k) * phi) / 2 * (1 + (1 - k) * U) / k
    arms = int(solid[0]) + int(np.count_nonzero(solid[1:] & ~solid[:-1]))
    result |= {
        "arms": arms,
        "spacing": d.Lx / arms if arms else float("nan"),
        "c_min": float(np.nanmin(concentration)),
        "c_max": float(np.nanmax(concentration)),
    }
    return result


def step_numbers(cfg, h, dt, flow_dt, speed):
    """Time step relative to the limits of an explicit scheme.

    The solver is implicit, so values above 1/4 (diffusion) or 1 (CFL) are
    stable. They measure stiffness and time accuracy.
    """
    mat = cfg.material
    return {
        "Re_max": speed * cfg.domain.Ly / mat.nu if cfg.physics.flow else 0.0,
        "CFL": speed * dt / h,
        "Fo_phi": dt / h**2,
        "Fo_U": mat.D * dt / h**2,
        "Fo_flow": mat.nu * flow_dt / h**2 if cfg.physics.flow else 0.0,
    }


def dimensionless_numbers(cfg, h, front_speed=0.0):
    mat, flow, L = cfg.material, cfg.flow, cfg.domain.Lx
    numbers = {
        "W0/dx  interface resolution": 1 / h,
        "d0/W0 = a1/lambda": mat.a1 / mat.lamda,
        "lambda  coupling": mat.lamda,
        "D  solute diffusivity": mat.D,
        "epsilon_4  anisotropy": mat.epsilon_4,
        "k  partition coefficient": mat.k_eq,
        "Omega  supersaturation": -mat.U_initial,
    }
    if front_speed > 0:
        numbers |= {
            "Pe_front = V W0/D": front_speed / mat.D,
            "solute layer/dx = D/(V dx)": mat.D / (front_speed * h),
        }
    if cfg.physics.flow:
        numbers |= {
            "nu  kinematic viscosity": mat.nu,
            "Re = u L/nu": flow.inlet_speed * L / mat.nu,
            "Sc = nu/D": mat.nu / mat.D,
            "Pe = u L/D": flow.inlet_speed * L / mat.D,
            "Pe_cell = u dx/D": flow.inlet_speed * h / mat.D,
        }
        if front_speed > 0:
            numbers["u/V  inlet to front speed"] = flow.inlet_speed / front_speed
        if cfg.physics.solid_drag:
            numbers |= {
                "Da = nu/(drag L^2)": mat.nu / (flow.drag * L**2),
                "drag layer/dx": sqrt(mat.nu / flow.drag) / h,
            }
    if cfg.physics.thermal_gradient:
        numbers |= {
            "l_T/W0  thermal length": mat.thermal_length,
            "V_pull tau_0/W0": mat.pull_speed,
            "l_T V/D": mat.thermal_length * mat.pull_speed / mat.D,
        }
    return numbers


def flow_warnings(cfg, row):
    """Signs of a flow blow-up in one row of the log table."""
    inlet, warnings = cfg.flow.inlet_speed, []
    if not cfg.physics.flow or inlet == 0:
        return warnings
    if row["speed_max"] > 3 * inlet:
        ratio = row["speed_max"] / inlet
        warnings.append(f"speed_max is {ratio:.3g} times the inlet speed (normal: 1 to 1.5).")
    if row["solid_speed"] > 0.05 * inlet:
        warnings.append("Liquid moves inside the solid.")
    if row["Re_max"] > 1000:
        warnings.append("Re_max is above 1000. The flow may not stay laminar.")
    return warnings


def input_warnings(cfg, h):
    """Inconsistent or under-resolved inputs."""
    mat, d, warnings = cfg.material, cfg.domain, []
    expected = mat.a1 * mat.W0 / mat.d0
    if abs(expected / mat.lamda - 1) > 0.05:
        warnings.append(
            f"lambda = {mat.lamda:g} but a1 W0/d0 = {expected:.4g}. "
            f"This lambda corresponds to d0 = {mat.a1 * mat.W0 / mat.lamda:.3g} m."
        )
    if h > 0.8:
        warnings.append(f"dx/W0 = {h:.3g}. The interface needs about 0.8 or less.")
    if d.perturbation_amplitude > 0:
        cells = d.perturbation_wavelength / h
        if cells < 8:
            warnings.append(f"The initial wave has only {cells:.1f} cells per period.")
    if cfg.physics.solute and not cfg.physics.anti_trapping:
        warnings.append("anti_trapping is off, so solute trapping may be too large.")
    if cfg.physics.flow and not cfg.physics.solid_drag:
        warnings.append("solid_drag is off, so liquid flows through the solid.")
    return warnings
