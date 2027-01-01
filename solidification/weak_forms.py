"""Weak forms, written as residual = 0.

Each function returns {term name: UFL form}. The switches in `Physics` decide
which terms are present and the residual is the sum of the dictionary. Every
argument is a plain UFL expression, so `verification.py` tests these same forms.
"""

import ufl

dx = ufl.dx(metadata={"quadrature_degree": 6})
ds = ufl.ds(metadata={"quadrature_degree": 6})
SMALL = 1e-12  # avoids 0/0 where grad(phi) vanishes


def anisotropic_width(grad_phi, mat, physics):
    """Return W(n) and the flux |grad phi|^2 W dW/d(grad phi)."""
    if not physics.anisotropy:
        return ufl.as_ufl(1.0), ufl.as_vector((0.0, 0.0))
    # The norm must be built from the same variable, otherwise ufl.diff
    # treats it as a constant and the derivative is wrong.
    g = ufl.variable(grad_phi)
    norm2 = ufl.inner(g, g) + SMALL
    e4 = mat.epsilon_4
    W = 1 - 3 * e4 + 4 * e4 * (g[0] ** 4 + g[1] ** 4) / norm2**2
    return W, norm2 * W * ufl.diff(W, g)


def frozen_temperature(y, t, y0, mat):
    """Scaled temperature (y - y0 - V t) / l_T."""
    return (y - y0 - mat.pull_speed * t) / mat.thermal_length


def phase_field(phi, phi_0, U, velocity, theta, v, dt, mat, physics):
    """Interface motion. The anisotropy is evaluated at the previous step."""
    W, flux = anisotropic_width(ufl.grad(phi_0), mat, physics)
    tau = W**2
    drive = U
    if physics.thermal_gradient:
        # The factor is k at the liquidus (theta = 1). Without the limit it turns
        # negative in the hotter liquid far above and the solution blows up.
        tau = tau * ufl.max_value(1 - (1 - mat.k_eq) * theta, mat.k_eq)
        drive = U + theta

    terms = {
        "transient": tau * (phi - phi_0) / dt * v * dx,
        "gradient": W**2 * ufl.inner(ufl.grad(phi), ufl.grad(v)) * dx,
        "double_well": -(phi - phi**3) * v * dx,
        "driving_force": mat.lamda * (1 - phi**2) ** 2 * drive * v * dx,
    }
    if physics.anisotropy:
        terms["anisotropy"] = ufl.inner(flux, ufl.grad(v)) * dx
    if physics.flow and physics.advect_phase:
        terms["advection"] = tau * ufl.dot(velocity, ufl.grad(phi)) * v * dx
    return terms


def solute(U, U_0, phi, phi_0, velocity, normal, q, dt, mat, physics):
    """Solute transport. This time discretization conserves the total solute."""
    if not physics.solute:
        return {"frozen": (U - U_0) * q * dx}

    k = mat.k_eq
    capacity = (1 + k - (1 - k) * phi) / 2
    phi_rate = (phi - phi_0) / dt
    terms = {
        "transient": capacity * (U - U_0) / dt * q * dx,
        "diffusion": mat.D
        * (1 - phi)
        / 2
        * ufl.inner(ufl.grad(U), ufl.grad(q))
        * dx,
        "rejection": -(1 + (1 - k) * U_0) / 2 * phi_rate * q * dx,
    }
    if physics.anti_trapping:
        g = ufl.grad(phi)
        direction = g / ufl.sqrt(ufl.inner(g, g) + SMALL)
        current = mat.a_t * (1 + (1 - k) * U) * phi_rate * direction
        terms["anti_trapping"] = ufl.inner(current, ufl.grad(q)) * dx
    if physics.flow and physics.advect_solute:
        gradient = capacity * ufl.grad(U) - (1 + (1 - k) * U) / 2 * ufl.grad(phi)
        terms["advection"] = ufl.dot(velocity, gradient) * q * dx
        if physics.solute_inflow:
            entering = ufl.max_value(-ufl.dot(velocity, normal), 0)
            terms["inflow"] = entering * capacity * (U - mat.U_initial) * q * ds
    return terms


def solid_drag(phi, flow):
    """Drag coefficient, close to `flow.drag` in the solid and 0 in the liquid."""
    s = flow.drag_sharpness * (phi - flow.drag_threshold)
    return flow.drag / (1 + ufl.exp(-s))


def navier_stokes(u, p, u_0, phi, v, q, dt, mat, flow, physics):
    """Incompressible flow. The pressure is p/rho in scaled units."""
    terms = {
        "transient": ufl.inner(u - u_0, v) / dt * dx,
        "viscosity": mat.nu * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx,
        "pressure": -p * ufl.div(v) * dx,
        "incompressibility": -q * ufl.div(u) * dx,
    }
    if physics.convection:
        terms["convection"] = ufl.inner(ufl.dot(ufl.grad(u), u), v) * dx
    if physics.solid_drag:
        terms["solid_drag"] = solid_drag(phi, flow) * ufl.inner(u, v) * dx
    if physics.buoyancy:
        terms["buoyancy"] = -mat.body_force * (1 + phi) / 2 * v[1] * dx
    return terms


def total(terms):
    return sum(terms.values())
