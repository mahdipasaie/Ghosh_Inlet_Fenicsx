"""All inputs of the model. Lengths are scaled by W0 and times by tau_0."""

from dataclasses import dataclass, field
from math import sqrt


@dataclass(frozen=True)
class Physics:
    """Switches. Each one adds or removes terms from the weak forms."""

    anisotropy: bool = True  # fourfold interface energy
    solute: bool = True  # transport of U (off: U stays at its initial value)
    anti_trapping: bool = True  # anti-trapping solute current
    thermal_gradient: bool = True  # frozen temperature G*(y - V*t)
    flow: bool = True  # Navier-Stokes
    convection: bool = True  # (u.grad)u in Navier-Stokes
    solid_drag: bool = True  # stops the flow inside the solid
    buoyancy: bool = False  # density difference force
    advect_phase: bool = True  # flow carries phi
    advect_solute: bool = True  # flow carries U
    solute_inflow: bool = True  # entering liquid has the alloy composition


@dataclass(frozen=True)
class Material:
    # Scales (SI)
    W0: float = 1e-8  # interface width [m]
    tau_0: float = 2.877e-8  # relaxation time, a2 lamda W0^2 / (3e-9 m^2/s) [s]

    # Phase field and solute
    a1: float = 0.8839
    a2: float = 0.6267
    lamda: float = 1.377  # coupling
    epsilon_4: float = 0.03  # anisotropy strength
    k_eq: float = 0.48  # partition coefficient
    d0: float = 6.42e-9  # capillary length [m], used only for a consistency check
    U_initial: float = -1.0  # initial U, equal to minus the supersaturation

    # Frozen temperature (SI)
    G: float = 1e7  # gradient [K/m]
    V_pull: float = 3e-2  # pulling speed [m/s]
    m_liquidus: float = 10.5  # liquidus slope magnitude [K/%]
    c_0: float = 5.0  # alloy concentration [%]

    # Fluid (SI)
    rho_liquid: float = 7810.0  # [kg/m^3]
    rho_solid: float = 8900.0  # [kg/m^3]
    viscosity: float = 4.88e-3  # [Pa.s]
    gravity: float = -10.0  # [m/s^2]

    # Scaled values used by the weak forms
    @property
    def D(self) -> float:
        return self.a2 * self.lamda

    @property
    def a_t(self) -> float:
        return 1 / (2 * sqrt(2))

    @property
    def nu(self) -> float:
        return self.viscosity / self.rho_liquid * self.tau_0 / self.W0**2

    @property
    def body_force(self) -> float:
        g = self.gravity * self.tau_0**2 / self.W0
        return (self.rho_solid - self.rho_liquid) / self.rho_liquid * g

    @property
    def pull_speed(self) -> float:
        return self.V_pull * self.tau_0 / self.W0

    @property
    def thermal_length(self) -> float:
        freezing_range = self.m_liquidus * self.c_0 * (1 / self.k_eq - 1)
        return freezing_range / self.G / self.W0


@dataclass(frozen=True)
class Flow:
    inlet_speed: float = 2.877  # highest inlet speed, 1 m/s scaled by W0/tau_0
    shear: bool = True  # linear inlet profile and moving top wall (off: uniform)
    drag: float = 1e6  # drag coefficient in the solid, scaled by 1/tau_0
    drag_threshold: float = 0.98  # phi where the drag reaches half its value
    drag_sharpness: float = 100.0


@dataclass(frozen=True)
class Domain:
    Lx: float = 500.0
    Ly: float = 3000.0
    solid_height: float = 5.0
    # Front temperature at t = 0, from 0 (solidus) to 1 (liquidus). Near 0 the
    # front shoots up first, near 1 it stays flat for a long time.
    start_temperature: float = 0.5
    perturbation_amplitude: float = 0.8  # root mean square
    perturbation_wavelength: float = 10.0  # shortest wave in the random front
    seed: int = 0  # change it to get another random front


@dataclass(frozen=True)
class Mesh:
    coarse_cells: int = 80  # cells along x on the coarse mesh
    levels: int = 3  # refinements near the interface, each halves the cell size
    band: float = 5.0  # refined distance on each side of the interface
    gradient_percentile: float = 98.0  # also refine the steepest U and velocity
    interval: int = 20  # steps between mesh updates


@dataclass(frozen=True)
class Solver:
    dt: float = 0.13
    dt_min: float = 1e-5
    t_end: float = 11600.0  # the isotherms move 10 um
    flow_interval: int = 5  # steps between flow solves, 1 solves it every step
    max_front: float = 0.9  # stop when the front reaches this fraction of Ly
    relative_tol: float = 1e-8
    absolute_tol: float = 1e-8
    max_newton: int = 15


@dataclass(frozen=True)
class Output:
    folder: str = "results"  # holds one folder per run
    log_every: int = 10  # one summary row, a multiple of flow_interval
    report_every: int = 500  # full report including matrix conditioning
    fields_every: int = 500  # ParaView files
    arm_depth: float = 60.0  # distance below the tip where the arms are counted


@dataclass(frozen=True)
class Config:
    physics: Physics = field(default_factory=Physics)
    material: Material = field(default_factory=Material)
    flow: Flow = field(default_factory=Flow)
    domain: Domain = field(default_factory=Domain)
    mesh: Mesh = field(default_factory=Mesh)
    solver: Solver = field(default_factory=Solver)
    output: Output = field(default_factory=Output)
