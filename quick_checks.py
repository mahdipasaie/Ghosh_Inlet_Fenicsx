"""Short transient comparisons on a tiny box. These cannot validate arm spacing."""
from dataclasses import replace
import logging
from math import ceil

from mpi4py import MPI

from solidification.config import Config, Domain, Mesh
from solidification.simulation import Simulation


def trial(label, cells=28, dt=0.13, scale=1.0, flow_interval=None):
    base = Config()
    material = replace(base.material, W0=base.material.W0 * scale,
                       lamda=base.material.lamda * scale,
                       tau_0=base.material.tau_0 * scale**3)
    domain = Domain(Lx=20 / scale, Ly=40 / scale, solid_height=5 / scale,
                    perturbation_amplitude=0.8 / scale,
                    perturbation_wavelength=10 / scale)
    duration = 6.5 / scale**3
    count = ceil(duration / dt - 1e-10)
    cfg = replace(base, material=material, domain=domain,
                  mesh=Mesh(coarse_cells=cells, levels=0),
                  physics=replace(base.physics, flow=flow_interval is not None),
                  solver=replace(base.solver, dt=duration/count, flow_interval=flow_interval or 5))
    sim = Simulation(cfg, MPI.COMM_SELF, logging.getLogger("quick"))
    start = sim.measured["mean_y"]
    for _ in range(count):
        sim.advance()
        sim.accept()
    if abs(sim.t - duration) > 1e-8:
        raise RuntimeError("Time step retry changed the comparison time")
    growth = (sim.measured["mean_y"] - start) * material.W0 * 1e9
    print(f"{label},{count},{growth:.6f},{sim.measured['U_max']:.8f}", flush=True)


if __name__ == "__main__":
    print("case,steps,mean_front_advance_nm,U_max")
    trial("reference")
    trial("larger_dt", dt=0.5)
    trial("fine", cells=56)
    trial("width_7nm", scale=0.7, cells=40)
    trial("flow_every_5", flow_interval=5)
    trial("flow_every_1", flow_interval=1)
