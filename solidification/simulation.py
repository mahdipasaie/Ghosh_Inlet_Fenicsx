"""Time loop: solve, log, write fields, adapt the mesh."""

import csv
from math import isfinite
from pathlib import Path
from time import perf_counter

from petsc4py import PETSc

from . import checkpoint
from .diagnostics import (
    Monitor,
    dimensionless_numbers,
    flow_warnings,
    input_warnings,
    microstructure,
    step_numbers,
)
from .log import Table, save_config, write_block, write_config
from .mesh import initial_mesh, refined_mesh
from .output import FieldWriter
from .problem import Problem
from .solver import NotConverged

COLUMNS = [
    "step", "t", "dt", "dx_min", "cells",
    "Re_max", "CFL", "Fo_phi", "Fo_U", "Fo_flow",
    "it_phase", "it_flow", "residual",
    "tip_y", "tip_T", "front_V", "arms", "spacing", "c_min", "c_max",
    "phi_max", "U_min", "U_max",
    "speed_max", "solid_speed", "divergence", "solute",
    "s_per_step", "hours_left",
]  # fmt: skip


class Simulation:
    def __init__(self, cfg, comm, log, restart=None, checkpoint_every=0):
        self.cfg, self.comm, self.log = cfg, comm, log
        self.t, self.dt, self.step_number = 0.0, cfg.solver.dt, 0
        self.flow_time = 0.0  # time of the last flow solve
        self.checkpoint_every = checkpoint_every
        if checkpoint_every and (checkpoint_every < 0 or cfg.mesh.levels <= 0
                                 or checkpoint_every % cfg.mesh.interval):
            raise ValueError("Checkpoint interval must be a positive multiple of the adaptive mesh interval")
        if restart:
            checkpoint.restore(self, restart)
        else:
            self.problem = Problem(initial_mesh(comm, cfg), cfg)
            self.problem.set_initial_conditions()
        self.monitor = Monitor(self.problem)
        self.measured = self.monitor.measure()
        self.front_speed = 0.0
        self.started = perf_counter()
        self.last_row = (self.step_number, self.started)  # step and clock of the last table row

    # One time step

    def flow_due(self):
        """The flow is solved every few steps and always on a new mesh."""
        solver = self.problem.flow_solver
        if solver is None:
            return False
        is_new = len(solver.residuals) == 0
        return is_new or (self.step_number + 1) % self.cfg.solver.flow_interval == 0

    def advance(self):
        """Solve one step. Halve dt and retry when Newton fails."""
        with_flow = self.flow_due()
        while True:
            self.problem.dt.value = self.dt
            self.problem.t.value = self.t + self.dt
            if with_flow:
                self.problem.flow_dt.value = self.t + self.dt - self.flow_time
            try:
                self.problem.solve(with_flow)
                measured = self.monitor.measure()
                if not all(isfinite(value) for value in measured.values()):
                    raise NotConverged("NaN or infinite value in the solution")
                break
            except NotConverged as error:
                self.problem.restore()
                self.dt /= 2
                self.log.info("  %s. Retrying with dt = %.3e", error, self.dt)
                if self.dt < self.cfg.solver.dt_min:
                    raise
        previous, self.measured = self.measured, measured
        self.front_speed = (self.measured["mean_y"] - previous["mean_y"]) / self.dt
        self.t += self.dt
        if with_flow:
            self.flow_time = self.t
        self.step_number += 1

    def accept(self):
        """Make the new solution the starting point of the next step."""
        self.problem.commit()
        self.dt = min(1.2 * self.dt, self.cfg.solver.dt)

    def adapt_mesh(self):
        old = self.problem
        interface, steep = old.interface_points(), old.steep_points()
        msh = refined_mesh(self.comm, self.cfg, interface, steep)
        self.problem = Problem(msh, self.cfg)
        self.problem.copy_from(old)
        self.monitor = Monitor(self.problem)
        # Interpolation changes the integrals slightly. Measure again so that
        # the next front speed does not include this jump.
        self.measured = self.monitor.measure()
        PETSc.garbage_cleanup(self.comm)
        if self.checkpoint_every and self.step_number % self.checkpoint_every == 0:
            checkpoint.save(self, interface, steep)

    # Full run

    def run(self, max_steps=None):
        cfg, log, out = self.cfg, self.log, self.cfg.output
        if self.finished(max_steps):
            raise ValueError("Run already reached its stopping condition")
        write_config(log, cfg)
        write_block(
            log, "DIMENSIONLESS NUMBERS", dimensionless_numbers(cfg, self.monitor.h_min)
        )
        for warning in input_warnings(cfg, self.monitor.h_min):
            log.info("WARNING: %s", warning)

        table = Table(log, COLUMNS)
        fields = FieldWriter(self.comm, out.folder)
        history = None
        if self.comm.rank == 0:
            stream = open(
                Path(out.folder) / "history.csv", "w", newline="", encoding="utf-8"
            )
            history = csv.DictWriter(stream, fieldnames=COLUMNS)
            history.writeheader()
            save_config(cfg)

        fields.write(self.problem, self.t)
        try:
            while True:
                self.advance()
                n = self.step_number
                if n == 1 or n % out.log_every == 0:
                    row = self.row()
                    table.write(row)
                    for warning in flow_warnings(cfg, row):
                        log.info("WARNING: %s", warning)
                    if history is not None:
                        history.writerow(row)
                        stream.flush()
                if n == 1 or n % out.report_every == 0:
                    self.report()  # before accept, it needs the old solution
                self.accept()
                if n % out.fields_every == 0:
                    fields.write(self.problem, self.t)

                reason = self.finished(max_steps)
                if reason:
                    log.info("\nFinished: %s", reason)
                    self.write_result()
                    if self.checkpoint_every and n % self.checkpoint_every == 0:
                        self.adapt_mesh()
                    break
                if cfg.mesh.levels > 0 and n % cfg.mesh.interval == 0:
                    self.adapt_mesh()
        except NotConverged:
            # `restore` has put back the last good step. Save it for debugging.
            fields.write(self.problem, self.t)
            log.info("Stopped at step %d, t = %.6g", self.step_number, self.t)
            raise
        finally:
            fields.close()
            if history is not None:
                stream.close()

    def finished(self, max_steps):
        cfg = self.cfg
        if max_steps is not None and self.step_number >= max_steps:
            return f"{max_steps} steps"
        if self.t >= cfg.solver.t_end:
            return f"t_end = {cfg.solver.t_end:g}"
        if self.measured["tip_y"] >= cfg.solver.max_front * cfg.domain.Ly:
            return "the front is close to the top"
        return None

    # Log content

    def row(self):
        solvers = self.problem.solvers
        h = self.monitor.h_min
        step, clock = self.last_row
        self.last_row = (self.step_number, perf_counter())
        seconds = (self.last_row[1] - clock) / max(self.step_number - step, 1)
        steps_left = max(self.cfg.solver.t_end - self.t, 0) / self.dt
        return {
            "step": self.step_number,
            "t": self.t,
            "dt": self.dt,
            "dx_min": h,
            "cells": self.monitor.cells,
            **step_numbers(
                self.cfg,
                h,
                self.dt,
                float(self.problem.flow_dt.value),
                self.measured["speed_max"],
            ),
            "it_phase": solvers[0].iterations,
            "it_flow": solvers[1].iterations if len(solvers) > 1 else 0,
            "residual": max(s.residuals[-1] for s in solvers),
            "front_V": self.front_speed,
            **{k: v for k, v in self.measured.items() if k in COLUMNS},
            **microstructure(self.problem, self.measured["tip_y"], self.t),
            "s_per_step": seconds,
            "hours_left": steps_left * seconds / 3600,
        }

    def write_result(self):
        """Main results in SI units."""
        mat, tip = self.cfg.material, self.measured["tip_y"]
        arms = microstructure(self.problem, tip, self.t)
        write_block(
            self.log,
            "RESULT",
            {
                "steps": self.step_number,
                "time [us]": self.t * mat.tau_0 * 1e6,
                "tip height [um]": tip * mat.W0 * 1e6,
                "tip temperature (0..1)": arms["tip_T"],
                "arms": arms["arms"],
                "arm spacing [um]": arms["spacing"] * mat.W0 * 1e6,
                "lowest c / c_0": arms["c_min"],
                "highest c / c_0": arms["c_max"],
                "wall time [h]": (perf_counter() - self.started) / 3600,
            },
        )

    def report(self):
        """Newton history, stiffness matrix and size of every weak form term."""
        log = self.log
        log.info("\n--- REPORT, step %d, t = %.4g ---", self.step_number, self.t)
        for solver in self.problem.solvers:
            matrix = solver.matrix_report()
            log.info("%s", solver.name.upper())
            log.info(
                "  Newton residuals   %s   observed order %.2f",
                " ".join(f"{r:.1e}" for r in solver.residuals),
                solver.order,
            )
            log.info(
                "  stiffness matrix   unknowns %d   nonzeros %d   1-norm %.3e   "
                "condition number %.2e",
                *matrix.values(),
            )
            for name, size in solver.term_sizes().items():
                log.info("  term %-22s %.3e", name, size)
        write_block(
            log,
            "DIMENSIONLESS NUMBERS",
            dimensionless_numbers(self.cfg, self.monitor.h_min, self.front_speed),
        )
        log.info("--- END OF REPORT ---")
