"""Newton solver (PETSc SNES) with a direct linear solver (MUMPS)."""

import numpy as np
from dolfinx import fem
from dolfinx.fem.petsc import NonlinearProblem, assemble_vector
from petsc4py import PETSc

from .weak_forms import total


class NotConverged(RuntimeError):
    pass


class NewtonSolver:
    def __init__(self, name, terms, unknown, bcs, cfg):
        self.name = name
        self.terms = terms
        self.compiled_terms = None
        self.residuals = np.array([])
        # MUMPS reads these at the first factorization, after NonlinearProblem
        # has deleted its own options, so they are set globally.
        options = PETSc.Options()
        options[f"{name}_mat_mumps_icntl_14"] = 80  # extra working memory [%]
        options[f"{name}_mat_mumps_icntl_24"] = 1  # detect null pivots
        self.problem = NonlinearProblem(
            total(terms),
            unknown,
            bcs=bcs,
            petsc_options_prefix=f"{name}_",
            petsc_options={
                "snes_type": "newtonls",
                "snes_linesearch_type": "bt",
                "snes_rtol": cfg.relative_tol,
                "snes_atol": cfg.absolute_tol,
                "snes_stol": 1e-12,
                "snes_max_it": cfg.max_newton,
                # The systems are 2D, nonsymmetric and, for the flow, saddle
                # points. A direct solver is robust and fast at this size.
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",
            },
        )
        self.snes = self.problem.solver
        self.snes.setConvergenceHistory(cfg.max_newton + 1, reset=True)

    def solve(self):
        self.problem.solve()
        self.residuals = np.array(self.snes.getConvergenceHistory()[0])
        reason = self.snes.getConvergedReason()
        if reason <= 0:
            raise NotConverged(
                f"{self.name}: SNES reason {reason}, "
                f"KSP reason {self.snes.getKSP().getConvergedReason()}, residuals "
                + " ".join(f"{r:.1e}" for r in self.residuals)
            )

    @property
    def iterations(self):
        return self.snes.getIterationNumber()

    @property
    def order(self):
        """Observed Newton order, 2 when the Jacobian is exact."""
        r = self.residuals
        if len(r) < 3 or np.any(r[-3:] <= 0) or r[-2] == r[-3]:
            return float("nan")
        return np.log(r[-1] / r[-2]) / np.log(r[-2] / r[-3])

    def term_sizes(self):
        """Norm of each weak form term. Shows which physics dominates."""
        if self.compiled_terms is None:
            self.compiled_terms = {k: fem.form(v) for k, v in self.terms.items()}
        sizes = {}
        for name, form in self.compiled_terms.items():
            b = assemble_vector(form)
            b.ghostUpdate(PETSc.InsertMode.ADD, PETSc.ScatterMode.REVERSE)
            sizes[name] = b.norm()
            b.destroy()
        return sizes

    def matrix_report(self):
        """Size, norm and estimated condition number of the last Jacobian."""
        A = self.problem.A
        norm = A.norm(PETSc.NormType.NORM_1)
        return {
            "unknowns": A.getSize()[0],
            "nonzeros": int(A.getInfo(PETSc.Mat.InfoType.GLOBAL_SUM)["nz_used"]),
            "norm": norm,
            "condition": norm * self.inverse_norm(),
        }

    def inverse_norm(self, max_iterations=5):
        """Hager estimate of the 1-norm of the inverse, reusing the LU factors."""
        ksp = self.snes.getKSP()
        x, y = self.problem.A.createVecs()
        signs, z = y.duplicate(), x.duplicate()
        x.set(1 / x.getSize())
        estimate = 0.0
        for _ in range(max_iterations):
            ksp.solve(x, y)
            estimate = max(estimate, y.norm(PETSc.NormType.NORM_1))
            signs.setArray(np.where(y.getArray(readonly=True) >= 0, 1.0, -1.0))
            ksp.solveTranspose(signs, z)
            slope = z.dot(x)
            z.abs()
            row, largest = z.max()
            if largest <= slope:
                break
            x.set(0.0)
            x.setValue(row, 1.0)
            x.assemble()
        for vector in (x, y, signs, z):
            vector.destroy()
        return estimate
