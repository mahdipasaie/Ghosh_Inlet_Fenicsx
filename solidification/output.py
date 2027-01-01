"""ParaView files. The .pvd format allows the mesh to change between times."""

from pathlib import Path

from dolfinx import fem, io


class FieldWriter:
    def __init__(self, comm, folder):
        folder = Path(folder) / "fields"
        folder.mkdir(parents=True, exist_ok=True)
        self.scalars = io.VTKFile(comm, str(folder / "scalars.pvd"), "w")
        self.velocity = io.VTKFile(comm, str(folder / "velocity.pvd"), "w")

    def write(self, problem, t):
        # VTK needs one element type per file, so everything is written as P1.
        P1 = problem.scalar_space
        phi, U, pressure = (fem.Function(P1, name=n) for n in ("phi", "U", "pressure"))
        phi.interpolate(problem.w.sub(0).collapse())
        U.interpolate(problem.w.sub(1).collapse())
        pressure.interpolate(problem.s.sub(1).collapse())
        velocity = fem.Function(
            fem.functionspace(problem.mesh, ("Lagrange", 1, (2,))), name="velocity"
        )
        velocity.interpolate(problem.s.sub(0).collapse())
        self.scalars.write_function([phi, U, pressure], t)
        self.velocity.write_function(velocity, t)

    def close(self):
        self.scalars.close()
        self.velocity.close()
