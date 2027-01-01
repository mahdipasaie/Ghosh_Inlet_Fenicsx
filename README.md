# Solidification with fluid flow (FEniCSx)

2D phase-field solidification of a binary alloy, coupled with Navier-Stokes. Liquid enters on the left above a growing solid. This is a rewrite of [Ghosh_inlet](https://github.com/mahdipasaie/Ghosh_inlet) for DOLFINx.

**Verification passed in serial and on four MPI ranks with DOLFINx 0.10.0.** Production accuracy and comparison with published data remain open.

The runs needed for the research question are in [SIMULATION_PLAN.md](SIMULATION_PLAN.md). The reasons for the inputs are in [RECOMMENDED_CHANGES.md](RECOMMENDED_CHANGES.md).

## Run

Tested with DOLFINx 0.10.0 with a real-valued PETSc and MUMPS (Linux or macOS, see `environment.yml`).

```bash
python main.py --verify                    # check the code, do this first
mpirun -n 4 python main.py --verify        # the same checks in parallel
python main.py --steps 20                  # short trial
python main.py                             # full run
mpirun -n 4 python main.py                 # parallel
python main.py --off flow --name noflow --set domain.seed=1 solver.dt=0.5
```

All inputs are in `solidification/config.py`. `--set section.name=value` changes them for one run.

## Physics switches

| Switch | Default | Effect |
|---|---|---|
| `anisotropy` | on | Fourfold interface energy |
| `solute` | on | Transport of U |
| `anti_trapping` | on | Anti-trapping solute current |
| `thermal_gradient` | on | Frozen temperature G (y - V t) |
| `flow` | on | Navier-Stokes |
| `convection` | on | (u.grad)u |
| `solid_drag` | on | Stops the flow in the solid |
| `buoyancy` | off | Density difference force |
| `advect_phase`, `advect_solute` | on | Flow carries phi and U |
| `solute_inflow` | on | Entering liquid has the alloy composition |

## Equations

Lengths are scaled by W0 and times by tau_0. phi is 1 in the solid and -1 in the liquid.

$$
\tau(\partial_t\phi+\mathbf u\cdot\nabla\phi)=\nabla\cdot\left(W^2\nabla\phi+|\nabla\phi|^2W\frac{\partial W}{\partial\nabla\phi}\right)+\phi-\phi^3-\lambda(1-\phi^2)^2(U+\theta)
$$

$$
\frac{1+k-(1-k)\phi}{2}(\partial_tU+\mathbf u\cdot\nabla U)=\nabla\cdot\left(D\frac{1-\phi}{2}\nabla U+a_t[1+(1-k)U]\,\partial_t\phi\,\mathbf n\right)+\frac{1+(1-k)U}{2}(\partial_t\phi+\mathbf u\cdot\nabla\phi)
$$

$$
\partial_t\mathbf u+\mathbf u\cdot\nabla\mathbf u=\nu\nabla^2\mathbf u-\nabla p-\beta(\phi)\mathbf u+\mathbf f,\qquad\nabla\cdot\mathbf u=0
$$

## Method

| Item | Choice |
|---|---|
| Elements | P1 for phi and U, P2/P1 (Taylor-Hood) for the flow |
| Time | Backward Euler, anisotropy from the previous step |
| Coupling | phi and U together every step, the flow with the new phi every 5 steps |
| Nonlinear solver | PETSc SNES Newton, exact Jacobian, line search |
| Linear solver | MUMPS LU |
| Failed step | dt is halved and the step repeated |
| Mesh | Refined near the interface and steep gradients every 20 steps, rebalanced over the MPI processes |

## Files

| File | Purpose |
|---|---|
| `main.py` | Command line |
| `solidification/config.py` | Inputs and switches |
| `solidification/weak_forms.py` | Every weak form, one named term at a time |
| `solidification/problem.py` | Fields, boundary conditions, one time step |
| `solidification/solver.py` | Newton solver and matrix diagnostics |
| `solidification/mesh.py` | Mesh and refinement |
| `solidification/diagnostics.py` | Dimensionless numbers, measurements, input warnings |
| `solidification/simulation.py` | Time loop |
| `solidification/log.py`, `output.py` | `log.txt` and ParaView files |
| `solidification/verification.py` | Weak form checks |

## Results

Every run and verification gets its own folder, `results/<date_time>_<name>/`. Nothing is overwritten, and deleting the folder removes the run.

| File | Content |
|---|---|
| `log.txt` | Full log |
| `history.csv` | Summary rows, for plots |
| `config.json` | All inputs of the run |
| `fields/*.pvd` | ParaView |

The log contains:

- **At the start:** command, versions, switches, inputs, dimensionless numbers and warnings about inconsistent inputs.
- **Every 10 steps:** dt, dx, Reynolds number at the highest speed, CFL, Newton iterations, residual, front position and speed, tip temperature, number of arms, spacing, segregation, phi and U limits, flow speed inside the solid, divergence, total solute, seconds per step and hours left.
- **Every 500 steps:** Newton residual history and order, stiffness matrix size, norm and condition number, and the size of every weak form term.
- **At the end:** the main results in SI units. If the run fails, the reason and the last good fields.

`Fo = D dt/dx^2` compares dt with the explicit limit of 1/4. The solver is implicit, so larger values are stable, but they show how stiff the step is. The pressure is p/rho in scaled units.

## Verification

`--verify` inserts a smooth exact solution in each strong equation, written separately from the weak forms, and measures the convergence order under mesh refinement. The expected order is 2, or 3 for the velocity. *Sensitivity* is how much the error grows when that term is switched off in the weak form only, so a large value shows that the check would catch a missing term.

It also checks that the total solute is conserved without flow, that the solid stays at rest, that the time error is first order, that a flat front at its equilibrium temperature does not move, and that the adaptive mesh gives the same growth as a uniform fine mesh. With `mpirun` it also compares the parallel run with a serial one. All limits are in [CHECKS.md](CHECKS.md).

## Differences from the original code

- The drag coefficient is applied. Before, `beta` was defined but not used.
- The anisotropy derivative includes the change of |grad phi|.
- A failed Newton solve is no longer accepted silently.
- The solute time discretization conserves the total solute exactly without flow.
- The initial front is random with waves of 10 W0 or longer instead of 2 cells, and the initial solid is 5 W0 high instead of 2.
- The outlet uses the natural condition instead of also fixing the pressure.
- `omega` was unused. The initial U is now the input `U_initial`, still -1.

## Restart an adaptive simulation

Checkpointing is optional. Set a positive multiple of the mesh interval (default 20).
The latest complete checkpoint replaces the previous one in that run folder.
Allow space for two snapshots during replacement. Uniform meshes are unsupported.

```bash
mpirun -n 4 python main.py --checkpoint-every 100 --name baseline
mpirun -n 4 python main.py --checkpoint-every 100 --restart results/RUN_FOLDER/checkpoint.npz
```

Replace RUN_FOLDER with the actual directory. Repeat the original physics and
parameter overrides and use the same MPI size and software versions. The reader
rebuilds the mesh and restores both mixed fields by nodal coordinates, including
quadratic velocity. Use a shared filesystem. Each process reads the snapshot.
A restart creates a new output folder. The old history is preserved separately.
The step limit is absolute, so increase it if restarting from that limit.

## Summarize logged measurements

`python summarize.py results/RUN_A results/RUN_B > summary.csv` computes sample
means over the last third of each folder's logged time span. Blank values indicate
missing measurements. Inspect the sample count and steady state before interpreting
them. Restart segments are reported separately.

## Citation and provenance

Please cite Mahdi Pashaei, *Ghosh_Inlet_Fenicsx: Phase-field solidification with melt flow in FEniCSx*,
with the [release](https://github.com/mahdipasaie/Ghosh_Inlet_Fenicsx/releases) or commit used.
[CITATION.cff](CITATION.cff) provides the citation metadata.

This project builds on [Ghosh_inlet](https://github.com/mahdipasaie/Ghosh_inlet).
The Ni–Nb reference case comes from [Ghosh et al. (2017)](https://arxiv.org/abs/1705.06669).
The [MIT license](LICENSE) covers the project's original code and documentation.
Dependencies and cited works retain their own licenses.
