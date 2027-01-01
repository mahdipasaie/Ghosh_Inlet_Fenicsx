# Changelog

From the original [Ghosh_inlet](https://github.com/mahdipasaie/Ghosh_inlet) code to the current version, 31 December 2026.

The convection test now exercises nonzero advection. Serial and four-rank verification passed with DOLFINx 0.10.0.

## 1. Rewrite in FEniCSx

**Structure**

- Moved from legacy FEniCS to DOLFINx, with one module per task.
- All inputs are in `solidification/config.py`.
- 11 switches turn each physics on or off, also from the command line (`--on`, `--off`).

**Fixes to the original code**

- The drag that stops the flow in the solid is now applied. `beta` was defined but never used.
- The anisotropy derivative now includes the change of |grad phi|.
- A failed Newton solve is no longer ignored. The time step is halved and repeated.
- The time discretization of the solute equation conserves total solute without flow.
- The initial wave spans 10 W0 instead of 2 cells, and the initial solid is 5 W0 high instead of 2.
- The outlet no longer also fixes the pressure.

**New features**

- `log.txt`: dt, dx, CFL, Newton convergence, stiffness matrix condition, dimensionless numbers and the size of each weak form term.
- `--verify`: checks each weak form against an exact solution, plus solute conservation, no flow in the solid and time accuracy.

## 2. Review of the physics

- Added `RECOMMENDED_CHANGES.md` with the parameter, setup and numerical fixes needed before research use.
- The parameter and setup fixes were applied later, see section 6.

## 3. Lower computing cost

| Item | Before | Now |
|---|---|---|
| Background cell size | 3.1 W0 | 6.25 W0 |
| Refinement levels | 2 | 3 (finest cell still 0.78 W0) |
| Refined mesh in parallel | Not rebalanced | Rebalanced over the cores |
| Flow solve | Every step | Every 5 steps (`flow_interval`) |
| Mesh update | Every 10 steps | Every 20 steps |

"Before" is the first FEniCSx version. For a grown structure in a 500 x 3000 W0 box, the estimate is about 473,000 triangles instead of 675,000, and 4.9 million on a uniform mesh.

## 4. Stability fix

- With `thermal_gradient` on in a tall box, the relaxation time `tau` became negative far above the front and the solution blew up. It is now limited to its value at the liquidus.

## 5. Flow checks in the log

- New column `Re_max`, the Reynolds number at the highest speed in the box.
- Warnings when the speed exceeds 3 times the inlet speed, when liquid moves inside the solid, or when `Re_max` exceeds 1000.
- A step with NaN or infinite values is rejected and repeated with half the time step.
- `absolute_tol` changed from 1e-9 to 1e-8, to stay clear of round-off error in fast flow.

## 6. Corrected parameters and setup

- Material values (`k_eq`, `a2`, `d0`, `tau_0`, `V_pull`) now match the reference alloy.
- Temperature gradient and anti-trapping are on. The box is 500 x 3000 W0.
- Shear flow with 1 m/s at the top, and entering liquid has the alloy composition.
- Random initial front (`seed`), starting halfway between solidus and liquidus.

## 7. Separate results and better log

- Every run has its own folder with date and time: `log.txt`, `history.csv`, `config.json` and `fields/`.
- New options `--name` and `--set section.name=value`.
- New columns: tip temperature, arms, spacing, lowest and highest concentration, seconds per step, hours left.
- The log also has the command, versions, main results in SI units and the reason of a failure. The last good fields are saved when a step cannot be solved.
- Summary row every 10 steps instead of 5, full report every 500 instead of 50.

## 8. More checks in `--verify`

- A flat front at its equilibrium temperature must not move.
- The adaptive mesh must give the same growth as a uniform fine mesh.
- With `mpirun`, the parallel run must give the same growth as a serial run.

## Next

Follow `SIMULATION_PLAN.md`.
