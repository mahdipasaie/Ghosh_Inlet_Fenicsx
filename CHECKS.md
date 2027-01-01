# Checks

What `--verify` tests, when each check passes and what to do if it fails. The code is in `solidification/verification.py`.

Serial and four-rank verification passed on DOLFINx 0.10.0 after adding transverse shear to the manufactured velocity. The original single wave had zero convective acceleration.

## Run

```bash
python main.py --verify
mpirun -n 4 python main.py --verify
```

Both must end with `VERIFICATION PASSED`. The second run is needed because the parallel check is skipped with one process. The results are in `results/<date_time>_verify/log.txt`.

## 1. Equations

Each equation is solved for a known exact answer on 8, 16 and 32 cells per side.

| Equation | Checked terms |
|---|---|
| Phase field | basic equation, anisotropy, thermal gradient, advection |
| Solute | basic equation, anti-trapping, advection, inflow |
| Flow | Stokes flow, convection, solid drag, buoyancy |

| Column in the log | Passes if | Meaning |
|---|---|---|
| `order` | above 1.75 (velocity: above 2.75) | The error falls at the expected rate on finer meshes |
| `sensitivity` | above 2 (optional terms only) | The error grows when the term is removed, so the check can notice a missing term |

## 2. Complete solver in a small box

| Check | Passes if | A failure points to |
|---|---|---|
| Solute conservation, no flow | Total solute changes by less than 1e-7 (relative) | Solute equation or its time step |
| No flow inside the solid | Speed in the solid is below 1% of the highest speed | Solid drag |
| Time convergence | Order between 0.7 and 1.4 | Time stepping |
| Front at equilibrium | A flat front with U + theta = 0 moves less than 0.05 W0 | Temperature or driving force |
| Adaptive and uniform mesh | Growth differs by less than 5% | Refinement, or copying the solution to a new mesh |
| Parallel and serial run | Growth differs by less than 1% | MPI |

Basis of the newer limits:

- **Equilibrium:** in a separate 1D test, a correct front moved less than 0.005 W0 and a wrong temperature sign moved it about 5 W0.
- **Mesh:** in the same 1D test, cells twice as large changed the growth by about 7%.
- **Parallel:** chosen without a test. A result slightly above 1% may come from small mesh differences and not from an error.

## 3. During every simulation

| Check | Action |
|---|---|
| Newton does not converge, or a value is NaN or infinite | The step is repeated with half the `dt`. The run stops below `dt_min`. |
| Highest speed above 3 times the inlet speed | `WARNING` in the log |
| Speed in the solid above 5% of the inlet speed | `WARNING` in the log |
| `Re_max` above 1000 | `WARNING` in the log |
| Inconsistent `lamda` and `d0`, coarse mesh, important physics switched off | `WARNING` at the start |

## What is not checked

- **Flow on the adaptive mesh and in parallel:** these two checks compare only the growth, so an error in the flow alone could go unnoticed.
- **Accuracy of the chosen mesh, `dt`, `W0` and `flow_interval`:** steps 2 and 3 in `SIMULATION_PLAN.md`.
- **Agreement with other work:** compare the no-flow spacing with Ghosh et al. in step 4 of the plan.

## If a check fails

1. Do not start the simulations.
2. Look at the name of the failed check and the tables above.
3. Look for `Retrying with dt` in the log. A repeated step changes the simulated time and can make a check in part 2 fail.

## Short comparisons

Run `python quick_checks.py` on one process. The uniform 20 by 40 W0 box
has 28 cells across, doubled for the fine case. The 7 nm case rescales
the box, perturbation and time to keep physical dimensions and duration
fixed. Each case covers 187.005 ns. The last two cases enable flow at
1 m/s in this small box and compare only the flow update frequency.

The first trial on DOLFINx 0.10.0 produced these mean front advances.

| Case | Advance (nm) |
|---|---:|
| No flow, dt 0.13 | 32.578 |
| No flow, dt 0.5 | 32.663 |
| No flow, fine | 31.986 |
| No flow, 7 nm interface | 34.046 |
| Flow every five steps | 32.094 |
| Flow every step | 32.206 |

These cases check early transients. They do not establish convergence
of spacing, segregation or tip temperature. Keep the full numerical
study in SIMULATION_PLAN.md before selecting production settings.

For the no-flow reference, [Ghosh et al., section on microsegregation](https://arxiv.org/pdf/1705.06669#page=14)
report 0.93 percentage points of Nb per micrometre in the intercellular
liquid at G = 10^7 K/m and V = 0.03 m/s. Measure an axial profile between
mature cells for that comparison. The horizontal extrema in history.csv
measure a different quantity.
