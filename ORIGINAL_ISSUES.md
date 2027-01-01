# What was wrong in the original code

Physical and numerical problems in the first version, and what they probably caused. Written 31 December 2026.

Two copies of the original code exist and they differ:

- **GitHub:** the main files of `Ghosh_inlet`.
- **Zip:** the zipped version, with a 500 x 3000 W0 box.

The issues were found by reading the code. The effects are the likely ones, since the original runs were not repeated. *Fixed* and *Open* refer to the new FEniCSx code.

## Summary

- **Blow-up of the flow:** most likely numerical, caused by the way the solid was treated in the flow equation. It was not turbulence, since the Reynolds number is only about 2 to 50 even at 1 m/s.
- **Unreliable results:** mostly physical, caused by inconsistent parameters, a missing temperature gradient (GitHub) and a very slow inlet flow.

## 1. Physics

| # | Problem | Version | Probable effect | New code |
|---|---|---|---|---|
| 1 | No temperature gradient. `G` and `V` were defined but not used. | GitHub | Free growth in an isothermal box, not directional solidification. No imposed front speed. | Fixed |
| 2 | `k_eq` = 0.14 instead of 0.48 | GitHub | Wrong alloy: too much solute rejected and a freezing range of 322 K instead of 57 K. | Fixed |
| 3 | `a2`, `d0` and `tau_0` do not belong together | Both | Solute diffuses about 32% too fast. Times and speeds convert wrongly to SI units. | Fixed |
| 4 | Anti-trapping current turned off | Both | Too much solute trapped in the solid, so segregation is too weak. | Fixed |
| 5 | Box of 100 x 100 W0 | GitHub | Only 1 or 2 cells fit, so spacing cannot be measured. | Fixed |
| 6 | Inlet of about 0.004 m/s (GitHub) and 0.0004 m/s (Zip), while the plots say 1 m/s | Both | Flow too slow to change the growth clearly. | Fixed |
| 7 | No solute value at the inlet | Both | The incoming liquid is not guaranteed to be fresh alloy. | Fixed |
| 8 | The inlet also had an upward velocity, even beside the solid | Zip | Liquid pushed upward and into the solid at the left side. | Fixed |
| 9 | Solid hardly resisted the flow: `beta` = 1e6 was defined but never applied, so the drag was 1 | GitHub | Liquid reaches about 12 W0 into the solid and carries solute and phase with it. | Fixed |

## 2. Numerics

| # | Problem | Version | Probable effect | New code |
|---|---|---|---|---|
| 1 | The whole momentum equation was multiplied by a factor that falls to about 2e-9 in the solid | Zip | Almost nothing controls the velocity there: random vectors, then blow-up. **Most likely cause of the NaN.** | Fixed |
| 2 | Velocity set to zero in the solid after each solve | Zip | Hides problem 1. It also cuts the velocity sharply at the interface, so mass is no longer conserved there when the next step starts. | Fixed (not needed) |
| 3 | Failed solves accepted (`error_on_nonconvergence: False`) | Both | A wrong solution is used for the next step and the error grows until NaN. | Fixed |
| 4 | GMRES with AMG for the coupled velocity-pressure system | Both | Not suited to this type of matrix, so it converges badly or not at all. | Fixed (MUMPS) |
| 5 | Loose tolerances (relative 1e-3 for the flow) | Both | Errors remain in every step and can add up. | Fixed (1e-8) |
| 6 | Anisotropy derivative treated the size of grad phi as constant | Both | Wrong interface force, up to about 47% extra at some angles. Affects tip shape and growth direction. | Fixed |
| 7 | Initial wave only 2 cells long | GitHub | The mesh cannot represent it, so growth starts from numerical noise. | Fixed |
| 8 | Refinement without a safety margin around the interface | GitHub | The interface can move onto coarse cells between mesh updates. | Fixed |
| 9 | No check of mesh, time step or W0 | Both | Unknown how much of the result is numerical error. | Open |

## 3. How the blow-up probably happened (Zip)

1. In the solid, the flow equation was almost switched off.
2. The solver could not find a reliable velocity there, and its error check hardly noticed.
3. The failed solution was accepted.
4. The velocity in the solid was set to zero, but errors in the liquid, the pressure and near the interface remained.
5. The next step started from these errors, and they grew until NaN.

**Evidence:** a small separate 2D test at 1 m/s with two fixed dendrites.

| | Zip approach | New approach |
|---|---|---|
| Result | Newton failed at step 3 | Stable for all 25 steps |
| Error the solver sees from random velocities in the solid | 2e-4 | 9e7 |

The test used a direct solver and did not include problem 2, so it supports this explanation but does not prove it.

## 4. Effect on the earlier results

The measured difference in spacing with and without flow was about 3%. It should not be used as a result, because:

- one cell more or less already changes the spacing by about 12%,
- the flow in those runs had the problems above,
- the labels in `both.ipynb` look swapped.

The open check (numerics 9) is step 2 in `SIMULATION_PLAN.md`.
