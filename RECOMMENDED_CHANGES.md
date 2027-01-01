# Physics review and applied changes

Review of the physical setup, parameters and numerics, 31 December 2026.

**Status: the parameter and setup changes are applied in the code. The verification suite passed.** The numerical checks N1 and N2 still have to be run.

## Research question

Does melt flow change the microstructure (primary spacing, tip temperature, segregation) formed during additive manufacturing, and above what flow speed?

The reference case is Ni-5%Nb from Ghosh et al. (2017), which has no flow.

## 1. Parameters (applied)

| ID | Input | Before | Now | Reason |
|---|---|---|---|---|
| P1 | `k_eq` | 0.14 | 0.48 | Reference value for Ni-5%Nb. 0.14 gave a freezing range of 322 K instead of 57 K. |
| P2 | `a2` | 0.6637 | 0.6267 | Reference value, the old one was probably a typo. |
| P3 | `d0` | 8e-9 m | 6.42e-9 m | Consistent with `lamda` = 1.377. |
| P4 | `tau_0` | 2.308e-8 s | 2.877e-8 s | Gives D = 3e-9 m^2/s with P2, before 3.96e-9. |
| P5 | `V_pull` | 0.1 m/s | 0.03 m/s | The solute layer D/V is now 10 W0 instead of 3 W0. |

## 2. Physical setup (applied)

| ID | Change | Reason |
|---|---|---|
| S1 | `thermal_gradient` on | Gives directional solidification. |
| S2 | `anti_trapping` on | Reduces artificial solute trapping. |
| S3 | Box 500 x 3000 W0 (5 x 30 um), `coarse_cells` 80, `t_end` 11600 | Room for several cells. The isotherms move 10 um. |
| S4 | New switch `solute_inflow` | Liquid that enters has the alloy composition (U = -1). |
| S5 | `shear`: linear inlet profile and a top that moves with the liquid | Closer to a melt pool than a uniform inlet in a closed channel. |
| S6 | `inlet_speed` 2.877 (1 m/s at the top of the box) | Before about 0.004 m/s. See the sweep below. |
| S7 | `start_temperature` 0.5 | See below. |
| S8 | Random initial front, set by `seed` | Allows independent repeats. |

`inlet_speed` is scaled by W0/tau_0, so 1 m/s is 2.877.

### Starting temperature

The front used to start at the solidus. A separate 2D test without flow (box 350 W0 wide, until t = 6900) showed how the start changes the result:

| `start_temperature` | Seeds | Start of growth | Arms | Spacing |
|---|---|---|---|---|
| 0 (solidus) | 0 | Shoots up at 5 times the pulling speed | 6 | 58 W0 |
| **0.5** | 0, 1 | Close to the pulling speed from the start | 4 | 88 W0 |
| 0.7 | 0, 1 | Flat until t = 2000 or later | 5 | 70 W0 |
| 0.85 | 0 | Flat until t = 5000 or later | 5, not settled | 70 W0 |

All settled runs reach the same tip temperature (0.42 to 0.43), and 0.5 starts closest to it. **The final spacing depends on the start**, from 0.58 to 0.88 um, so only compare runs with the same start. The box holds few arms, and one arm more or less changes the spacing by about 20%.

## 3. Do the values make sense?

| Quantity | Value | Meaning |
|---|---|---|
| Solute diffusivity | 3.0e-9 m^2/s | Equals the reference value |
| Capillary length from `lamda` | 6.42e-9 m | Equals Gamma/freezing range |
| Freezing range | 56.9 K | Matches the alloy |
| Cooling rate | 3e5 K/s | Typical for laser powder bed fusion |
| Front speed limits | 0.0005 to 0.97 m/s | 0.03 m/s lies between the planar limits, so cells are expected |
| Solute layer D/V | 10 W0 | Acceptable, but not thin compared with W0 |
| Reynolds number of the box | 48 | Laminar |

### Assumptions

| Assumption | Verdict |
|---|---|
| Laminar, incompressible flow | Good |
| No buoyancy | Good, about 1e-6 m/s |
| Fixed temperature field | Reasonable: heat diffuses over 1000 times faster than solute. Latent heat is neglected. |
| Equal densities in the flow | Weak for slow flow: shrinkage of a few percent draws in liquid at about 0.001 m/s. |
| Local equilibrium at the interface | Acceptable at 0.03 m/s, worse at higher speeds |
| 2D | Main limitation: liquid cannot pass around the dendrites |

## 4. Flow speeds to simulate

In shear flow, the liquid near the front is much slower than at the top. Estimates for 10 to 30 W0 above the front:

| Speed at the top | Near the front | Compared with the front speed | Effect expected |
|---|---|---|---|
| 0.1 m/s | 0.0005 to 0.0015 m/s | 0.02 to 0.05 | None |
| 1 m/s | 0.005 to 0.015 m/s | 0.2 to 0.5 | Weak |
| 3 m/s | 0.015 to 0.045 m/s | 0.5 to 1.5 | Likely at the tips |
| 5 m/s | 0.025 to 0.075 m/s | 0.8 to 2.5 | Likely at the tips |

Recommended sweep: **0, 1, 3 and 5 m/s** (`inlet_speed` 0, 2.877, 8.63 and 14.4). It replaces the earlier 0, 0.01, 0.1 and 1 m/s, which assumed a uniform inlet.

## 5. Numerical checks (to do)

| ID | Check | Reason |
|---|---|---|
| N1 | Repeat with half the cell size, another time step and a smaller W0, one at a time | Shows whether the results depend on numerical settings. A new W0 also needs new `lamda` and `tau_0`. |
| N2 | Several values of `seed` per case | One extra cell changes the average spacing by about 12%. |

## 6. Earlier results (original notebooks)

| ID | Finding | Action |
|---|---|---|
| R1 | `both.ipynb` loads `with.csv` first but titles it "without flow", so the labels look swapped. | Check before using the plots. |
| R2 | The final spacing is 71.1 W0 with flow and 69.1 W0 without, a 3% difference from one run each. | Do not report it as a flow effect. |

## Suggested order

The commands are in `SIMULATION_PLAN.md`.

1. Run `python main.py --verify`.
2. Run without flow (`--off flow`) and compare the spacing with Ghosh et al., about 0.6 um at G = 1e7 K/m and V = 0.03 m/s. Expect roughly 0.6 to 0.9 um, depending on the start.
3. Do N1 on that case.
4. Run the sweep with N2. Compare tip temperature, tilt and segregation as well as spacing. Leave out the cells next to the left and right sides.

## References

- Ghosh et al. (2017), source of the alloy parameters: https://arxiv.org/abs/1705.06669
- Phase-field study of IN718 with melt flow: https://doi.org/10.1016/j.jmrt.2022.09.036
- Thesis behind the original code: https://doi.org/10.71548/7760
