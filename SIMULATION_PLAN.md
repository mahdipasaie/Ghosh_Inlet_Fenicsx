# Simulation plan

**Question:** does melt flow change the microstructure (spacing, tip temperature, segregation), and above what flow speed?

Inputs that are not named below keep their value from `config.py`. `--set` changes an input for one run, so `config.py` does not need editing. Every run gets its own folder, `results/<date_time>_<name>/`.

Before starting:

```bash
export OMP_NUM_THREADS=1
```

## Step 1. Check the code

```bash
python main.py --verify
mpirun -n 4 python main.py --verify
mpirun -n 12 python main.py --steps 100 --name trial
```

Continue only if both verification logs say `VERIFICATION PASSED` and the trial has no unexpected `WARNING`. Read `s_per_step` to estimate the run times. `hours_left` is too low early in a run, because the steps get about 3 to 4 times slower as the dendrites grow.

## Step 2. Check the numerics (smaller box, no flow)

All four runs use this box:

```bash
BOX=(domain.Lx=250 domain.Ly=1500 mesh.coarse_cells=40 solver.t_end=5800)
```

| Run | Command after `mpirun -n 12 python main.py --off flow` |
|---|---|
| Reference | `--name dt013 --set ${BOX[@]}` |
| Larger time step | `--name dt05 --set ${BOX[@]} solver.dt=0.5` |
| Half the cell size | `--name fine --set ${BOX[@]} mesh.coarse_cells=80` |
| Smaller W0 | `--name w07 --set` and the values below, all on one line |

```bash
material.W0=7e-9 material.lamda=0.9638 material.tau_0=9.865e-9
domain.Lx=357.14 domain.Ly=2142.9 domain.solid_height=7.143
domain.perturbation_amplitude=1.143 domain.perturbation_wavelength=14.28
mesh.coarse_cells=58 solver.t_end=16915 output.arm_depth=85.7
```

Compare `tip_T`, `c_min` and `c_max` near the end. Suggested limit: within about 5%, and at most one arm difference.

- `dt05` agrees: add `solver.dt=0.5` to all later runs. This makes them about 4 times shorter.
- `fine` does not agree: the mesh is too coarse, use smaller cells in all later runs.
- `w07` does not agree: the results depend on the artificial interface width. Do not start step 4 before this is solved.

## Step 3. Check the flow settings (same box)

```bash
mpirun -n 12 python main.py --name flow5 --set ${BOX[@]} flow.inlet_speed=4.32
mpirun -n 12 python main.py --name flow1 --set ${BOX[@]} flow.inlet_speed=4.32 solver.flow_interval=1
```

The box is half as high, so 4.32 (1.5 m/s) gives the same shear as 3 m/s in the large box. If the two runs differ, use `solver.flow_interval=1` later. If `dt` = 0.5 was chosen, run `flow5` with both time steps.

## Step 4. Main runs (default box)

| Order | Case | Runs | Options |
|---|---|---|---|
| 1 | No flow | 3 | `--off flow` |
| 2 | 5 m/s | 3 | `--set flow.inlet_speed=14.4` |
| 3 | 3 m/s | 3 | `--set flow.inlet_speed=8.63` |
| 4 | 1 m/s | 3 | `--set flow.inlet_speed=2.877` |

The three runs of a case use `domain.seed=0`, `1` and `2`. Example:

```bash
mpirun -n 12 python main.py --name 5ms_seed0 --set flow.inlet_speed=14.4 domain.seed=0
mpirun -n 12 python main.py --name noflow_seed0 --off flow --set domain.seed=0
```

Check the no-flow runs first: the spacing should be roughly 0.6 to 0.9 um (Ghosh et al.: about 0.6 um). Then do the fastest flow. If 5 m/s changes nothing, 3 and 1 m/s are not needed.

Also repeat one no-flow run with `domain.start_temperature=0`. In a separate 2D test the final spacing depended on the start (0.58 to 0.88 um), so the spacing must only be compared between runs with the same start.

## Step 5. Answer the question

Average the last third of each `history.csv`:

| Column | Meaning |
|---|---|
| `spacing` | Arm spacing in W0. Multiply by 0.01 for um (W0 = 1e-8 m). |
| `tip_T` | Tip temperature, 0 = solidus, 1 = liquidus. Use this instead of the tip speed, which always returns to the pulling speed. |
| `c_min`, `c_max` | Lowest and highest concentration over the alloy value, 60 W0 below the tip (segregation) |

Measure the tilt of the arms in ParaView. The `spacing` column counts all arms, so check there that the arms next to the side walls do not cause the difference.

**Flow has an effect** if the change has the same sign for all three seeds and is larger than the scatter between seeds. The lowest speed where this holds is the answer to "above what speed".

## If you change an input

| Change | Also change |
|---|---|
| `Lx` | `coarse_cells`, so that `Lx / coarse_cells / 2^levels` stays at 0.78 or less |
| `Ly` | `inlet_speed` in the same proportion, to keep the same shear |
| Flow speed in m/s | `inlet_speed` = speed x `tau_0 / W0` = speed x 2.877 |
| `V_pull` | `t_end` = travel in W0 / (`V_pull` x `tau_0 / W0`) |
| `W0` | `lamda` = `a1` W0 / `d0`, `tau_0` = `a2` `lamda` W0^2 / 3e-9, and every scaled length, time and speed |
| Alloy (`k_eq`, `m_liquidus`, `c_0`) | `d0`, then `lamda` and `tau_0` as above |

## Time

On the M3 Max, step 4 takes about 3 to 6 weeks with `dt` = 0.5, or 11 to 23 weeks with 0.13. Only no flow and 5 m/s takes about 9 to 18 days with `dt` = 0.5. See `COMPUTE_ESTIMATE.md` for the basis.

Enable restart files with `--checkpoint-every 100` before long adaptive runs. See README.md. Keep the computer awake (`caffeinate -i` before `mpirun` on a Mac).
