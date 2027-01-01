# Computing time estimate

**Short answer: on a MacBook Pro M3 Max, a meaningful answer takes about 2 to 4 weeks of continuous running if `dt` = 0.5 is accurate enough, or 6 to 12 weeks with the current `dt` = 0.13.**

These are preliminary estimates. Measure the target machine before planning a campaign. Use the last section to correct them.

## Assumptions

- **Machine:** M3 Max with 16 cores. 80% is about 12 processes (`mpirun -n 12`).
- **Setup:** the current defaults, with a front speed of 0.03 m/s and the finest cell at 0.78 W0.
- **Growth:** the front moves 10 um in the large box and 5 um in the medium box.

## One run on the M3 Max

| Scenario | Box (W0) | Memory | `dt` = 0.13 | `dt` = 0.5 |
|---|---|---|---|---|
| Verification (`--verify`) | tiny | < 2 GB | 5-15 min | - |
| Medium, for `dt` and mesh checks | 250 x 1500 | about 8 GB | 1-2.5 days | 7-16 hours |
| Large, no flow | 500 x 3000 | about 8 GB | 4-8 days | 1-2 days |
| Large, with flow | 500 x 3000 | 20-30 GB | 7-15 days | 2-4 days |

The large runs take about 89,000 steps with `dt` = 0.13 and 23,000 with `dt` = 0.5.

## Complete studies on the M3 Max

Runs are done one after another.

| Study | Large runs | `dt` = 0.13 | `dt` = 0.5 |
|---|---|---|---|
| **Minimum meaningful:** no flow and 5 m/s, 3 random starts each, plus `dt` and mesh checks | 6 | 6-12 weeks | **2-4 weeks** |
| **Full:** 0, 1, 3 and 5 m/s, 3 random starts each, checks not included | 12 | 11-23 weeks | 3-6 weeks |

The minimum study shows whether a strong flow changes the microstructure. The full study also shows from what speed.

## Which machine

| Machine | Good for |
|---|---|
| M3 Max, 36 GB | Tests, medium box, large box without flow. Tight with flow. |
| M3 Max, 48 GB or more | Minimum study |
| Cluster, 16-32 cores and 64 GB per run | Full study, since all 12 runs can go at the same time |

A GPU does not help, because the MUMPS solver used here runs on the CPU.

## Before a long run

- Keep `fields_every` at about 500. A value of 10 could write a few hundred GB in one large run.
- Keep the Mac plugged in and awake, with one thread per process:

```bash
export OMP_NUM_THREADS=1
caffeinate -i mpirun -n 12 python main.py
```

## Correct the estimate

1. Run `mpirun -n 12 python main.py --steps 100`.
2. Read the seconds per step in the column `s_per_step`.
3. Multiply by 3 to 4, since the mesh grows with the dendrites.
4. Multiply by the number of steps (89,000 or 23,000).

These estimates correspond to an average of 7 to 15 s per step with flow and 4 to 8 s without.

## Basis

The mesh is estimated to grow from about 98,000 to 473,000 triangles, which gives about 2.1 million flow unknowns. Matrix factorization was timed on one core of a desktop PC with a different solver (SuperLU), up to 0.4 million flow unknowns. The step times for MUMPS on 12 cores are judged from that and were not measured on a Mac.

## Measured 100-step trial on macOS

DOLFINx 0.10.0, Python 3.12.13, PETSc4py 3.25.6. One process completed
100 default-physics steps with adaptive refinement and checkpointing in
294.63 seconds elapsed. Maximum resident set size was 3.82 GiB according
to macOS /usr/bin/time -l. No solver warnings or time-step retries appeared.
The initial portion overlapped other tests, including an interrupted
12-rank trial. This is a short feasibility measurement, not a scaling study.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
/usr/bin/time -l python main.py --steps 100 --checkpoint-every 20 --set output.log_every=5
```

Restarting the step-20 checkpoint reproduced all non-timing columns at
step 25 exactly. At step 100 the tip reached only 0.117 micrometres,
less than the 0.6 micrometre sampling depth. Spacing and segregation
are unavailable at this stage. Do not extrapolate early growth to mature
dendrites or use this trial to select a production time step.
