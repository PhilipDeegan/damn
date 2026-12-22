# A coarse step's schedule

`etc/bench/exec/step.cpp`: one coarse step of a refined hierarchy as one task graph on
`core::Executor`, without physics. Each task busy waits its modelled cost, so schedules of the same
work compare at any size: there are no particles and no fields, only boxes and costs. The header
has the build and run lines and every option.

## The model

- Levels: level 0 is the domain (`--cells`). Level `l > 0` is a slab centred in y, `--fine[l - 1]`
  of the coarser level's y extent, over the whole of x (and z). Every level is cut into patches of
  `--patch` cells a side.
- Costs: a patch's step is `amr::measured_hybrid()` of its box and its particles. A cell has
  `--ppc` particles on level 0, times `--split / ratio^dim` on each finer level (`--split`: the
  particles a coarse one splits into, by default `ratio^dim`, the same a cell).
- A level's step: `--stages` stages, each its patches' share of their cost, as chunks of
  consecutive patches (`--chunks` a thread). After each stage comes a fill: `--fill-main` of it
  serial on the main thread, the rest as pieces on the workers. The fills together cost `--fill`
  of the stages.
- Time refinement: level `l + 1` steps twice for each step of level `l`, after the step it refines
  (L0, L1, L2, L2, L1, L2, L2).
- Near and far: a level's patches within `--band` cells (per level, in its own cells) of the finer
  level's y extent are near. The finer steps read them. The rest are far: the finer steps do not
  read them, and they are due only by the level's next step. How much of a level is far depends on
  tagging; `--fine` and `--band` set it.

## Schedules

| Schedule | What |
|---|---|
| `lockstep` | every level whole, in order, one group of `--threads` |
| `groups` | level 0's far part alongside the finer levels, in a second worker group (`--groups finer,coarse`, each taking the other's tasks when idle); a far fill only after the next finer step's end |
| `priority0` | level 0 split as in `groups`, one group; the near and finer work first (priority 0), the far work when none is ready, a far fill as soon as it is ready |
| `priority` | every level with a finer one split; a far part is the more urgent the sooner it is due (a finer level's first) |

Each prints the modelled step (median of `--steps`), the workers' busy share, the critical path
(unlimited threads), the workers' work over the threads, and the main thread's serial work.

## Scale

`--scale` turns modelled seconds into real ones. The executor hands out tasks under one lock, a few
microseconds each: tasks shorter than about 100 us time that, not the schedule, and the bench warns
on stderr. A modelled step of seconds of real time is safe.

## Results

16 workers and the main thread, 16 cores (32 logical), unpinned. Modelled seconds a coarse step.

L0 10000 x 10000, L1 10 % of L0, L2 10 % of L1 (`--cells 10000,10000 --fine 0.1,0.1`), patch 10,
scale 1e-2. L0 is 41 % of the compute, 898k of its 1M patches far from L1, 356k of L1's 400k far
from L2:

| Schedule | main 10 % of a fill | main 2 % |
|---|---|---|
| lockstep | 440 | 341 |
| groups | 411 | 332 |
| priority0 | 382 | 327 |
| priority | 340 | 325 |
| work / threads | 307 | 313 |

- With main's serial share at 10 %, priorities run the far work while main fills: 23 % under
  lockstep, 17 % under `groups`, 90 % busy.
- With main at 2 %, every schedule is within 4-9 % of the bound: a level of a million patches keeps
  the workers busy alone. A schedule hides main's serial time, and a leaner main removes it.
- When level 0 is small against the finer levels, its far part has little to fill the gaps with
  (L1 50 % of L0, L2 50 % of L1: L0 is 5 % of the compute).

## Limits

- A fill is a fixed share of the stages' cost, not of the ghost cells: larger patches do not make
  fills cheaper here, as they would.
- One rank: no MPI.
- `--fill`, `--fill-main` and the stage weights are estimates, to be fitted to measured runs.
