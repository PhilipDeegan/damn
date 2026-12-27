# Stepper

`inc/damn/amr/stepper.hpp`: `damn::amr::Stepper<dim>` steps a hierarchy, level 0's steps by a
`StepSpec` and the finer levels' substeps by [`TimeRefinement`](time_refinement.md). It owns the
stepping; the caller's ops do the levels' work:

| The stepper | The ops |
|---|---|
| the `StepSpec`, its mode's functions | `bound(ln)`: level `ln`'s stable dt over the ranks (adaptive only) |
| where the run is in time: `Stepping` (`time()`) | `advance(ln, step)`: a level's step |
| the substeps' split, kept across steps | `prepare_step`, `first_step`, `last_step`, `synchronize`, `after_step`: `TimeRefinement`'s hooks, each optional |
| each level's substep count and dts | |
| the adaptive run stops | |
| what a restart keeps: `clock_state()`, `split_state()`, `restore()` | |

- `set(spec)`.
- `start(ops)`: from `time().start`, the levels' dts and the split afresh, a restored clock
  continued when the spec resumes it; the first step's dt (`time().dt`).
- `advance(h, ops, split)`: a level 0 step, the split made from `split` on the first; its dt. The
  levels step to the clock's end of the step (`end_of`), so the hooks' times and `time().t` agree.
- `finished()`: the spec's.

## Modes

`constant_steps(dt, step_count)` and `adaptive_steps(final_time, fine_level_substeps_max,
level0_dt_shrink_max)` make the `StepSpec`, its mode's functions chosen once (`steps::constant::`,
`steps::adaptive::`):

| Function | `constant` | `adaptive` |
|---|---|---|
| `next_dt` | `dt` | level 0's stable dt, at most what is left to `final_time` (the compensated time's: the last step ends on it) |
| `level_dt` | the table: level `ln`'s dt its coarser level's over `ln`'s time ratio | level 0 its step's; a finer level its stable dt, at most its coarser level's step: after each substep, and before a new level's first (`TimeRefinement`'s `level_dt` hook) |
| `end_of`, `end_step` | `start + n * dt`: no rounding accumulated | a Kahan sum |
| `finished` | `step_count` steps by this job | `final_time` reached |
| `resumes` | a restart's clock of the same mode and dt | a restart's clock of the same mode |

A level's time ratio is `TimeRefinementOptions::time_ratios[ln]`, else `time_ratio`, else the
refinement ratio, as `TimeRefinement`'s.

## Adaptive run stops

The adaptive run throws when:

- a stable dt is not above 0, or not finite;
- a finer level's stable dt is more than `fine_level_substeps_max` times smaller than its coarser
  level's;
- level 0's is more than `level0_dt_shrink_max` times smaller than the run's first.

## Restarts

`start` is 0, or a restart's time (`restore`): the steps are counted from it, so a restart may
change dt or the mode. A restart of the same mode, and for `constant` the same dt, continues the
clock (`StepClock`: its start, steps, Kahan compensation and the shrink limit's reference), so its
times are those of the run that kept going, bit for bit, and the split's state with it. One that
doesn't starts both afresh: the saved levels' dt bounds are the old steps'. `finished()` counts the
restarted job's steps from `restore`.

Tests: `tst/damn/amr/test_stepper.cpp`.
