# Decomposition log

What a running hierarchy's decomposition costs, a JSON line per event, for load balancing work:
`DecompositionLog` (`amr/decomposition_log.hpp`) is its state, `damn::mpi::record`
(`mpi/decomposition_log.hpp`) writes a line.

`DecompositionLog::from(path, every)`: `path` empty is off; `every` (>= 0) is the client's
cadence of lines written whether or not anything changed (`always`). `damn::mpi::open_log(log,
h)` truncates the file on rank 0; a client calls it last of its setup, so a run rejected before
keeps the previous log.

`record(log, h, at, reach, weights_of, fields)` is collective: the busy times are summed over the
ranks, and rank 0, which writes the line, tells the others whether it could. Every rank calls it
at the same points, and `weights_of` gives every rank the same weights, all of a level's patches'
(rank 0's are written). It writes nothing unless the log is on and, unless `at.always`, some
level's boxes or owners changed since the last line. `open_log` and `record` throw on every rank
if rank 0 cannot write the file; the log is then as it was (its busy time, its last line kept).

## A line

`at`'s event, `t` and step; the hierarchy's frame (`domain`, `periodic`, `ratio`, `dl`: `at`'s
cell width, `reach`), then the client's own keys (`fields(os)` writes each as `,"key":value`);
`busy_steps`, the steps since the last line (0 for a line within a step); each rank's node; then
per level:

| Key | What |
|---|---|
| `patches` | `[lower, upper, rank]` each: the decomposition itself |
| `weights` | `weights_of(ln, boxes)`, each patch's, every rank's the same |
| `metrics` | `metrics(h, topology, reach, weights)` (doc/amr/metrics.md): `cells`, `smallest_patch`, `imbalance`, `weight` per rank, `ghost_cells` and `coarse_cells` by Distance, `ghost_box_cells` (every patch's grown box less the patch: level ghosts and physical boundary cells are `ghost_box_cells` less `ghost_cells`) |
| `busy` | seconds of work per patch since the last line, summed over the ranks; `busy_rank`: each rank's |
| `removed_levels` | a level the last line had and this one has not: its `busy` and `busy_rank`, the work it did before it was removed |
| `migration` | `migration` from the last line's decomposition (`moved` and `refined` cells by Distance), when there is one |

## Busy time

A client adds each patch's seconds of work to `busy_of(ln, box)` while `timing` is on. The time
belongs to the patches of the last line's level, the decomposition that did the work: a level new
since has none. A line clears it.

Tests: `tst/damn/mpi/test_mpi_decomposition_log.cpp`.
