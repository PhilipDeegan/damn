# Level graph (`exec/level_graph.hpp`)

`LevelGraph<dim>` runs work over a level's patches as one task graph: no barrier between patches,
and a patch heavier than one worker's share spread over several workers. Each patch writes its
own storage only; within a patch, work on a cell writes the nodes its `Extent` reaches.

## Workers

`init_graph(n)` starts `n` threads once (at the user's static initialization, `n` = the threads
wanted - 1). They wait at a condition variable between runs; the calling thread is worker 0 of
every run. Without `init_graph`, a graph runs on the calling thread alone. These threads are not
`ThreadPool`'s: per patch work stays on the pools, level work runs here, each group idle while
the other works (`doc/etc/bench/deposit_phases.md`: a second group costs nothing measurable).

## Building

`build(boxes, weights, setup)`: `weights[p]` is a weight a cell of `boxes[p]`, C order (the last
axis contiguous), e.g. particles a cell.

| `LevelGraphSetup` | Meaning |
|---|---|
| `extent` | `Extent::point()`: a cell writes only itself. `Extent::stencil(lo, hi)`: the nodes `lo` before to `hi` after it, on every axis |
| `separation` | `node`: pieces running at once share no node. `line`: nor a cache line along the contiguous axis (rows along the others assumed padded to whole lines) |
| `line` | `CacheLine{bytes, value_bytes}`: 64 and 8 by default, 128 bytes on some machines |
| `cut` | `slabs` across `axis`, or `blocks` across every axis (the axis with the longest items cut next) |
| `items_a_share` | a patch over a worker's share of the level's weight is cut in this many items a share, 2 by default |

A patch is cut where its weight, summed over the other axes, splits evenly. Between neighbouring
items on a cut axis sits a remainder of `lo + hi` cells (`line / value_bytes + lo + hi - 1` on the
contiguous axis for line separation); a point extent has none, its items touch. Items and
remainders are at least that long, so items never meet and run at once; a remainder covers the
nodes its neighbours share. With blocks, the remainders where cut axes cross (edges, corners) come
after the faces.

Within a patch, every two pieces whose windows meet are ordered, fewer remainder axes first, then
the earlier piece: a piece waits for every earlier piece it meets. That holds for any cut, so a
cut is only ever slow, never racy. A piece waiting for nothing is ready from the start, the
heaviest taken first.

## Running

`run(fn)` calls `fn(patch, cells)` for every piece on the workers. A worker takes the heaviest
ready piece; finishing one, it counts down every piece waiting on it, runs the first it releases
itself and makes the others ready. A worker with nothing ready yields until every piece is done.
An exception from `fn` is rethrown from `run` after every piece has run.

`build` sizes everything a run uses: `run` does not allocate, and a graph is reused every step
until the level's patches or weights change enough to rebuild.

## Measuring

`etc/bench/deposit/schedule.cpp` compares this graph's scheduling with phases and pools on one
patch and on whole levels (`doc/etc/bench/deposit_phases.md`).
