# Work graph (`exec/work_graph.hpp`)

`WorkGraph<dim>` runs uneven work over boxes of cells as one task graph: no barrier between
boxes, and a box heavier than one worker's share spread over several workers. Each box writes its
own storage only; within a box, work on a cell writes the nodes its `Extent` reaches. A level's
patches, a patch's tiles: whatever the boxes are, the graph only sees cells and their weights.

Boxes may share storage in groups: `build(boxes, weights)` with `weights` a
`mkn::kul::NestedSpanSet<double const, 2>`, its level 0 the groups and level 1 a leaf a box (the
boxes in leaf order, a leaf its box's weights a cell). A patch's tiles over the patch's untiled
fields are a group. The pieces of a group's boxes are ordered where they meet, as the pieces of one
box are; pieces of different groups never wait for each other, whatever their cells. The flat
`build(boxes, spans)` is every box a group of its own.

## Workers

`init_graph(n)` starts `n` threads once (at the user's static initialization, `n` = the threads
wanted - 1). They wait at a condition variable between runs; the calling thread is worker 0 of
every run. Without `init_graph`, a graph runs on the calling thread alone. These threads are not
`ThreadPool`'s: work a patch at a time stays on the pools, work over many boxes at once runs here,
each group idle while the other works (`doc/etc/bench/deposit_phases.md`: a second group costs
nothing measurable).

A run takes the threads of its calling thread's range and the caller itself. The range
(`WorkerRange{first, count}`, threads numbered from 1) is set for a scope with
`WorkersScope{range}`, a thread local; by default it is every thread. `GraphWorkers::size()` is a
run's workers from the calling thread, and `build`'s default worker count, so a graph built in a
scope is cut for its range; `all()` is every thread and the caller. Two jobs share the threads by
running from two threads over disjoint ranges: their runs go at once, each on its own threads.
How many threads a job should get, in a given context, is a measurement: the ranges are the
control.

A thread belongs to one run at a time, from the run's start to its end (the caller's work
included). A run over a thread another run holds (a range overlapping one in flight, from another
thread) throws `std::logic_error`, as does a run nested in a piece and `init_graph` during a run;
the run in flight finishes, and a nested one's error is rethrown from it.

## Building

`build(boxes, weights, setup)`: `weights[b]` is a weight a cell of `boxes[b]`, C order (the last
axis contiguous), e.g. particles a cell.

| `WorkGraphSetup` | Meaning |
|---|---|
| `extent` | `Extent::point()`: a cell writes only itself. `Extent::stencil(lo, hi)`: the nodes `lo` before to `hi` after it, on every axis |
| `separation` | `node`: pieces running at once share no node. `line`: nor a cache line along the contiguous axis (rows along the others assumed padded to whole lines) |
| `line` | `CacheLine{bytes, value_bytes}`: 64 and 8 by default, 128 bytes on some machines |
| `cut` | `slabs` across `axis`, or `blocks` across every axis (the axis with the longest items cut next) |
| `items_a_share` | a box over a worker's share of the total weight is cut in this many items a share, 2 by default |

A box no heavier than a worker's share is one piece, its weight its cells' sum: no other pass over
its cells.
A box is cut where its weight, summed over the other axes, splits evenly. Between neighbouring
items on a cut axis sits a remainder of `lo + hi` cells (`line / value_bytes + lo + hi - 1` on the
contiguous axis for line separation); a point extent has none, its items touch. Items and
remainders are at least that long, so items never meet and run at once; a remainder covers the
nodes its neighbours share. With blocks, the remainders where cut axes cross (edges, corners) come
after the faces.

Within a box, every two pieces whose windows meet are ordered, fewer remainder axes first, then
the earlier piece: a piece waits for every earlier piece it meets. That holds for any cut, so a
cut is only ever slow, never racy. A piece waiting for nothing is ready from the start, the
heaviest taken first.

## Running

`run(fn)` calls `fn(box, cells)` for every piece on the workers: the box's index and the piece's
cells. A worker takes the heaviest ready piece; finishing one, it counts down every piece waiting
on it, runs the first it releases itself and makes the others ready. A worker with nothing ready
yields until every piece is done. An exception from `fn` is rethrown from `run` after every piece
has run.

`build` sizes everything a run uses, and keeps what it sized: `run` does not allocate, and a
rebuild allocates only for more than any build before it needed (pieces, meetings between them,
cells along a cut axis), so a graph rebuilt every step from the weights of the moment soon stops
allocating. The meetings are one list, so weight moving between boxes doesn't allocate where their
number stays the same.

## Measuring

`etc/bench/deposit/schedule.cpp` compares this graph's scheduling with phases and pools on one
patch and on whole levels (`doc/etc/bench/deposit_phases.md`).

## Weights over grouped boxes (`exec/work_graph_weights.hpp`)

`GroupedWeights` gives `WorkGraph::build` its weights when boxes come in groups sharing storage (a
patch's tiles over its fields): a `NestedSpanSet`, the groups its level 0 and each box a leaf of
a weight per cell. The layout is kept while the grouping and the boxes' sizes are (between
regrids); only the weights are copied each time. Tests:
`tst/damn/core/exec/test_work_graph_weights.cpp`.
