# Deposit phases along the contiguous dimension

How a deposit's work items can share a row of a patch along z (C order: z contiguous) between
threads without two threads writing one cache line at once. Drawn by `etc/bench/deposit/phases.py`
(`./phases.py order phases len len ...` for any row); measured in `deposit.md`.

## Terms

- Work item: a range of cells (along z here), its particles deposited by one thread. Items need not
  be the same length.
- Window: the values an item writes: its cells' nodes, the weights' reach (`lo` nodes before a
  particle's cell, `hi` after: order 1 `0, 1`, order 2 `1, 1`, order 3 `1, 2`) and `m` cells a
  particle may have moved out of the item since it was sorted (1 under CFL, 0 if sorted just
  before).
- Phase: items run at the same time, a thread each; a barrier between phases. Items alternate
  phases along the row, so items of one phase have the items of the others between them.

## The rule

A particle writes `lo + hi + 1` contiguous values a row (2, 3, 4 for orders 1, 2, 3), never more
than a line holds: one line a row, or two where the row crosses a line's end, and a line a row for
its `(o + 1)^2` rows across x / y. Touching several lines is a particle's own memory traffic, cheap
when particles sorted by cell reuse them; the only rule is between threads running at once.

Two windows of one phase write no common node when the cells between their items are at least
`lo + hi + 2m`. They write no common cache line, wherever the lines fall, when those cells are at
least `c + lo + hi + 2m - 1` (`c` values a line: 8 doubles in 64 B): the nearest values the two
windows write are then a line apart. A window spanning several lines, and lines shared with the
items in between, are fine: what must not happen is two threads writing one line at the same time,
and the items in between run in another phase.

| | order 1 | order 2 | order 3 |
|---|---|---|---|
| no common node: cells between | 3 | 4 | 5 |
| no common line: cells between | 10 | 11 | 12 |

(`m = 1`, 64 B lines.) Windows in different rows (x / y) share a line only where one row's end and
the next row's start meet in memory: never when rows are padded to whole lines (a row of nodes a
multiple of 8 values), else an item ending one row and an item starting the next need the line rule
between them too.

Aligning items to lines does not help: the reach spills into the neighbouring line on each side,
so items starting on line boundaries need 16 cells between them (two lines), more than the rule.

## Rows

Each diagram: the row's nodes (`g`: ghosts), its items, then per phase the values each thread
writes (`0`, `1`; `.` none) and, under a phase, `!` over a line two threads write at the alignment
of the lines that shares most.

Four items of 5 on 20 cells, order 1: 5 cells between same phase items, under the 10 needed. Lines
shared in both phases:

```

```

Three items of 8 on 24 cells, order 1: 8 between, still under 10:

```
phase A ...00000000..11111111........   items a,c: threads 0..1
                !!!!!!!!                a line two threads write (worst alignment)
phase B ........00000000..11111111...   items b,d: threads 0..1
                       !!!!!!!!         a line two threads write (worst alignment)
```

The same 24 cells, the middle item 10 long: no line shared at any alignment. Phase B has one item, a
thread:

```

```

Order 3 needs 12 between: items 6 + 12 + 6 on 24 cells:

```
phase A ...00000000000.....11111111111...   items a,c: threads 0..1
                     !!!!!!!!               a line two threads write (worst alignment)
phase B ...........00000000000...........   items b: threads 0..0
```

Two threads in every phase need four items: 40 cells at order 1 (items of 10), 48 at order 3 (12):

```

```

```
phase A ...0000000000.......1111111111...   items a,c: threads 0..1
phase B ..........0000000000000..........   items b: threads 0..0
no line shared at any alignment
```

Three phases: same phase items have two items between them, so each item needs half the rule (6 at
order 3), at the cost of a third barrier:

```

```

## For a patch

- Along z, `n` cells give two threads a phase from `4 x` the rule in every phase (40 / 48 cells),
  or from the rule plus two items (24 cells: `7 + 10 + 7`, `6 + 12 + 6`) with one thread in the
  middle item's phase: about 1.4x serial, not 2x.
- Across x / y, with rows padded to whole lines, no line rule applies (only `lo + hi + 2m` cells
  between same phase items, for the nodes), so a small patch splits its threads across x / y, each
  item whole rows along z: rows of any length, the full thread count. Unpadded, rows meeting in
  one line need the line rule at their ends.
- Items of different lengths are fine: the rule is on the cells between same phase items, the
  items' own lengths only balance the threads' work.

## Scheduling: `schedule.cpp`

How to share a deposit's work between threads, simulated without physics. Each cell's particles
add 1 to the nodes around their cell (`+-1` for interp 1, `+-2` for interp 2 and 3), particle by
particle and cell by cell, the deposit repeated 100 times: a separate load and store each (relaxed
atomics), so a race loses adds and the nodes' final counts show it (`RACE`). Patches are rows of
cells, each its own nodes (a patch's slice and its ghosts), nodes 8 B as doubles. Particles sit in
their cells (`m = 0`: the deposit runs after the move and the patch ghost exchange), so items
running at once need `lo + hi` cells between them (2 for `+-1`, 4 for `+-2`).

Particles a cell vary as the same physics nearby would: about 100, each cell its neighbour's
+-5 %, drifting along a patch (a patch starts within +-25 % of 100, cells stay within 50-200).

| | |
|---|---|
| CPU | AMD Ryzen 7 9800X3D, 8 cores (SMT siblings unused), 96 MiB L3 |
| Memory | 64 GiB |
| Compiler | g++ 14.2, `-O3 -march=native` |
| OS | Debian 13, Linux 6.12 |

Method: `schedule.py` runs each case alone in a fresh process, 10 times (rounds over all the
cases); each process runs the case once untimed, a warm up that is also the case's test (it must
end exact, else nothing is timed), then once timed. Reported: the mean of the 10, its spread
(standard deviation, % of the mean), and the speed up over the mean of its context's serial case.
The workers start once, at static initialization: the calling thread is worker 0, a thread a
further physical core, each pinned to its core and waiting at a condition variable between runs,
so no case starts threads. A run is timed from the workers' release to the last one's end; no
check runs inside it. One out of line copy of the cells' loop serves every case, so the cases
differ in scheduling only.

The strategies:

- phases: items of equal cells (the first one the remainder too) in 2 colours, a colour at a time,
  a barrier between.
- graph: items of equal particles, each at least `lo + hi` cells, a remainder of `lo + hi` cells
  between neighbours. A remainder waits on its two items and runs on the thread finishing the
  second; a thread with nothing to run takes the next item (most particles first). No barrier.
  Neighbouring remainders share no node while the item between is at least `lo + hi` long, so
  remainders run in parallel too.
- graph, line safe remainders: remainders and items at least `8 + lo + hi - 1` cells, so neither
  two items nor two remainders running at once share a cache line.

Every case ended exact in every run. That the counts catch a race is `./schedule --test`, run on
its own: the graph must end exact and, with remainders a cell short, lose updates (likely, not
forced: at least 100 steps, up to 20 tries).

One patch of 1024 cells, speed up over serial, with the same particles in every cell (flat) and
with the drift:

| Stencil | Threads | flat: phases | flat: graph | drift: phases | drift: graph | drift: graph, line safe |
|---|---|---|---|---|---|---|
| `+-1` | 2 | 1.97 | 1.95 | 1.84 | 1.98 | 1.96 |
| | 4 | 3.84 | 3.83 | 3.35 | 3.95 | 3.87 |
| | 8 | 7.51 | 7.46 | 6.45 | 7.59 | 7.59 |
| `+-2` | 2 | 1.98 | 1.97 | 1.85 | 1.98 | 1.95 |
| | 4 | 3.97 | 3.89 | 3.37 | 3.85 | 3.84 |
| | 8 | 7.52 | 7.30 | 6.37 | 7.65 | 7.47 |

(Spreads 0.2-3 %, up to 8 % in the flat 8 thread rows.) With flat particles all schedule alike.
With the drift, items of equal cells hold unequal particles and each phase waits for its heaviest;
items cut by particles keep the graph near the thread count. Line safe remainders change nothing
measurable: particles sorted by cell touch an item's edge lines only while depositing its edge
cells. Patches of 16 or 64 cells are not worth splitting.

A level on 8 threads, drifting particles: patches about the same size (32 of 256 cells, +-25 %), or
two of 4096 among 48 of about 64. Pools as damn's `ThreadPool`, pools x threads a pool: a pool's
root thread takes the next patch (most particles first) and splits it over its threads as the graph
does, a barrier a patch (a pool works one patch at a time); 8 x 1 is a thread a patch. Phases, a
patch at a time: each patch split in phases over all 8 threads. Speed up over serial:

| Stencil | Level | a thread a patch | graph, large split | line safe | pools 4 x 2 | 2 x 4 | 1 x 8 | phases a patch at a time |
|---|---|---|---|---|---|---|---|---|
| `+-1` | about the same | 7.84 | 7.85 | 7.85 | 7.72 | 7.40 | 6.45 | 5.97 |
| | two large | 2.57 | 7.84 | 7.84 | 5.10 | 6.76 | 4.38 | 3.07 |
| `+-2` | about the same | 7.67 | 7.84 | 7.83 | 7.60 | 7.32 | 6.55 | 5.97 |
| | two large | 2.60 | 7.88 | 7.90 | 5.02 | 6.75 | 3.38 | 2.68 |

(Spreads 0.2-4 %, `+-2` a thread a patch on alike patches 5.6 %.)

A thread a patch, most particles first, is near the thread count when patches are alike. Patches
holding more than a thread's share of the particles hold the level to the largest one's time
(2.6x). In one graph over the whole level, a large patch's items spread over every thread and the
small patches fill around them, no barrier: 7.8-7.9x. Pools hold each patch to its pool's threads:
alike patches want many small pools, two large patches 2 x 4 at best (6.8x), and one pool of 8
pays a barrier on each small patch. Splitting every patch in phases is the slowest.

Built with phlop (damn's dependency, `tpp/phlop`, build line in the source's header) and run with
`SCHEDULE_SCOPES=<dir>`, a case writes a phlop scope file: per worker its items, remainders
(`remainder_last_finisher`, `remainder_taken`), time `idle` (graph) or at a `barrier` (phases),
pools' `patch` and `waiting_for_patch`, and the calling thread's `run`. Scopes nest within a thread
only, so each worker is its own root. `python3 -m phlop.timing.scope_timer times <file>` prints
them.

## A second group of threads for the level

Per patch work can stay on pools while level work (the deposit's shared graph) runs on a second
group of as many threads, each group idle while the other works. A step is per patch work (a
thread a patch, most particles first, standing in for the move) then the level's deposit as one
shared graph, on the same 8 workers (1 group) or on a second 8 (2 groups): the calling thread is
worker 0 of both, the other workers pinned so each core holds one worker of each group. Idle
workers spin (`yield`) or are descheduled (`std::atomic::wait`, a condition variable: both futex
waits). Interp 1, `schedule.py --match handover`: ms a step, and with both jobs empty (the wake ups
alone) us a step:

| Level | Deposit | Wait | 1 group | 2 groups | empty, 1 group | empty, 2 groups |
|---|---|---|---|---|---|---|
| about the same | 100 steps | spin | 37.9 | 37.7 | 0.9 | 1.4 |
| | | atomic wait | 37.8 | 38.0 | 1.9 | 7.9 |
| | | condition variable | 38.0 | 38.2 | 7.5 | 8.2 |
| | 1 step | spin | 0.387 | 0.386 | 0.9 | 1.4 |
| | | atomic wait | 0.389 | 0.390 | 1.9 | 8 * |
| | | condition variable | 0.390 | 0.390 | 7.6 | 7.7 |
| two large | 100 steps | spin | 78.1 | 78.0 | 0.9 | 1.4 |
| | | atomic wait | 77.8 | 77.8 | 1.7 | 8.1 |
| | | condition variable | 77.9 | 78.0 | 7.5 | 7.6 |
| | 1 step | spin | 0.784 | 0.781 | 1.0 | 1.4 |
| | | atomic wait | 0.833 | 0.788 | 1.8 | 8.1 |
| | | condition variable | 0.792 | 0.790 | 7.7 | 7.7 |

(\* one run of 10 far out: mean 20.6, the others about 8. Atomic wait's 1 group steps on two large,
1 step: one run out, spread 16 %.)

A second group costs nothing measurable, whichever way its workers wait: steps are the same with
one group or two, at milliseconds and below. Pinned, an idle worker shares its core with the
working one and, spinning, yields it back to it. Spinning still keeps every core busy (about 800 %
CPU throughout), taking them from anything else on the node, for wake ups of 1 us; descheduled,
they cost nothing while idle, for wake ups of a few us (2-8 us a round trip of both jobs) against
steps of 0.4 ms and up. A condition variable is the usual choice.
