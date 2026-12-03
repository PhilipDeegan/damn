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

(`m = 1`, 64 B lines.) Only z needs the line rule: windows in different rows (x / y) are a row apart
in memory and share no line.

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
- Across x / y no line rule applies (only `lo + hi + 2m` cells between same phase items, for the
  nodes), so a small patch splits its threads across x / y, each item whole rows along z: rows of
  any length, the full thread count.
- Items of different lengths are fine: the rule is on the cells between same phase items, the
  items' own lengths only balance the threads' work.

## Scheduling: `schedule.cpp`

No physics: each cell's particles add 1 to the nodes around their cell, `+-1` for interp 1, `+-2`
for interp 2 and 3, particle by particle and cell by cell, the deposit repeated 100 times; a
separate load and store each (relaxed atomics), so a race loses adds and the nodes' final counts
show it (`RACE`). Patches are rows of cells, each its own nodes (a patch's slice and its ghosts),
nodes 8 B as doubles. Particles sit in their cells (`m = 0`: the deposit runs after the move and
the patch ghost exchange), so concurrent items need `lo + hi` cells between them (2 for `+-1`, 4
for `+-2`).

Particles a cell vary as the same physics nearby would: about 100, each cell its neighbour's
+-5 %, drifting along a patch (a patch starts within +-25 % of 100, cells stay within 50-200).
Every case the fastest of 5 runs; one out of line copy of the cells' loop serves every case, so the
cases differ in scheduling only.

- phases: items of equal cells in 2 colours, a colour at a time, a barrier between.
- graph: items of equal particles, each at least `lo + hi` cells, a remainder of `lo + hi` cells
  between neighbours. A remainder waits on its two items and runs on the thread finishing the
  second; a thread with nothing to run takes the next item (most particles first). No barrier.
  Neighbouring remainders share no node while the item between is at least `lo + hi` long, so
  remainders run in parallel too.
- graph, line safe remainders: `8 + lo + hi - 1` cells, so concurrent items share no cache line.

Every graph and phases run is exact; a graph with remainders one cell short is caught every time.

Pools, as damn's `ThreadPool`: pools x threads a pool, 8 threads in all. A pool's root thread takes
the next patch (most particles first) and splits it over its threads as the graph does (an item a
thread, remainders between), a barrier a patch: a pool works one patch at a time. Same levels,
speed up over serial:

| Stencil | Level | 8 x 1 | 4 x 2 | 2 x 4 | 1 x 8 | no pools: graph, large patches split |
|---|---|---|---|---|---|---|
| `+-1` | about the same | 7.59 | 7.52 | 7.41 | 5.73 | 7.64 |
| | two large | 2.57 | 5.09 | 6.73 | 4.38 | 7.81 |
| `+-2` | about the same | 7.69 | 7.43 | 6.93 | 6.25 | 7.70 |
| | two large | 2.59 | 5.03 | 5.52 | 3.34 | 7.68 |

Alike patches want many small pools: 8 x 1 is a thread a patch. One pool of 8 splits every small
patch 8 ways and waits at a barrier each. With two large patches, each is held to its pool's
threads: 8 x 1 leaves it to one thread, 1 x 8 pays the barriers on the small ones; 2 x 4 is the
best of the matrix, still behind items from every patch on one shared graph, where a large patch's
items spread over every thread and the small patches fill around them.

Built with phlop (damn's dependency, `tpp/phlop`, build line in the source's header) and run with
`SCHEDULE_SCOPES=<dir>`, each case writes a phlop scope file: per worker thread its items,
remainders (`remainder_last_finisher`, `remainder_taken`), time `idle` (graph) or at a `barrier`
(phases), and the calling thread's `run`. Scopes nest within a thread only, so each worker is its
own root. `python3 -m phlop.timing.scope_timer times <file>` prints them. At 8 threads on one patch
the graph's workers are about 1 % idle; the phases' wait 3-34 % at the barriers. On the level with
two large patches, a thread a patch leaves six of eight threads 86 % idle.

One patch of 1024 cells (9800X3D), speed up over serial, without and with the drift:

| Stencil | Threads | flat: phases | flat: graph | drift: phases | drift: graph | drift: graph, line safe |
|---|---|---|---|---|---|---|
| `+-1` | 2 | 1.97 | 1.98 | 1.83 | 1.97 | 1.95 |
| | 4 | 3.92 | 3.99 | 3.30 | 3.90 | 3.84 |
| | 8 | 7.70 | 7.77 | 6.40 | 7.72 | 7.65 |
| `+-2` | 2 | 1.99 | 1.98 | 1.84 | 1.96 | 1.95 |
| | 4 | 3.98 | 3.91 | 3.35 | 3.86 | 3.82 |
| | 8 | 7.85 | 7.81 | 6.46 | 7.62 | 7.25 |

With the same particles in every cell all three schedule equally well. With the drift, items of
equal cells hold unequal particles and each phase waits for its heaviest; items cut by particles
keep the graph near the thread count. Line safe remainders change nothing: particles sorted by cell
touch an item's edge lines only while depositing its edge cells. Patches of 16 or 64 cells are not
worth splitting: starting threads costs more.

A level, 8 threads, drifting particles: patches about the same size (32 of 256 cells, +-25 %), or
two of 4096 among 48 of about 64. Speed up over serial:

| Stencil | Level | a thread a patch | large patches split | the same, line safe | a patch at a time, phases |
|---|---|---|---|---|---|
| `+-1` | about the same | 7.86 | 7.87 | 7.87 | 5.44 |
| | two large | 2.56 | 7.70 | 7.70 | 3.11 |
| `+-2` | about the same | 7.80 | 7.83 | 7.78 | 5.17 |
| | two large | 2.58 | 7.80 | 7.53 | 2.63 |

A thread a patch, most particles first, is near the thread count when patches are alike. Patches
holding more than a thread's share of the particles hold the level to the largest one's time;
split into items and remainders they share the threads with the rest, no barrier: 7.7-7.8x where a
thread a patch is 2.6x. Splitting every patch over every thread in phases is the slowest: barriers
on small work.

## A second group of threads for the level

Per patch work can stay on pools while level work (the deposit's shared graph) runs on a second
group of as many threads, each group idle while the other works. `./schedule 100 100 8 .05
handover`: a step is per patch work (a thread a patch, most particles first, standing in for the
move) then the level's deposit as one shared graph, on the same 8 threads (1 group) or on a second
8 (2 groups: 16 threads on the 9800X3D's 16 hardware threads). Idle threads spin (`yield`) or are
descheduled (`std::atomic::wait`, a condition variable: both futex waits). Interp 1, 50 steps,
ms a step; empty jobs: both jobs empty, the wake ups alone, us a step:

| Level | Deposit | Wait | 1 group | 2 groups | empty, 1 group | empty, 2 groups |
|---|---|---|---|---|---|---|
| about the same | 100 steps | spin | 41.9 | 59.9 | 1.0 | 1.0 |
| | | atomic wait | 38.5 | 39.1 | 4.2 | 6.9 |
| | | condition variable | 38.8 | 38.9 | 8.8 | 9.1 |
| | 1 step | spin | 0.47 | 0.62 | 1.1 | 1.5 |
| | | atomic wait | 0.40 | 0.46 | 3.6 | 6.9 |
| | | condition variable | 0.46 | 0.50 | 8.2 | 9.0 |
| two large | 100 steps | spin | 81.6 | 112.8 | 1.0 | 1.2 |
| | | atomic wait | 80.4 | 79.0 | 3.3 | 7.3 |
| | | condition variable | 80.5 | 78.7 | 9.0 | 8.7 |
| | 1 step | spin | 0.81 | 1.12 | 1.1 | 2.3 |
| | | atomic wait | 0.82 | 0.82 | 3.8 | 7.1 |
| | | condition variable | 0.84 | 0.84 | 8.5 | 8.9 |

Descheduled, a second group costs nothing measurable: the same step time as one group, at
millisecond steps and at sub-millisecond ones. Spinning, the idle group's threads share cores
with the working ones (SMT siblings): 30-45 % slower steps, and even one group is ~8 % slower
spinning than sleeping. A wake up is a few microseconds (atomic wait 3-7 us a round trip of both
jobs, a condition variable ~9 us), against steps of 0.4 ms and up. The two large patches' steps
are long because the stand in move is a thread a patch.
