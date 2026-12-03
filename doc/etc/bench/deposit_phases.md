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

No physics: each cell adds 1 to its stencil's nodes, `w` (1000) rounds over an item's cells, a
separate load and store each (relaxed atomics), so a race loses adds and the nodes' final counts
show it (`RACE`). Patches are rows of cells, each its own nodes (a patch's slice and its ghosts).
Particles sit in their cells (`m = 0`: the deposit runs after the move and the patch ghost
exchange), so concurrent items need `lo + hi` cells between them (1, 2, 3 for orders 1, 2, 3).

- phases: items in 2 colours, a colour at a time, a barrier between.
- graph: items of at least `lo + hi` cells with a remainder of `lo + hi` cells between neighbours.
  A remainder waits on its two items and runs on the thread finishing the second; a thread with
  nothing to run takes the next item (largest first). No barrier. Neighbouring remainders share no
  node while the item between is at least `lo + hi` long, so remainders run in parallel too.

Every graph and phases run is exact. A graph with remainders one cell short is caught every time.
Items shorter than `lo + hi` (16 cells in 4 items at order 3) let neighbouring remainders race: the
split refuses them.

One patch, 8 threads at most (9800X3D), speed up over serial:

| Order | Cells | phases, 2 threads | graph, 2 | phases, 8 | graph, 8 |
|---|---|---|---|---|---|
| 1 | 64 | 1.15 | 0.81 | 0.62 | 0.52 |
| 1 | 1024 | 1.50 | 1.54 | 3.06 | 4.52 |
| 3 | 64 | 1.47 | 1.05 | 0.50 | 0.60 |
| 3 | 1024 | 1.34 | 1.46 | 4.46 | 4.05 |

A patch of 16 or 64 cells is not worth splitting: starting threads on it costs more than its work.

A level, 8 threads: patches about the same size (32 of 256 cells, +-25 %), or two of 4096 among 48
of about 64. Speed up over serial:

| Order | Level | a thread a patch | the same, large patches split | a patch at a time, phases |
|---|---|---|---|---|
| 1 | about the same | 7.18 | 7.60 | 3.24 |
| 1 | two large | 2.75 | 6.84 | 1.88 |
| 2 | about the same | 6.57 | 6.15 | 3.54 |
| 2 | two large | 2.71 | 7.56 | 1.75 |
| 3 | about the same | 7.48 | 7.86 | 4.13 |
| 3 | two large | 2.62 | 6.78 | 1.72 |

A thread a patch, largest first, is near the thread count when patches are alike. Patches larger
than a thread's share (total / threads) hold the level back to the largest one's time; split into
items and remainders, they share the threads with the rest, no barrier. Splitting every patch over
every thread in phases is the slowest: barriers on small work.
