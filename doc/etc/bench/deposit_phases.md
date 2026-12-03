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
