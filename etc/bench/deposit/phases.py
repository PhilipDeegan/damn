#!/usr/bin/env python3
"""
A row of a patch along z (contiguous) split in work items (ranges of cells, of any lengths), the
items run one phase at a time, a thread an item: which values each thread writes in each phase (its
item's window: the cells, the weights' reach and the cells a particle may have moved out) and the
cache lines two threads write in the same phase, at the worst alignment of the lines (false
sharing). doc/etc/bench/deposit_phases.md

  ./phases.py                                the doc's cases
  ./phases.py order phases len len ...       one row: items of these lengths, in order, phases
                                             taken in turn (item i in phase i % phases)
"""

import sys

LINE = 8  # values a cache line: 64 B of doubles
REACH = {1: (0, 1), 2: (1, 1), 3: (1, 2)}  # nodes before / after a particle's cell, per order


def label(i):
    """a, b, .. z, aa, ab ..: any number of items or phases"""
    out = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        out = chr(ord("a") + r) + out
    return out


def separator(order, m=1, c=LINE):
    """cells between two same phase windows for them to share no line, any alignment"""
    lo, hi = REACH[order]
    return c + lo + hi + 2 * m - 1


def shared_lines(windows_by_thread, c=LINE):
    """offsets of the lines (0..c-1) at which two threads write one line, and the lines"""
    worst = None
    for off in range(c):
        lines = [{(v + off) // c for v in vals} for vals in windows_by_thread]
        both = set()
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                both |= lines[i] & lines[j]
        if both and (worst is None or len(both) > len(worst[1])):
            worst = (off, both)
    return worst


def show(order, phases, lengths, m=1, ghosts=4, c=LINE):
    lo, hi = REACH[order]
    n = sum(lengths)
    starts = [sum(lengths[:i]) for i in range(len(lengths))]
    vals = n + 1 + 2 * ghosts  # nodes 0..n and the ghosts
    # a column a node, as wide as the widest item or thread label
    w = max(max(len(label(k)) for k in range(len(lengths))), len(str(len(lengths) - 1)))
    out = [
        f"{n} cells, items {' + '.join(map(str, lengths))}, {phases} phases, order {order}"
        f" (reach {lo} before, {hi} after), moved {m}: same phase windows share no line when the"
        f" cells between them are at least {separator(order, m, c)}",
        "",
        "node    "
        + "".join(
            (str((i - ghosts) % 10) if 0 <= i - ghosts <= n else "g").rjust(w) for i in range(vals)
        ),
        "item    "
        + "".join(
            (
                next(label(k) for k in range(len(lengths)) if starts[k] <= i - ghosts < starts[k] + lengths[k])
                if 0 <= i - ghosts < n
                else ""
            ).rjust(w)
            for i in range(vals)
        ),
    ]
    clean = True
    for phase in range(phases):
        items = [k for k in range(len(lengths)) if k % phases == phase]
        writes = []
        who = [set() for _ in range(vals)]
        for thread, k in enumerate(items):
            first = starts[k] - m - lo + ghosts
            last = starts[k] + lengths[k] - 1 + m + hi + ghosts
            writes.append(set(range(first, last + 1)))
            for i in range(first, last + 1):
                who[i].add(thread)
        row = "".join(("X" if len(t) > 1 else (str(min(t)) if t else ".")).rjust(w) for t in who)
        names = ",".join(label(k) for k in items)
        out.append(f"phase {label(phase).upper():<2}{row}   items {names}: threads 0..{len(items) - 1}")
        worst = shared_lines(writes, c) if len(writes) > 1 else None
        if worst:
            clean = False
            off, lines = worst
            mark = "".join(("!" if (i + off) // c in lines else "").rjust(w) for i in range(vals))
            out.append("        " + mark + "   a line two threads write (worst alignment)")
    out.append("no line shared at any alignment" if clean else "")
    return "\n".join(out).rstrip()


CASES = [  # order, phases, item lengths
    (1, 2, [5, 5, 5, 5]),
    (1, 2, [8, 8, 8]),
    (1, 2, [7, 10, 7]),
    (3, 2, [6, 12, 6]),
    (1, 2, [10, 10, 10, 10]),
    (3, 2, [12, 12, 12, 12]),
    (3, 3, [6, 6, 6, 6, 6, 6]),
]

if __name__ == "__main__":
    if len(sys.argv) > 3:
        args = list(map(int, sys.argv[1:]))
        print(show(args[0], args[1], args[2:]))
    else:
        print("\n\n".join(show(*case) for case in CASES))
