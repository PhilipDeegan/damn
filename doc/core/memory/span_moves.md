# Span moves

`inc/damn/core/memory/span_moves.hpp`: spans of values moved, within a block or between blocks, as
a level's memory is laid out again on regrid (its patches in the new level's order, kept ones moved,
new ones filled first elsewhere). A block is laid out as a `mkn::kul::NestedSpanSet` (fields, patches,
tiles): the moves are between its spans.

## Swap space

Values in flight need somewhere to be: a regrid's new patches are filled while the old patches,
kept or dropped, are still read where they are; moves waiting on each other need one of them out of
the way. `SwapSpace` takes spans first fit from the swap given (a `mkn::kul::SpanSet`: memory nothing
reads meanwhile, e.g. a model's step temporaries), and only what fits nowhere there from blocks of
its own. With no swap, a block: the caller pays one allocation, never more than what does not fit.

| | |
|---|---|
| `Staging<spec, T>(sizes, swap = {})` | spans of `sizes` for values in flight; `allocated()`: whether a block was needed |
| `move_spans<spec>(moves, swap = {})` | each `SpanMove{from, to}` done, within one block or across blocks |

## Ordering

A move waits while its `to` overlaps another waiting move's `from`: whatever is in its way moves
first. Moves waiting on each other (a cycle, e.g. two patches swapping places) break the cycle by
copying one `from` into swap space. A move overlapping itself (a shift by less than its size) is a
`std::memmove` on the host; on the device, where copies must not overlap, it goes through swap
space.
