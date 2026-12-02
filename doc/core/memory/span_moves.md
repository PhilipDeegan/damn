# Span moves

`inc/damn/core/memory/span_moves.hpp`: spans of values moved, within a block or between blocks, as
a level's memory is laid out again on regrid (its patches in the new level's order, kept ones moved,
new ones filled first elsewhere). A block is laid out as a `mkn::kul::NestedSpanSet` (fields, patches,
tiles): the moves are between its spans.

## Swap space

Values in flight need somewhere to be: a regrid's new patches are filled while the old patches,
kept or dropped, are still read where they are; moves waiting on each other need one of them out of
the way. `SwapSpace` takes spans first fit from the swap given (a `mkn::kul::SpanSet`: memory nothing
reads meanwhile, e.g. a model's step temporaries, apart from the values moved), and only what fits
nowhere there from blocks of its own: `Staging` asks for all its spans at once, so at most one block;
`move_spans` takes as it goes, a block per take that misses. Values are trivially copyable (copied
as bytes, on the device too). `Staging` and `SwapSpace` move, never copy: their spans may be into
their own blocks.

A staged span stands for a patch's slice, so it starts aligned as the slice would: `align` bytes,
by default the memory's (`default_align(spec)`: `aligned_bytes` on the host, where vectorised loops
over cache resident values run up to half again slower misaligned; packed on the device, where
coalesced accesses gain little). Takes from the swap start at its next aligned value, a block of its
own is allocated `align` over and used from its first aligned value, whatever the allocator. A
context wanting otherwise (packed host memory, sector aligned device memory) passes its own.
`move_spans`' temporaries, copied straight back, are packed.

| | |
|---|---|
| `Staging<spec, T>(sizes, swap = {}, align = default_align(spec))` | spans of `sizes` for values in flight; `allocated()`: whether a block was needed |
| `move_spans<spec>(moves, swap = {})` | each `SpanMove{from, to}` done, within one block or across blocks |

## Ordering

A move waits while its `to` overlaps another waiting move's `from`: whatever is in its way moves
first. When every move waits (a cycle, e.g. two patches swapping places), the `from` of a move
another one waits on is copied into swap space: that frees the waiting move, and a `from` in swap
space is never in a `to`'s way again. A move overlapping itself (a shift by less than its size) is a
`std::memmove` on the host; on the device, where copies must not overlap, it goes through swap
space.
