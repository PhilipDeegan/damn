# Span moves

`inc/damn/core/memory/span_moves.hpp`: spans of values moved, within a block or between blocks, as
a level's memory is laid out again on regrid (its patches in the new level's order, kept ones moved,
new ones filled first elsewhere). A block is laid out as a `mkn::kul::NestedSpanSet` (fields, patches,
tiles): the moves are between its spans.

## Swap space

Values in flight need somewhere to be: a regrid's new patches are filled while the old patches,
kept or dropped, are still read where they are; moves waiting on each other need one of them out of
the way. Both take spans first fit from the swap given (a `mkn::kul::SpanSet`: memory nothing
reads meanwhile, e.g. a model's step temporaries, apart from the values moved), and only what fits
nowhere there from blocks of its own: `Staging` asks for all its spans at once, so at most one block;
`SpanMoves` takes as it goes, a block per take that misses. Values are trivially copyable (copied
as bytes, on the device too). `Staging` and `SpanMoves` move, never copy: their spans may be into
their own blocks.

A staged span stands for a patch's slice, so it starts aligned as the slice would: `align` bytes, by
default the memory's as its allocation type gives it (`default_align(spec)`): `aligned_bytes` for
`Allocators::aligned` (mkn.avx's `ALIGN()`, the build's vector width, when there; else 8, a double's
own; `-DDAMN_ALIGNED_BYTES=n` overrides it), where vectorised loops over cache resident values run up to half again slower misaligned;
packed otherwise (`cpu`, and `device`, where coalesced accesses gain little). Takes from the swap
start at its next aligned value, a block of its own is allocated `align` over and used from its
first aligned value, whatever the allocator. A context wanting otherwise passes its own.
`SpanMoves`' temporaries, copied straight back, are packed.

| | |
|---|---|
| `Staging<T, spec = {}>{sizes, swap = {}, align = default_align(spec)}()` | spans of `sizes` for values in flight; `allocated()`: whether a block was needed |
| `SpanMoves<T, spec = {}>{moves, swap = {}}()` | each `SpanMove{from, to}` done, within one block or across blocks; `join()` waits for it |

## Ordering

A move waits while its `to` overlaps another waiting move's `from`: whatever is in its way moves
first. When every move waits (a cycle, e.g. two patches swapping places), the `from` of a move
another one waits on is copied into swap space: that frees the waiting move, and a `from` in swap
space is never in a `to`'s way again. A move overlapping itself (a shift by less than its size) is a
`std::memmove` on the host; on the device, where copies must not overlap, it goes through swap
space.

## Waves, threads and streams

Moves go in waves: all those waiting on nothing at once, none in another's way. On host memory (the
spec says so) a wave runs on every thread of damn's pools (`ThreadPool`, `tile_exec`: serial with
one pool of one thread, and for a wave too small to pay for it): non overlapping moves cut into
chunks of at least 64 KiB, destination edges on cache lines so no line is written by two threads; a
move overlapping itself stays one `memmove`. Not from a pool task: the pools do not nest.

On device memory every copy is queued on the default stream (`copy_async`: no host wait, no pointer
queries), the stream keeping the waves' order: the moved values are ready for later work on that
stream, the host after a sync, as `fill_async`. On device memory, `SpanMoves` waits only in `join()`,
or in its destructor when it allocated blocks of its own that queued copies may still read.

## Construct, run, join

Nothing happens on construction: `operator()` does the work and returns the object, `join()` waits
for it (a sync on the device, nothing on the host) and returns it too, so one expression can run a
`SpanMoves` and wait: `SpanMoves{moves, swap}().join();`. A `Staging` is kept, its spans used after:
`Staging staging{sizes, swap}; staging();`. A `SpanMoves` destroyed with blocks of its own still read
by queued copies waits first.
