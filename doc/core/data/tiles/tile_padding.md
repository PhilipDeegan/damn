# Tile padding

`inc/damn/core/data/tiles/tile_padding.hpp`: how a tile's values of one centering sit in its
patch's slice of a field, the padding strategies of damn #110 chosen per tile at run time.

`TilePadding` is a run time value. Its parts combine, and all off means packed (`NoPadding`):

| Field | Strategy | Effect |
|---|---|---|
| `align` | `AlignedPadding` | the tile's first value on a multiple of this many values (0 or 1: packed) |
| `yee` | `YeePadding` | dual directions padded to the primal length, except the outermost: every centering then has the same row and plane pitch |

`tile_shape(tile, centering, ghost_width, padding)` gives a `TileShape`: its `shape` (the
values, ghosts included: `alloc_shape`, doc/core/geometry/centering.md) and its `pitch` (the
values allocated). `strides()` (C order) and `values()` follow from the pitch: a padded tile
reads like a packed one through a view that indexes with them. damn's `BoxSpan`
(`core/memory/box_span.hpp`) computes offsets from its box's shape, not these strides, so it
reads only packed tiles: padded ones need a view that takes the strides. `align` places the tile's
start in the slice, so the code laying out the tiles applies it; the shape does not depend on it.

Measurements of each padding (CPU, plamn's kernels): plamn's doc/models/tile_padding.md. Packed
with unaligned loads over each field's own strides was the fastest there.

Tests: `tst/damn/core/data/tiles/test_tile_padding.cpp`.
