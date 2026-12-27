# Tiling: a patch box cut into tiles

`inc/damn/core/data/tiles/tiling_options.hpp`, `tile_set_mapper.hpp`. A tile set's tiles are the
product of the tiles' lengths along each axis. A mode gives those lengths (`tile_lengths`); the
mapper builds the tiles from them. The modes are a `TilingSpec` (`doc/core/one_of.md`):

| Mode | DAO | Lengths along an axis |
|---|---|---|
| `greedy` | `TilingOptions{min_tile_size, max_tile_size, min_patch_size_before_split, greedy_axis}` | `max_tile_size` wherever possible, a remainder below `min_tile_size` rebalanced with the previous tile; an axis not in `greedy_axis`, or shorter than `min_patch_size_before_split`, not split |
| `fit` | `TilingFit{max_tile_size}` (per axis) | the fewest tiles no longer than the axis's max, as `count` |
| `count` | `TilingCount{counts}` (per axis) | at most `counts[axis]` tiles (1: not split), the length spread over them, the longer ones first |

- `tiling_of(layout)`: a layout's `tiling`, or `default_tiling()` where it has none.
- `greedy_axis`: `TilingOptions::axes_of("x,y,z")`, any of them once. `y` alone gives slabs,
  `x,y` pencils.
- On a fine level (every side of the box even), lengths are even, so each tile's outermost ghost
  cell is on an even index, filled by the init refiner.
- `count` is an upper bound: an axis gets no more tiles than it has cells (on a fine level, cell
  pairs), as one spec tiles every patch of every level and some are small. `fit` throws instead
  for a max it can't meet (under 2 on a fine level): that fails on every fine patch, so it is a
  wrong input.
- Lengths per mode differ only in how they spread: a 22 cell axis with max 10 is greedy
  `10, 6, 6` and fit `8, 7, 7`.

Tile sets are always made with a spec (`TileSet(box, spec, ...)`, `GhostClampedTileSet(box,
ghosts, spec, ...)`); `default_tiling()` is greedy with `TilingOptions`' defaults (tiles of 4 to
10 cells, every axis), for callers with no tiling of their own.

Padding a tile's values within its patch's slice: [tile_padding.md](tile_padding.md).
