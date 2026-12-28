# Tiled grids

`inc/damn/core/data/grid/grid_tiles.hpp`: a `GridTileSet` is a tiled field and its memory. Its
tiles are `FieldTile`s (`field_tiles.hpp`): a tile's box, its sub layout and a field view; the
values are in one buffer, a tile's after the previous one's, each tile's first value aligned
(`align`, the vectorised loops'). The tiles are the tiler's (`TileSet`, cut as the layout's
tiling: [tiling](../tiles/tiling.md)), in its order.

| Constructor | Memory |
|---|---|
| `(name, layout, qty[, value])` | its own buffer, `values(layout, qty)` long |
| `(name, layout, qty, Memory)` | a span it does not own, at least `values(layout, qty)` long: a patch's slice of a level's storage |

`values(layout, qty)` is the sum of the tiles' allocation sizes, aligned. A tile's allocation
includes its ghosts, which overlap its neighbours' tiles, so a tiled field takes more values than
the same field untiled; a level's storage sizes each patch's slice with it.

A copy of a tile set owning its buffer owns a copy of the values; a copy of one over a span views
the same span. `FieldTileSet` (`field_tiles.hpp`) is the view over the tiles, what kernels capture.
