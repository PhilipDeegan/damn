# Fields

A field is a multidimensional array of one quantity on a patch: its values and its quantity,
whose centering a client gives (`centering<dim>(qty)`, found by ADL: [centering](../../geometry/centering.md)).
The quantity type is the client's: damn names none.

| Type | Header | What |
|---|---|---|
| `basic::Field<opts>` | `core/data/grid/field.hpp` | a view: its data, shape and quantity, no name; device copyable, what kernels capture |
| `Field<dim, Qty, T, alloc_mode>` | `field.hpp` | a named view |
| `Grid<NdArrayImpl, Qty>` | `grid.hpp` | owns a field's values (`field_type`: its view) |
| `TensorField<Field_t, Qty, rank>`, `VecField` (rank 1), `SymTensorField` (rank 2) | `tensorfield.hpp`, `vecfield.hpp` | a field per component, named `name_x` ... (`Component`, `component.hpp`). `Qty::TensorType<rank>` is the client's tensor quantity, and `Qty::componentsQuantities(q)` gives its components' |
| `FieldTile`, `basic::FieldTileSet`, `FieldTileSet` | `field_tiles.hpp` | a tiled field's tiles: a tile's box, its sub layout and a field view; the set, what kernels capture |
| `GridTileSet` | `grid_tiles.hpp` | a tiled field and its memory: [tiled grids](grid_tiles.md) |
| `LevelFields<alloc_mode, T>` | `level_fields.hpp` | a level's fields as one: an operation over all their buffers at once (one kernel in unified memory) |
| `BoxCopies` | `box_copies.hpp` | copies of boxes between fields of different shapes: [box copies](box_copies.md) |

## Tiles and views

- `tile_at(x, i)`, `tiles_at(i, xs...)`, `tile_count(x)`, `tile_layout(x, i)`: a tiled field's
  or tensor field's tile `i`, its count and its layout; `maybe_tile_at(x, i...)` is `x` itself
  without `i`. `tile_exec_with_layout(fn, xs...)` calls `fn(layout, tiles...)` per tile.
- `untiled_view(x)`: `x` as plain device copyable views (`basic::` types): an untiled field's
  view, a tiled one's tile set view, a tensor field's per component. A client's aggregate of
  fields gives its own by an `untiled_view_of(x)` overload, found by ADL.
- `copy_data(dst, src[, tile])`, `for_each_buffer(field, fn)`, `sync_inner_ghosts(x[, tile])`.
- `gpu::eval_on_box(fn, box, args...)` (`eval_on_box.hpp`): `fn(point, views...)` per point of
  `box`, one device launch (mkn.gpu), the args as their `untiled_view`s.
- `field_expr.hpp`: lazy expressions of fields (`expr::`), evaluated over a box by `eval_on_box`.
