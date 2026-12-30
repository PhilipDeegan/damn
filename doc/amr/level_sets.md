# Level sets

`inc/damn/amr/level_sets.hpp` and the headers beside it: a model's patch fields in sets, one
allocation per set per level, and the stores it keeps per patch beside them.

| header | holds |
|---|---|
| `set_spec.hpp` | `SetSpec`: a set's name, its fields (name, quantity) and what a regrid does with it (`OnRegrid`) |
| `level_arena.hpp` | `LevelArena`: one set's memory on a level, a region per field, each the level's capacity |
| `level_tile_set.hpp` | `LevelTileSet`: a level's patches as their tiles, each tile's place in a field's slice per centering ([tile_padding.md](../core/data/tiles/tile_padding.md)) |
| `level_sets_resolver.hpp` | `LevelSetsOptions` (dimension, allocator, tiled), `LevelSetsResolver`: what a patch is in a centering's layout, per case |
| `level_sets.hpp` | `LevelSets`: a level's sets and per patch stores |
| `patch_storage.hpp` | `PatchStorage`: a patch's fields over its slices, `settle` after a regrid |
| `level_transform.hpp` | field transformers over a level's sets: every tile of every patch, one launch on the device |

`damn/core/exec/field_transform.hpp` is where a field transformer runs: on a patch, a tile, or
(through `level_transform`) a level's sets.

## Sets

Each set is one allocation per level (`LevelArena`): a region per field, every region of the
level's capacity. A field's centering is its quantity's, `centering<dim>(qty)`: a client's
quantities give it by overloads found by ADL ([centering.md](../core/geometry/centering.md)).

Every region is laid out as its centering's layout (primal or dual per direction: 2^dim of
them), the same in every field of that centering whatever its set or quantity. What a patch is in
a layout is `LevelSetsResolver`'s, per case; `LevelSets` uses only its names (`SpanLayout`,
`Spans`, a patch's `Leaves`):

| fields   | layout                              | a patch                                  |
|----------|-------------------------------------|------------------------------------------|
| untiled  | `mkn::kul::NestedSpanLayout<1>`     | a span: an offset and a size             |
| tiled    | `mkn::kul::NestedSpanLayout<2>`     | a node, its tiles the leaves             |

A leaf is a tile's values (untiled: the patch's), its alloc shape (ghosts, the primal directions'
extra node, `tile_shape`), each leaf aligned. A field's values are a `NestedSpanSet` over its
region (`LevelSets::spans(name)`): `.at(node)` the patch (tiled: `.at(node, t)` its tile t),
`node(slot, centering)` a patch's node. A patch's views can then be made from its slot alone, and
a regrid that moves a patch changes its centerings' layouts, not anything per field. Fields of one
centering hold their patches at the same places: a level wide operation over them walks their
regions together.

A layout's nodes are in memory order, free space between patches a node of its own: a freed
patch's node becomes free space (merged with its neighbours'), a placed patch takes the first free
node it fits, what it leaves free space up to the next node, so no other patch moves.

A tiled field's slice holds its tiles one after another (`GridTileSet::values`): a tile's ghosts
overlap its neighbours', so a tiled patch's slice is larger than an untiled one's, and its size
depends on its tiling.

## Per patch stores

`LevelSets<opts, Scalar, Stores...>`: a store per type, none or more, kept slot for slot beside
the fields (a model's particle arrays, one store per particle type). A store is a `SlotStore`:
`resize(slots)`, `free(slot)`, `take(other, from, to)`; `take` does not throw (it moves arrays
between slots resized before it, the values already moved). The sets take them made, empty
(`LevelSets(specs, stores...)`); laying out, freeing, placing and taking a slot does every
store's. `store<S>()` is store S, `for_each_store(fn)` walks them.

## What a regrid does

A level stays in one allocation per set. A patch has a slot there (its `Binding`'s index), a node
in each centering's layout, the space between them free. On regrid, per rank:

1. the kept patches stay where they are (their slices the regrid's sources, as the dropped
   patches' are while it reads them)
2. the new patches are placed in the free space, first fit per centering (`LevelSets::place`):
   holes left by earlier regrids, then the region's tail; if they do not all fit, they are made
   in sets of their own
3. after the regrid (`PatchStorage::settle`): the dropped patches' slots freed, their space free
   for the next regrid; the patches made apart taken in (`LevelSets::take`), every value and their
   stores with them: into the free space if they fit, else the level packed (the layouts packed
   per centering, values moved with `SpanMoves`, the memory grown if need be). The level is in one
   allocation per set again, and every patch is bound where its slices now are (its `bind()`)

Per set, what the regrid does with the values:

| `OnRegrid` | What |
|---|---|
| `move` | the values go to the new patches (the client's transfers) |
| `remap` | the layout alone: the values are set again before anything reads them |

## A patch's fields

A patch is made with a `Binding` (its level's sets, its place there): each of its fields is over
its slice (`PatchStorage::Storage_t`: a `Field` view, or a `GridTileSet` over it when tiled),
named as the view it backs. A level allocated whole is one allocation per set, its patches at
slots 0, 1, ... in order; a regrid keeps it in that allocation. A patch made without a binding
has sets of its own; the sets live while a patch bound to them does (a `shared_ptr` in its
binding).

`settle` and `level_transform` take a patch as: `binding_` (its sets and slot), `layout`,
`set_field(view_name)` (the sets' field a view is over), `bind()`, and its type's `Sets_t`.
