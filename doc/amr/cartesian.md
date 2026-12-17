# Cartesian (`amr/cartesian/`)

What a client on boxes of cells (the `Cartesian` lattice, doc/amr/lattice.md) shares with others
of its kind, beside damn's generic hierarchy code. The client parses its input; damn takes plain
structs.

| Header | |
|---|---|
| `patch_shape.hpp` | `PatchShape`: the patches' sizes a decomposition chops boxes to (doc/amr/decompose.md) |
| `links.hpp` | `Reach`, `Links`, `link`: a level's links |

## Links

`link(h, ln, patches, rank, topology, reach)`: level `ln`'s links for rank's `patches`, in the
order of its level data:

| Member | |
|---|---|
| `neighbours` | the level's neighbours (`make_neighbours`, `reach.same` cells) |
| `to_coarser` | the map to level `ln - 1` (`make_level_map`, `reach.coarser` cells); none on level 0 |
| `level_ghost_cells` | per patch, its box grown by `reach.ghosts` less what the level's patches cover: the ghost cells the coarser level fills |

`Reach` is the client's: how far its data reaches outside a patch (a ghost width plus the nodes
its stencils read, a split particle's parent, ...).
