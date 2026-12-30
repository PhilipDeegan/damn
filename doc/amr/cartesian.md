# Cartesian (`amr/cartesian/`)

What a client on boxes of cells (the `Cartesian` lattice, doc/amr/lattice.md) shares with others
of its kind, beside damn's generic hierarchy code. The client parses its input; damn takes plain
structs.

| Header | |
|---|---|
| `hierarchy.hpp` | `Hierarchy`, `Shape`, `layout_of`, `link`: a client's levels as data |
| `patch_shape.hpp` | `PatchShape`: the patches' sizes a decomposition chops boxes to (doc/amr/decompose.md); `patch_shape_from` (the input's) |
| `links.hpp` | `Reach`, `Links`, `link`: a level's links |
| `coupling.hpp` | `coupling`: a level's `Coupling` (doc/amr/decompose.md#coupling) from the levels' `Reach` |
| `yee.hpp` | `yee::node`, `cell`, `face(d)`, `edge(d)`: the staggered grid's centerings (doc/core/geometry/centering.md) |

## Hierarchy

`Hierarchy<dim>`: a client's levels as data, model free.

| Member | |
|---|---|
| `boxes` | damn's `amr::Hierarchy`: each level's patch boxes and their ranks |
| `levels` | each level's `Links` and its step within the coarser one (`coarse_t`, `coarse_dt`, `old_t`, `substep_weight`, `ghosts_swapped`); its `generation` |
| `rank`, `n_ranks`, `topology` | the ranks the levels are spread over; `mpi()`: more than one |
| `time_ratio`, `time_ratio_powers` | a finer level's steps in a coarser one's: fixed, else `boxes.ratio` to the level's power (1: its step goes as its mesh size, 2: as its square) |
| `level_access` | refine / coarsen accessors, resolved once per patch types (fine, coarse) and pairs |

A level's `generation` is new (from `generations`, never one twice) whenever its geometry is
rebuilt (`link`): what a client keeps per decomposition is rebuilt when it differs.

`alpha(h, ln, t)`: level `ln`'s place at `t` in its coarser level's step (old data 0, new 1; 1 with
no coarser step in progress). `time_ratio(h, ln)`, `time_ratios(h)`: a level's substeps in its
coarser level's step. Its data moves across it by doc/mpi/level_transfers.md.

`link(h, ln, patches, reach)`: level `ln`'s `Links` (`link(boxes, ...)` below) for the rank's
patches, a new generation. Which model owns a level, and what moves on it, is the client's.

`Shape<dim>`: how a level's boxes become patches, set up from the client's input:

| Member | |
|---|---|
| `patches` | `PatchShape`, from `patch_shape_from(amr, boxes)`: `largest_patch_size`, else the domain and each level's domain a patch's bound; `smallest_patch_size` |
| `tiling`, `clusters` | every layout points at them |
| `planned` | levels decomposed together where every level's boxes are known (initialization with pretag or tag boxes, rebalance), taken by `decompose_level`, then cleared |

`layout_of<Layout_t>(h, shape, ln, box)`: the layout of a patch of level `ln` over `box`: its
mesh size, origin, level, and the shape's tiling and clusters.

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

## Coupling

`coupling(level, finer, ratio, exchanges)`: the `Coupling` of a level to its finer level from what
each reads, so a client gives its reach, not a band:

| Member | |
|---|---|
| `band` | `finer.coarser` (the finer level's reach into this one, its cells) in this level's cells, rounded up |
| `edge` | `level.same` times the in-step exchanges across the boundary; 0 without any |

`amr`'s coupling (`coupling.hpp`) is on boxes of cells; with `Cartesian` the default lattice, it
is expected to move here, `amr` forwarding to it.
