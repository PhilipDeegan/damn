# Centering

`inc/damn/core/geometry/centering.hpp`: where a value sits along a direction of a cell box.
`Centering::primal` is on the nodes (cell faces), `Centering::dual` between them (cell centres).
`Centerings<dim>` gives one per direction.

- `flip(c)`: the other centering.
- `dual_offset(c)`: 1 for dual. A dual direction has one value less than a primal one over the
  same cells, and sits half a cell up.
- `primal_centering<dim>()`, `dual_centering<dim>()`: the same centering in every direction.
- `centering<dim>(c)`: a centering's own; a client's quantities give theirs by overloads found
  by ADL (doc/core/data/grid/patch_layout.md). `components_centering<dim>(components)`: each
  component's.

## Centred boxes

`inc/damn/core/geometry/centered_box.hpp`: a patch's values of one centering, from its cell box
(`cells`, AMR index space), the centering and the ghost width `gw` (the same for both
centerings). The local index space includes the ghosts and starts at 0 on the first ghost node.

| Function | |
|---|---|
| `physical_nodes(cells, c)` | the domain's values per direction: `cells + 1 - dual_offset` |
| `alloc_shape(cells, c, gw)` | the same with the ghosts: what to allocate |
| `physical_start(gw)`, `physical_end(c, n, gw)`, `ghost_end(c, n, gw)` | per direction of `n` cells, the first and last domain index and the last ghost index (local) |
| `local_domain_box(cells, c, gw)`, `local_ghost_box(cells, c, gw)` | the domain's values and all of them, local index space |
| `centered_box(cells, c)`, `centered_ghost_box(cells, c, gw)` | the same in the AMR index space: a primal direction one node longer than the cells |
| `amr_to_local(cells, x, gw)`, `local_to_amr(cells, x, gw)` | a point's or a box's index in the other space (the same shift for both centerings) |
| `next_index(c, i)`, `prev_index(c, i)` | the node of centering `c` after / before node `i` of the other centering |
| `coordinate(dx, amr, c)`, `cell_center(dx, amr)`, `cell_volume(dx)` | positions: a dual index half a cell up |
| `next<d>(p)`, `previous<d>(p)` | a point moved one along direction `d` |

## Coordinates

`inc/damn/core/geometry/coordinates.hpp`: `coordinate_vectors(dx, amr_box, centering)`, the
position of every point of a box, a vector per direction (`xyz`, `spans()`), with each point's
AMR index (`points`) in the same order.

## Yee

`inc/damn/amr/cartesian/yee.hpp`: the centerings of a Cartesian staggered (Yee) grid, 3D by
default (`yee::face<2>(d)` for 2D).

| | Centering |
|---|---|
| `yee::node()` | primal everywhere |
| `yee::cell()` | dual everywhere |
| `yee::face(d)`, `d < dim` | the face normal to `d`: primal along `d`, dual across, for a normal component or a flux through it |
| `yee::edge(d)`, `d < dim` | the edge along `d`: dual along `d`, primal across, for a tangential component |

Tests: `tst/damn/core/geometry/test_centering.cpp`, `tst/damn/core/data/grid/test_patch_layout.cpp` (coordinates).
