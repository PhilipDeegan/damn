# Patch layout

`inc/damn/core/data/grid/patch_layout.hpp`: one patch's mesh, and free functions over it.

`PatchLayout<options>` takes the client's options (a structural value with `dimension` and
`field_ghost_width`) and holds the patch's `cells` (AMR index space), `dx`, `origin` (the first
cell's lower corner), `level`, and pointers to the patch's `tiling` (null: `default_tiling()`,
`tiling_of(L)`, tiling_options.hpp) and its level's `clusters` (doc/core/data/clusters.md). `IsPatchLayout<T>`
matches it and types derived from it.

## Quantities

The functions take `qty`: a client's quantity, anything carrying one, or a centering
(doc/core/geometry/centering.md). `centering(L, qty)` resolves it through `centering<dim>(x)`:

- a `Centerings<dim>` is its own;
- what has `physicalQuantity()` (`HasPhysicalQuantity`, `core/geometry/centering.hpp`)
  takes its quantity's;
- a client's quantity, by the client's own `centering<dim>(qty)` overload, found by ADL in the
  quantity's namespace. Declare it beside the quantity type, so code naming the quantity has it.

`components_centering<dim>(components)` gives each component's (a vector's, a tensor's).

## Functions

| Function | |
|---|---|
| `cell_count(L)` | cells per direction |
| `alloc_shape(L, qty)`, `physical_nodes(L, qty)` | the values to allocate (ghosts included), the domain's |
| `domain_box(L, qty)`, `ghost_box(L, qty)` | the domain's values and all of them, local index space (ghosts included, the first ghost node at 0) |
| `centered_box(L, qty)`, `centered_ghost_box(L, qty)` | the same in the AMR index space |
| `to_local(L, x)`, `to_amr(L, x)`, `for_each_amr_local(L, amr_box, fn)` | a point's or a box's index in the other space; `fn(amr, local)` per point |
| `coordinate(L, qty, amr)`, `cell_center(L, amr)`, `cell_volume(L)`, `inverse_mesh_size(L)` | physical space, from `origin`: `origin + (amr - cells.lower + offset) * dx` |
| `sub_layout(L, box)` | a sub box's layout: the same level and mesh size, its origin in the same frame |

Tests: `tst/damn/core/data/grid/test_patch_layout.cpp`.
