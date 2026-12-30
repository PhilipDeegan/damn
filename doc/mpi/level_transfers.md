# Level transfers (`mpi/level_transfers.hpp`)

A hierarchy's (`amr::cartesian::Hierarchy`, doc/amr/cartesian.md#hierarchy) level data moved,
through damn::mpi's schedules when there is more than one rank (`h.mpi()`), else damn::amr's.
The client says which level data and which pairs; which model owns a level is its own.

| Function | |
|---|---|
| `copy_level(h, ln, how, pairs, access, ld)` | level `ln`'s copy (`how`: damn::amr's copy operations, borders, ghosts...) over its neighbours |
| `with_copy_leases(ld, how, pairs, body)` | `body()` with the pairs' tiled fields leased (doc/amr/leases.md): the destinations as `how` writes them first, so they win, then the sources read |
| `copy_access(cache, ld, key, resources, how)` | `how`'s accessors of `key`'s resources: resolved once into `cache` for untiled patches (a copy not leaving its region), else `by_name` |
| `refine_level(h, ln, op, region, pairs, fine, coarse, alpha)` | from level `ln - 1` into level `ln` at `alpha` in the coarser level's step (`alpha(h, ln, t)`) |
| `refine_level_by(h, ln, op, region, pairs, access, fine, coarse)` | as `refine_level`, by the client's `access` (its particle arrays') |
| `coarsen_level(h, ln, op, pairs, fine, coarse)` | from level `ln` onto level `ln - 1` |

Between levels, tiled fields are leased on both levels by the pairs' names, the written level
first (refine: the fine one, coarsen: the coarse one). Untiled fields go by accessors resolved
once per patch types and pairs and kept in `h.level_access`; until both levels have a patch here,
by name. The two levels may be of two patch types (two models across a level boundary).

A copy held over a client's stages, some patches at a time: doc/mpi/held_copy.md. Between
transfers, `amr/unset_values.hpp`'s `check_set(boxes, ld, ln, names, where)` (`DAMN_DEBUG`)
throws at the first point of a field's ghost box nothing set (NaN), and
`amr/physical_boundary.hpp`'s `physical_boundaries(boxes, ld, ln, fn)` gives each patch with any
its physical boundary regions, field ghosts wide, for the client's boundary conditions.
