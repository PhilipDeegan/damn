# Field accessors for damn's copies

`inc/damn/amr/field_access.hpp` gives damn's copies (`damn/amr/copy.hpp`) and inter level
operations a patch's fields through accessors rather than by their names, so no name is built or
compared per patch and piece. Names are still resolved once, when the accessors are made.

## What a patch gives

| | |
|---|---|
| `for_each_fixed_field_grid(patch, fn)` | `fn(name, grid)` over its fixed grids, in a fixed order, found by ADL |
| `patch.grid_table_` | an empty vector of the grids' addresses (or views), filled by `grid_table` |
| `patch.scratch` | optional: its scratch grids by name |

Untiled patches only: a tiled patch's copies go by name, through its leased temporaries
(leases.md); its grids are refused at compile time.

## Pieces

| Name | What |
|---|---|
| `grid_table(patch)` | the addresses of the patch's fixed grids, in `for_each_fixed_field_grid`'s order, made on first use (one thread) |
| `fill_grid_tables(ld)` | every patch's table of a level data: before its copies, which may run in parallel; the accessors only read the tables |
| `GridAt` | a place on a patch: a grid table index, or a scratch grid's name |
| `FieldAccess<gw>` | a resource pair's source and destination, each a `GridAt` |
| `field_access<gw>(patch, pairs)` | the pairs' accessors, the indices taken from one patch's enumeration |
| `LevelFieldAccess<FieldGhostWidths{coarse, fine}>` | refine / coarsen's: the coarse, coarse_new and fine sides, each in its own level's patch type's table |
| `level_field_access<FieldGhostWidths{coarse, fine}>(coarse_patch, fine_patch, pairs)` | those accessors, or none if a name is no field of its patch |

## Why the indices hold

- The grids must not move: the patch is not movable, and holds what it reallocates (a model's
  populations, say) behind pointers. The table's addresses stay valid for the patch's life.
- Every patch of a type has the same table, so indices from one patch's enumeration hold for all
  of them.
- Scratch grids come and go, so they are not in the table: they are reached by name.

## Fallback

`level_field_access` returns none when a pair is not a field on its patch (a particle array, for
example); the caller then goes by name.
