# Leases

`inc/damn/amr/leases.hpp`: tiled fields during whole level operations.

On tiled fields, damn's schedules (copies, refine, coarsen, regrid) work on untiled temporaries
(`damn/amr/untiled.hpp`, untiled.md), leased on every patch of a level for the names an operation touches:

| Lease | For |
|---|---|
| `read` | names an operation reads |
| `fill` | names it writes |
| `sum` | names it sums borders into |

`fill` and `sum` leases are written back into every tile's ghost box when released, inner tile
ghosts included.

An `amr::Leases` releases its leases when the operation ends, an exception included. A lease that
throws partway (a lease or its copies) drops the leases it took, none written back, their
temporaries free again. Leases do not nest: a level's release releases every lease of its patches,
so an operation leases and releases a level within itself, never across another's.

A name's first lease in an operation decides its temporary: a later lease of it gets the same one,
in the first one's mode. Add the destinations' leases first, so that a name both read and written
is written back.

Untiled patches lease nothing: the same calls compile to no-ops.

## What a patch gives

| | |
|---|---|
| `Patch::Grid_t`, `Patch::Untiled_t` | its grids' type, tiled (a `TiledField`) for leases to do anything, and its temporaries' (`UntiledFor_t<Grid_t>`) |
| `patch.untiled`, `patch.layout` | its temporaries, and the layout they are made on |
| `for_each_field_grid(patch, fn)` | `fn(name, grid)` over the grids a lease may name, found by ADL |

A level data's `data` holds its patches behind pointers.
