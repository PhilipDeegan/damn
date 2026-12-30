# Held copies (`mpi/held_copy.hpp`)

`held_copy(h, ln, how, pairs, access, ld, lane)`: level `ln`'s copy (`how`, damn::amr's copy
operations) of `pairs` in `ld`, held over a client's stages: a released `Copy`
(doc/mpi/copy.md#released) on a lane of its own, behind `HeldCopy`, some patches at a time:

| | |
|---|---|
| `done(patches)` | the patches' sources final: their values taken, the patches free after (a reduction's destinations, sums and maxima, not: `wait` reduces onto their values then) |
| `wait(patches)` | the patches written (throws if one of them, or a local source of one, is not done) |
| `ready(patches)` | `wait(patches)` would not wait: their sources done here, their messages in |
| `finish()` | every patch done (now, if not yet), every destination written |

The copy is planned on every patch's resources (tiled fields: their untiled temporaries,
doc/amr/leases.md), read only. A tiled patch is then leased only while the copy reads it (`done`,
sums' tiles summed) or writes it (`wait`, `finish`): nothing is held between, so the level's other
operations lease and release its patches meanwhile. The pairs, access and level outlive it. Host
resources only.
