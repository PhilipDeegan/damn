# Deposit

`etc/bench/deposit/`: how a particle deposit should share out its work (a tile here: a work item, a
box of cells; its window, the values it writes), for particle layouts whose particles are grouped by
tile while the fields stay untiled. Each tile's particles add into the
field through a window: the tile's nodes, the weights' reach and the cell a particle may have moved
out of the tile since it was sorted. Preliminary: the devices of `alignment.md` so far (each
source's header has its build and run lines).

| Source | What |
|---|---|
| `deposit.cpp` | CPU threads, the tiles one colour at a time against serial and against atomic adds |
| `deposit_gpu.cpp` | GPU (mkn.gpu: CUDA or ROCm), global atomics against shared memory windows, each with or without a warp reduction first |

The setup, the same for both: one 3D patch (C order, z fastest), 16 particles a cell, B-spline
weights of order 1 (nodes `floor(x) .. floor(x) + 1` a direction, 8 a particle) or 3 (nodes
`floor(x) - 1 .. floor(x) + 2`, 64 a particle), each particle moved up to half a cell from its cell
(as after a push). Every case is checked against a serial deposit. Rates are particles deposited a
second (M/s), the best of 5 runs.

## Summary

- CPU: colour the tiles. 5-8x the serial deposit on 8 cores, no atomics, where atomic adds run at
  half the serial speed.
- CPU tile shape: same colour windows share cache lines along z (contiguous) unless the cells
  between them are at least `c + lo + hi + 2m - 1` (10 at order 1, 12 at order 3, for 64 B lines:
  `deposit_phases.md`). Tiles of 4 or 6 in z ran 18-33 % slower than the same volume long in z; 8
  measured within noise (the shared lines hold only the windows' edges) but is not guaranteed.
  x / y can stay short.
- CPU tile count: at least a few tiles a colour a thread, or threads wait at the colours' barriers.
- GPU: decided by the device's fp64 atomics. Native ones in global memory (RTX 5080): a thread a
  particle with global atomics, 2.3x the shared windows. Compare and swap ones through system
  memory (gfx1036): shared windows, 4-6x global atomics.
- A warp reduction first (one atomic a node a warp) costs about what it saves: it lifts each
  device's slower option and slows its best.
- GPU window size hardly matters from `4x4x4` to `8x8x16`, so it can follow occupancy, until a
  window takes most of a multiprocessor's shared memory (`16^3`).

## Devices

| Device | Toolchain |
|---|---|
| AMD Ryzen 7 9800X3D (Zen 5, 8 cores) | g++ 14.2, `-O3 -march=native` |
| NVIDIA GeForce RTX 5080 (sm_120, 99 KiB shared memory a block) | mkn.gpu, clang 22.1.8 `-x cuda`, CUDA 13.5 |
| AMD Radeon Graphics, gfx1036 (the 9800X3D's iGPU, 64 KiB) | mkn.gpu, ROCm 7.1.1 clang `-x hip` |

## CPU: colours against serial and atomics

Threads deposit tiles concurrently; tiles that are neighbours would add into the same nodes.
Colouring: 2 colours a direction (8 in 3D), the tiles of one colour at a time, a barrier between
colours; same colour tiles are a tile apart, so their windows never meet (when a tile is at least
`lo + hi + 2` cells a side: 3 at order 1, 5 at order 3). Against: one thread (serial), and every
tile at once with atomic adds.

9800X3D, 8 threads, the best colouring of those measured (`8x8x16`):

| Order | Patch | serial | atomics | colours | colours / serial |
|---|---|---|---|---|---|
| 1 | 64^3 | 297 | 174 | 1743 | 5.9x |
| 1 | 128^3 | 318 | 172 | 1713 | 5.4x |
| 3 | 64^3 | 66 | 22 | 409 | 6.2x |
| 3 | 128^3 | 66 | 21 | 503 | 7.6x |

Atomics are slower than one thread: every add is a locked read-modify-write, contended where
particles of neighbouring tiles meet. Colours need none. 4 threads give 1082 (order 1, 64^3), so 8
threads scale 1.6x past 4: the deposit is mostly memory bound.

## CPU: the contiguous dimension

Two threads writing nodes in the same cache line slow each other (false sharing) even when they
never write the same node. Same colour windows are apart in every direction, but along z
(contiguous) their rows can still end and start in one line when a tile is short in z. The same
tile volume with z long, then with z short:

9800X3D, 8 threads, M particles/s:

| Order | Patch | z long | | z short | | z short is |
|---|---|---|---|---|---|---|
| 1 | 64^3 | `4x4x16` | 1780 | `16x4x4` | 1192 | 33 % slower |
| 1 | 128^3 | `4x4x16` | 1639 | `16x4x4` | 1093 | 33 % slower |
| 1 | 64^3 | `4x4x32` | 1780 | `32x4x4` | 1284 | 28 % slower |
| 1 | 64^3 | `8x8x16` | 1743 | `16x8x8` | 1832 | 5 % faster |
| 3 | 64^3 | `6x6x16` | 427 | `16x6x6` | 348 | 18 % slower |
| 3 | 128^3 | `6x6x16` | 511 | `16x6x6` | 363 | 29 % slower |
| 3 | 128^3 | `8x8x16` | 503 | `16x8x8` | 475 | 6 % slower |

A z side of 4 or 6 cells costs. At 8 the difference is noise here: same colour windows still
share their edge lines (the rule, `deposit_phases.md`, asks 10 at order 1, 12 at order 3), but
only particles near a tile's z faces write there. The other sides can be as short as the colouring
allows: tiles long in z, short across (asymmetric).

## CPU: enough tiles a colour

Each colour's tiles are shared among the threads, then every thread waits for the slowest. Large
tiles on a small patch leave few tiles a colour:

9800X3D, 8 threads, order 1:

| Tile | 64^3: tiles a colour | M/s | 128^3: tiles a colour | M/s |
|---|---|---|---|---|
| `8x8x8` | 64 | 1875 | 512 | 1698 |
| `16x16x16` | 8 | 1419 | 64 | 1575 |
| `32x32x32` | 1 | 257 | 8 | 1594 |

One tile a colour is serial with extra steps; one a thread loses a quarter to imbalance; a few a
thread are needed (tiles hold different particle counts).

## GPU: RTX 5080, native global fp64 atomics

Global atomics: a thread a particle adding its 8 (64) values into the field. Windows: a block (256
threads) a tile adding into a copy of its window in shared memory, then the window into the field
(global atomics again, neighbouring windows overlap). Reduced: before each add, the lanes of a warp
adding to the same node sum (`mkn::gpu::warp::add_by_key`), one adds for them.

The 5080 adds doubles in global memory natively (`REDG.E.ADD.F64`: done in L2, the thread does not
wait), but not in shared memory: a compare and swap loop (`ATOMS.CAST.SPIN.64`).

128^3 cells (33.6 M particles), windows `4x4x16`:

| Variant | order 1, M/s | / global | order 3, M/s | / global |
|---|---|---|---|---|
| global atomics | 8006 | 1.00 | 958 | 1.00 |
| global, reduced | 6025 | 0.75 | 657 | 0.69 |
| windows | 3410 | 0.43 | 414 | 0.43 |
| windows, reduced | 5232 | 0.65 | 593 | 0.62 |

Native global atomics win. Shared memory's compare and swap loops retry under contention (a tile's
particles all add into a small window); the reduction takes most of that away, but finding which
lanes share a node (`__match_any_sync`, a node at a time) costs more than the native atomics it
saves.

## GPU: gfx1036, compare and swap atomics through system memory

The same variants. The gfx1036 has no native fp64 add in global or shared memory: both are compare
and swap loops (`global_atomic_cmpswap_x2`, `ds_cmpst_rtn_b64`), and its global memory is the
system's.

64^3 cells (4.2 M particles), windows `4x4x16`:

| Variant | order 1, M/s | / global | order 3, M/s | / global |
|---|---|---|---|---|
| global atomics | 19.1 | 1.0 | 3.4 | 1.0 |
| global, reduced | 42.9 | 2.2 | 7.7 | 2.3 |
| windows | 105.7 | 5.5 | 13.6 | 4.0 |
| windows, reduced | 56.0 | 2.9 | 8.3 | 2.4 |

Windows win: their loops retry in shared memory, not across system memory. The reduction helps
global atomics (fewer loops through memory) but slows the windows: ROCm's `__match_any` is a loop
of lane reads, dearer than the shared memory retries it saves.

## GPU: window size

With the fields untiled, a window is a unit of work only. Smaller tiles are more blocks, but more of
each window is halo: more nodes to zero and flush a particle, more shared memory a node. Larger
windows limit how many blocks a multiprocessor holds.

Order 1, windows without the reduction, M particles/s:

| Tile | window nodes / tile cells | window KiB | RTX 5080 | gfx1036 |
|---|---|---|---|---|
| `4x4x4` | 5.4 | 2.7 | 3331 | 91.0 |
| `4x4x16` | 3.6 | 7.3 | 3410 | 105.7 |
| `16x4x4` | 3.6 | 7.3 | 3326 | 98.6 |
| `8x8x8` | 2.6 | 10.4 | 3281 | 101.2 |
| `8x8x16` | 2.2 | 18.0 | 3319 | 104.4 |
| `16x16x16` | 1.7 | 53.6 | 3053 | 67.4 |

Flat within 5 % from `4x4x4` to `8x8x16` on the 5080, 15 % on the gfx1036: the halo's cost is
small against the particles' adds (16 a cell). `16^3` windows (54 KiB) leave room for one block a
multiprocessor on the 5080 (99 KiB) and the gfx1036 (64 KiB): 8-35 % slower. Pick the size for
occupancy; z long as on the CPU costs nothing.
