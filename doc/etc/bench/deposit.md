# Deposit

`etc/bench/deposit/`: a particle deposit (B-spline weights, order 1 or 3) onto one 3D patch's
nodes (C order, z fastest), the particles grouped by tile, each moved up to half a cell from its
cell (as after a push). Every case is checked against a serial deposit. Preliminary: the devices of
`alignment.md` so far (each source's header has its build and run lines).

| Source | What |
|---|---|
| `deposit.cpp` | CPU threads: tiles one colour at a time (2 colours a direction, a barrier between colours), against serial and atomic adds over every tile at once; tile shapes swept, z apart from x / y |
| `deposit_gpu.cpp` | GPU (mkn.gpu: CUDA or ROCm): a thread a particle adding into the field (global atomics), or a block per tile adding into its window in dynamic shared memory, then the window into the field; each with or without a warp reduction first (`mkn::gpu::warp::add_by_key`: lanes adding to the same node sum, one atomic a node a warp) |

## So far

- Coloured tiles need no atomics: 6-7x the serial deposit on 8 cores, where atomic adds run slower
  than serial.
- A tile has a window: the tile, the weights' reach (nodes `floor(x) - lo .. floor(x) + hi`: order
  1 `0, 1`, order 3 `1, 2`) and the cell a particle may have moved out of it. Same colour windows do
  not overlap when a tile is at least `lo + hi + 2` cells long a direction (order 1: 3, order 3: 5).
- Along z (contiguous) the windows also share cache lines unless a tile is at least `c + lo + hi +
  1` long (`c` values a line: 8 doubles in 64 B lines), and shared lines cost: the same volume of
  tile runs 33 % slower at order 1 with z short (`16x4x4` against `4x4x16`), 18-30 % at order 3.
  Tiles long along z, short across (asymmetric), run best.
- Too few tiles a colour leave threads idle: `32^3` tiles on a `64^3` patch are 8 tiles, one a
  colour, as slow as serial.
- On the GPU, which is faster depends on the device's fp64 atomics. The RTX 5080 adds doubles in
  global memory natively (`REDG.E.ADD.F64`, done in L2) but not in shared memory (a compare and
  swap loop, `ATOMS.CAST.SPIN.64`): global atomics run 2x the shared windows. The gfx1036 has
  neither (`global_atomic_cmpswap_x2`, `ds_cmpst_rtn_b64`), its global loops through system memory:
  windows run 5x global atomics.
- A warp reduction before the atomics (lanes adding to one node sum first) halves their contention
  but costs a match of the lanes' nodes a node (`__match_any_sync`; a loop of lane reads on
  ROCm). It helps where the atomics are slow and the match is cheap: the RTX 5080's shared windows
  (+50 %, still under its native global atomics, which it slows by 25 %), the gfx1036's global
  atomics (2.3x, still under its windows, which it slows by 45 %).
- With the fields untiled, a window is a unit of work only, its size a trade off: smaller tiles are
  more blocks, but a larger share of each window is halo (order 1: a `4x4x16` tile's window is 3.6
  times its nodes, `8^3`'s 2.6, `16^3`'s 1.7), shared memory and flush atomics a particle. Measured
  flat from `4x4x16` to `8x8x16`, so the size can follow occupancy (shared memory a block against
  the blocks a multiprocessor holds), until a window limits them (`16^3`).

## Devices

| Device | Toolchain |
|---|---|
| AMD Ryzen 7 9800X3D (Zen 5, 8 cores) | g++ 14.2, `-O3 -march=native` |
| NVIDIA GeForce RTX 5080 (sm_120, 99 KiB shared memory a block) | mkn.gpu, clang 22.1.8 `-x cuda`, CUDA 13.5 |
| AMD Radeon Graphics, gfx1036 (the 9800X3D's iGPU, 64 KiB) | mkn.gpu, ROCm 7.1.1 clang `-x hip` |

## `deposit.cpp`: CPU, G particles/s

16 particles a cell; serial on one thread, the rest on 4 or 8 threads.

| Order | Case | 64^3, 4 threads | 64^3, 8 threads | 128^3, 8 threads |
|---|---|---|---|---|
| 1 | serial | 0.308 | 0.297 | 0.318 |
| | atomic, tiles `8^3` | 0.096 | 0.174 | 0.172 |
| | colours `4x4x4` | 0.557 | 0.851 | 0.812 |
| | colours `4x4x16` | 1.129 | 1.780 | 1.639 |
| | colours `16x4x4` | 0.766 | 1.192 | 1.093 |
| | colours `4x4x32` | 1.204 | 1.780 | 1.686 |
| | colours `32x4x4` | 0.817 | 1.284 | 1.350 |
| | colours `8x8x8` | 1.131 | 1.875 | 1.698 |
| | colours `8x8x16` | 1.082 | 1.743 | 1.713 |
| | colours `16x16x16` | 1.069 | 1.419 | 1.575 |
| | colours `32x32x32` | 0.290 | 0.257 | 1.594 |
| 3 | serial | 0.066 | 0.066 | 0.066 |
| | atomic, tiles `8^3` | 0.012 | 0.022 | 0.021 |
| | colours `6x6x6` | 0.185 | 0.325 | 0.327 |
| | colours `6x6x16` | 0.253 | 0.427 | 0.511 |
| | colours `16x6x6` | 0.208 | 0.348 | 0.363 |
| | colours `8x8x8` | 0.242 | 0.411 | 0.470 |
| | colours `8x8x16` | 0.254 | 0.409 | 0.503 |
| | colours `16x16x16` | 0.253 | 0.460 | 0.500 |

## `deposit_gpu.cpp`: GPU, G particles/s

16 particles a cell; windows a block per tile of 256 threads; reduced: the warp reduction first.

| Device | Cells | Order | global | global reduced | windows `4x4x16` | reduced | windows `8x8x8` | reduced | windows `16x16x16` | reduced |
|---|---|---|---|---|---|---|---|---|---|---|
| RTX 5080 | 128^3 | 1 | 7.966 | 6.038 | 3.398 | 5.016 | 3.506 | 5.257 | 2.998 | 3.776 |
| | 128^3 | 3 | 0.944 | 0.648 | 0.399 | 0.585 | 0.392 | 0.577 | 0.333 | 0.440 |
| gfx1036 | 64^3 | 1 | 0.019 | 0.043 | 0.105 | 0.056 | 0.101 | 0.058 | 0.069 | 0.034 |
| | 64^3 | 3 | 0.003 | 0.008 | 0.014 | 0.008 | 0.013 | 0.009 | does not fit | |
