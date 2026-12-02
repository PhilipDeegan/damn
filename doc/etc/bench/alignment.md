# Alignment

`etc/bench/alignment/`: how much where values start matters, per device, for the access patterns a
level's fields see. Preliminary: three devices so far, rows to add as more are measured (each
source's header has its build and run lines).

| Source | What |
|---|---|
| `axpy.cpp` | `y += a * x` on one core (mkn.avx types): aligned / unaligned load instructions, data aligned or one double past a boundary, L1 to DRAM |
| `axpy_gpu.cpp` | `y += a * x` on a GPU (mkn.gpu: CUDA or ROCm) over tiles laid out as a level's: flat over the packed values (a thread a value, or a striding grid; finding the tile or not), or a block per tile with the tiles packed or aligned |
| `curl.cpp`, `curl_gpu.cpp` | `Jx = d_y Bz - d_z By` on the Yee grid (3D, 2 ghosts), per tile: packed, tile starts aligned, rows padded too |

## So far

- The instruction does not matter: an unaligned load of aligned data runs as an aligned one.
- Misaligned data costs in cache, not from memory: on the CPU, a streaming loop over data one
  double past a boundary runs 25-53 % slower from L1/L2, 8-19 % from L3, the same from DRAM.
- A flat loop over packed tiles (one range, the tiles back to back) runs at full speed on every
  device, with the launch shape that suits it (a thread a value on the RTX 5080, a striding grid on
  the gfx1036): tiles need no padding for operations that need not know their tile (moments,
  averages, copies, zeroing).
- A light kernel launched a block per tile loses 10-22 % in cache with packed tiles; 128 B (gfx1036)
  or 256 B (RTX 5080) aligned tiles recover it. Finding the tile from a flat launch (a per block
  table) costs about as much as the misalignment for so light a kernel.
- Stencils (the curl) do not care where a tile starts: the rows inside it, a tile's cells plus
  ghosts long, are misaligned anyway. Padding the rows to a boundary costs more (more memory) than
  aligned rows gain: 10-28 % slower in cache on the RTX 5080, 15-19 % from DRAM on the CPU.

## Devices

| Device | Toolchain |
|---|---|
| AMD Ryzen 7 9800X3D (Zen 5, AVX-512, 96 MB L3) | g++ 14.2, `-O3 -march=native`, one core (`taskset -c 2`) |
| NVIDIA GeForce RTX 5080 (sm_120, 64 MB L2) | mkn.gpu, clang 22.1.8 `-x cuda`, CUDA 13.5 |
| AMD Radeon Graphics, gfx1036 (the 9800X3D's iGPU, system memory) | mkn.gpu, ROCm 7.1.1 clang `-x hip` |

## `axpy.cpp`: CPU, ns per value

| Device | Data | Width | aligned data, aligned load | aligned data, unaligned load | 8 B past a boundary |
|---|---|---|---|---|---|
| 9800X3D | L1 | AVX2 | 0.051 | 0.051 | 0.074 (+45 %) |
| | L1 | AVX-512 | 0.040 | 0.041 | 0.050 (+24 %) |
| | L2 | AVX2 | 0.064 | 0.063 | 0.098 (+53 %) |
| | L2 | AVX-512 | 0.052 | 0.052 | 0.075 (+44 %) |
| | L3 | AVX2 | 0.099 | 0.099 | 0.108 (+8 %) |
| | L3 | AVX-512 | 0.104 | 0.102 | 0.122 (+19 %) |
| | DRAM | both | 0.417 | 0.414 | 0.415 |

## `axpy_gpu.cpp`: GPU, GB/s (24 B a value)

Flat, over the packed tiles as one range, blocks of 256: a thread a value (level), a fixed grid of
1024 blocks striding over the values (stride), or a thread a value finding its tile (binary search,
or a per block table built once per layout). A block per tile: the tiles packed (starting 8 B past
a boundary) or aligned. 2D tiles 32² cells, 3D 16³, 2 ghosts.

| Device | Region | Tile | level | stride | flat + search | flat + table | packed | 32 B | 64 B | 128 B | 256 B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RTX 5080 | 16 MiB (L2) | 2D | 5340 | 5002 | 1967 | 3899 | 4177 | 4550 | 4436 | 4809 | 4925 |
| | 16 MiB (L2) | 3D | 5379 | 5068 | 2672 | 3906 | 3995 | 4274 | 4289 | 4647 | 4933 |
| | 1 GiB (VRAM) | 2D | 797 | 753 | 634 | 805 | 784 | 780 | 792 | 787 | 795 |
| | 1 GiB (VRAM) | 3D | 796 | 761 | 773 | 797 | 764 | 760 | 764 | 771 | 782 |
| gfx1036 | 16 MiB | 2D | 54 | 55 | 13 | 48 | 55 | 57 | 53 | 58 | 59 |
| | 16 MiB | 3D | 54 | 55 | 15 | 49 | 51 | 50 | 52 | 57 | 58 |
| | 1 GiB | 2D | 49 | 57 | 9 | 44 | 53 | 54 | 49 | 57 | 58 |
| | 1 GiB | 3D | 49 | 57 | 10 | 44 | 49 | 48 | 49 | 57 | 57 |

## `curl_gpu.cpp`, `curl.cpp`: Jx values per second (×10⁹)

A tile packed (8 B past a boundary), its start aligned (256 B GPU, 64 B CPU), or its rows padded to
a boundary too (128 B GPU, 64 B CPU). The region is the three fields together.

| Device | Region | Cells | packed | tiles aligned | rows padded |
|---|---|---|---|---|---|
| RTX 5080 | 24 MiB (L2) | 8³ | 107 | 106 | 97 |
| | 24 MiB (L2) | 16³ | 82 | 82 | 59 |
| | 1 GiB (VRAM) | 8³ | 23 | 21 | 19 |
| | 1 GiB (VRAM) | 16³ | 20 | 20 | 18 |
| gfx1036 | 24 MiB | 8³ | 1.5 | 1.5 | 1.4 |
| | 24 MiB | 16³ | 1.5 | 1.5 | 1.2 |
| | 1 GiB | 8³ | 1.5 | 1.5 | 1.5 |
| | 1 GiB | 16³ | 1.6 | 1.6 | 1.2 |
| 9800X3D, one core | 768 KiB (L2) | 8³ | 3.7 | 3.8 | 3.7 |
| | 768 KiB (L2) | 16³ | 4.4 | 4.5 | 4.4 |
| | 24 MiB (L3) | 8³ | 3.6 | 3.7 | 3.6 |
| | 24 MiB (L3) | 16³ | 4.3 | 4.4 | 4.2 |
| | 1 GiB (DRAM) | 8³ | 1.3 | 1.3 | 1.0 |
| | 1 GiB (DRAM) | 16³ | 1.4 | 1.4 | 1.2 |

The curl kernels map threads (GPU) by a flat index with a division per value: a kernel tuned
further (2D thread blocks over rows, halos in shared memory) may weigh alignment differently, a
column to add with one.

## Adding a device

Build and run each source on the device, add its rows (and a line in Devices: the device, its
caches or memory, the toolchain and flags). Later these become part of the bootstrap's machine
table (`etc/bootstrap`), where a run reads them.
