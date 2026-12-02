// y += a * x on a GPU (mkn.gpu: CUDA or ROCm) over tiles laid out as a level's: flat over the
//  packed values (level, flat finding its tile by a binary search or a per block table), or a block
//  per tile with the tiles packed (8 B past a boundary) or aligned to 32 / 64 / 128 / 256 B. GB/s,
//  24 B a value
//  build (CUDA): clang++ -std=c++20 -O3 -x cuda --cuda-gpu-arch=sm_<arch> -DMKN_GPU_CUDA=1
//                -I<mkn.gpu>/inc -I<mkn.kul>/inc axpy_gpu.cpp -o axpy_gpu -lcudart
//  build (ROCm): <rocm>/llvm/bin/clang++ -std=c++20 -O3 -x hip --offload-arch=gfx<arch>
//                -DMKN_GPU_ROCM=1 -I<mkn.gpu>/inc -I<mkn.kul>/inc axpy_gpu.cpp -o axpy_gpu
//                -I<rocm>/include -L<rocm>/lib -lamdhip64
//  run:          ./axpy_gpu [MiB of the large case, default 1024, less if the device has not
//                the memory free]
#include "mkn/gpu.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include <vector>

using namespace mkn::gpu;

// the device's free memory: the large case is cut down to fit
std::size_t device_free_bytes()
{
    std::size_t free = 0, total = 0;
#if MKN_GPU_ROCM
    gpuAssert(hipMemGetInfo(&free, &total));
#else
    gpuAssert(cudaMemGetInfo(&free, &total));
#endif
    return free;
}

enum class Mode { level, level_stride, per_tile, flat_search, flat_table };

// a tile's values, ghosts included: cells + 1 (primal) + 2 * ghosts per direction
std::size_t tile_values(int const dim, int const cells, int const ghosts)
{
    std::size_t n = 1;
    for (int d = 0; d < dim; ++d)
        n *= std::size_t(cells + 1 + 2 * ghosts);
    return n;
}

double run(std::size_t const total_bytes, int const dim, int const cells,
           std::size_t const align_bytes, Mode const mode)
{
    std::size_t const block      = 256;
    auto const tv                = tile_values(dim, cells, 2);
    std::size_t const align_vals = align_bytes / 8;
    std::vector<std::size_t> offs;
    std::size_t at = 1; // packed: one value past a boundary
    while ((at + tv) * 8 < total_bytes)
    {
        if (align_vals > 1)
            at = (at + align_vals - 1) / align_vals * align_vals;
        offs.push_back(at), at += tv;
    }
    std::size_t const n = at, n_tiles = offs.size(), n_blocks = (n + block - 1) / block;

    // the tiles' starts with the end last, and each block's first tile (flat kernels)
    std::vector<std::size_t> ends(offs);
    ends.push_back(n);
    std::vector<std::uint32_t> block_tile(n_blocks);
    for (std::size_t b = 0, t = 0; b < n_blocks; ++b)
    {
        while (t + 1 < n_tiles and offs[t + 1] <= b * block)
            ++t;
        block_tile[b] = static_cast<std::uint32_t>(t);
    }

    DeviceMem<double> x(n), y(n), coef(n_tiles);
    DeviceMem<std::size_t> d_ends(ends);
    DeviceMem<std::uint32_t> d_block_tile(block_tile);
    fill_async(x.p, 0., n), fill_async(y.p, 0., n), fill_async(coef.p, 0., n_tiles);
    mkn::gpu::sync();

    auto* const yp       = y.p;
    auto const* const xp = x.p;
    auto const* const cp = coef.p;
    auto const* const ep = d_ends.p;
    auto const* const bp = d_block_tile.p;
    double const a       = 1e-12;
    auto const launch    = [&] {
        switch (mode)
        {
            case Mode::level: // a thread a value, blocks of 256 as every mode here
                DLauncher{dim3(n_blocks), dim3(block)}([=] __device__() {
                    std::size_t const i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x;
                    if (i < n)
                        yp[i] += a * xp[i];
                });
                break;
            case Mode::level_stride: // a fixed grid (1024 blocks of 256) striding over the values
                DLauncher{dim3(1024), dim3(block)}([=] __device__() {
                    std::size_t const stride = std::size_t{gridDim.x} * blockDim.x;
                    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n;
                         i += stride)
                        yp[i] += a * xp[i];
                });
                break;
            case Mode::per_tile: // a block per tile, its threads striding over it
                DLauncher{dim3(n_tiles), dim3(block)}([=] __device__() {
                    auto const o = ep[blockIdx.x], e = ep[blockIdx.x + 1];
                    for (auto i = o + threadIdx.x; i < e; i += blockDim.x)
                        yp[i] += a * xp[i];
                });
                break;
            case Mode::flat_search: // each thread finds its tile
                DLauncher{dim3(n_blocks), dim3(block)}([=] __device__() {
                    std::size_t const i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x;
                    if (i >= n)
                        return;
                    std::size_t lo = 0, hi = n_tiles; // ep[lo] <= i < ep[hi]
                    while (hi - lo > 1)
                        if (auto const mid = (lo + hi) / 2; ep[mid] <= i)
                            lo = mid;
                        else
                            hi = mid;
                    yp[i] += cp[lo] * xp[i];
                });
                break;
            case Mode::flat_table: // from its block's first tile
                DLauncher{dim3(n_blocks), dim3(block)}([=] __device__() {
                    std::size_t const i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x;
                    if (i >= n)
                        return;
                    auto t = bp[blockIdx.x];
                    while (ep[t + 1] <= i)
                        ++t;
                    yp[i] += cp[t] * xp[i];
                });
                break;
        }
    };
    for (int i = 0; i < 5; ++i)
        launch();
    int const reps = 50;
    Event start, stop;
    start();
    for (int i = 0; i < reps; ++i)
        launch();
    stop();
    float const ms = stop - start;
    return (n - 1) * 24. * reps / (ms * 1e-3) / 1e9; // GB/s: two loads and a store a value
}

int main(int argc, char** argv)
{
    std::size_t const asked = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1024; // MiB
    // x and y, each the case's size, and a margin
    std::size_t const big = std::min(asked, device_free_bytes() / 3 >> 20);
    std::printf("device: %s, big: %zu MiB\n", getDeviceProperties().name.c_str(), big);
    std::printf("%-8s %-4s %8s %8s %11s %10s | %8s %8s %8s %8s %8s\n", "region", "tile", "level",
                "stride", "flat+search", "flat+table", "packed", "32B", "64B", "128B", "256B");
    for (std::size_t const mib : {std::size_t{16}, big})
        for (auto const [dim, cells, name] : {std::tuple{2, 32, "2D"}, std::tuple{3, 16, "3D"}})
        {
            auto const bytes = mib << 20;
            std::printf("%-8s %-4s %8.0f %8.0f %11.0f %10.0f | %8.0f %8.0f %8.0f %8.0f %8.0f\n",
                        mib == 16 ? "16 MiB" : "big", name, run(bytes, dim, cells, 8, Mode::level),
                        run(bytes, dim, cells, 8, Mode::level_stride),
                        run(bytes, dim, cells, 8, Mode::flat_search),
                        run(bytes, dim, cells, 8, Mode::flat_table),
                        run(bytes, dim, cells, 8, Mode::per_tile),
                        run(bytes, dim, cells, 32, Mode::per_tile),
                        run(bytes, dim, cells, 64, Mode::per_tile),
                        run(bytes, dim, cells, 128, Mode::per_tile),
                        run(bytes, dim, cells, 256, Mode::per_tile));
        }
    std::printf(
        "(GB/s, 24 B a value; left of |: flat over the packed tiles, right: a block per tile, "
        "the tiles packed or aligned)\n");
}
