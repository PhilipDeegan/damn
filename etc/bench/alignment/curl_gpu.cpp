// Jx = d_y Bz - d_z By per tile on the Yee grid, 3D, on a GPU (mkn.gpu: CUDA or ROCm), a block per
//  tile: tiles packed (8 B past a boundary), tile starts 256 B aligned, or rows padded to 128 B
//  too. Shapes (C order, z fastest), 2 ghosts: Jx (dual, primal, primal), By (dual, primal, dual),
//  Bz (dual, dual, primal). G Jx values/s
//  build (CUDA): clang++ -std=c++20 -O3 -x cuda --cuda-gpu-arch=sm_<arch> -DMKN_GPU_CUDA=1
//                -I<mkn.gpu>/inc -I<mkn.kul>/inc curl_gpu.cpp -o curl_gpu -lcudart
//  build (ROCm): <rocm>/llvm/bin/clang++ -std=c++20 -O3 -x hip --offload-arch=gfx<arch>
//                -DMKN_GPU_ROCM=1 -I<mkn.gpu>/inc -I<mkn.kul>/inc curl_gpu.cpp -o curl_gpu
//                -I<rocm>/include -L<rocm>/lib -lamdhip64
//  run:          ./curl_gpu [MiB of the large case, the three fields, default 1024, less if the
//                device has not the memory free]
#include "mkn/gpu.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

struct Shape
{
    std::uint32_t n0, n1, n2, row; // row: the fastest dimension's stride (n2, or padded)
};

Shape shape(std::uint32_t const c, std::uint32_t const g, bool const d0, bool const d1,
            bool const d2, std::uint32_t const row_align)
{
    auto const len = [&](bool const dual) { return c + 1 - (dual ? 1 : 0) + 2 * g; };
    Shape s{len(d0), len(d1), len(d2), 0};
    s.row = (s.n2 + row_align - 1) / row_align * row_align;
    return s;
}

double run(std::size_t const total_bytes, std::uint32_t const cells, std::size_t const tile_align,
           std::uint32_t const row_align)
{
    std::uint32_t const g     = 2;
    auto const sj             = shape(cells, g, true, false, false, row_align);
    auto const sy             = shape(cells, g, true, false, true, row_align);
    auto const sz             = shape(cells, g, true, true, false, row_align);
    auto const values         = [](Shape const s) { return std::size_t{s.n0} * s.n1 * s.row; };
    std::size_t const n_tiles = total_bytes / ((values(sj) + values(sy) + values(sz)) * 8);
    auto const lay            = [&](Shape const s, std::vector<std::size_t>& offs) {
        std::size_t const a = tile_align / 8;
        std::size_t at      = 1; // packed: one value past a boundary
        for (std::size_t t = 0; t < n_tiles; ++t)
        {
            if (a > 1)
                at = (at + a - 1) / a * a;
            offs.push_back(at), at += values(s);
        }
        return at;
    };
    std::vector<std::size_t> oj, oy, oz;
    auto const nj = lay(sj, oj), ny = lay(sy, oy), nz = lay(sz, oz);
    DeviceMem<double> J(nj), By(ny), Bz(nz);
    DeviceMem<std::size_t> d_oj(oj), d_oy(oy), d_oz(oz);
    fill_async(J.p, 0., nj), fill_async(By.p, 1e-3, ny), fill_async(Bz.p, 2e-3, nz);
    mkn::gpu::sync();

    auto* const jp       = J.p;
    auto const* const yp = By.p;
    auto const* const zp = Bz.p;
    auto const* const pj = d_oj.p;
    auto const* const py = d_oy.p;
    auto const* const pz = d_oz.p;
    auto const launch    = [&] {
        DLauncher{dim3(n_tiles), dim3(256)}([=] __device__() {
            auto const t           = blockIdx.x;
            double* const Jt       = jp + pj[t];
            double const* const Yt = yp + py[t];
            double const* const Zt = zp + pz[t];
            std::uint32_t const n  = sj.n0 * sj.n1 * sj.n2;
            for (std::uint32_t p = threadIdx.x; p < n; p += blockDim.x)
            {
                auto const k = p % sj.n2, j = (p / sj.n2) % sj.n1, i = p / (sj.n2 * sj.n1);
                if (j == 0 or k == 0 or j >= sz.n1 or k >= sy.n2)
                    continue;
                auto const z = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
                    return Zt[(a * sz.n1 + b) * sz.row + c];
                };
                auto const y = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
                    return Yt[(a * sy.n1 + b) * sy.row + c];
                };
                Jt[(i * sj.n1 + j) * sj.row + k]
                    = (z(i, j, k) - z(i, j - 1, k)) - (y(i, j, k) - y(i, j, k - 1));
            }
        });
    };
    for (int i = 0; i < 5; ++i)
        launch();
    int const reps = 50;
    Event start, stop;
    start();
    for (int i = 0; i < reps; ++i)
        launch();
    stop();
    float const ms            = stop - start;
    std::size_t const outputs = n_tiles * std::size_t{sj.n0} * (sz.n1 - 1) * (sy.n2 - 1);
    return outputs * reps / (ms * 1e-3) / 1e9; // G Jx values/s
}

int main(int argc, char** argv)
{
    std::size_t const asked = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1024; // MiB
    // rows padded: up to a quarter more than asked, and a margin
    std::size_t const big = std::min(asked, device_free_bytes() / 2 >> 20);
    std::printf("device: %s, big: %zu MiB\n", getDeviceProperties().name.c_str(), big);
    std::printf("%-8s %-6s %10s %10s %12s\n", "fields", "cells", "packed", "tiles256", "rows128");
    for (std::size_t const mib : {std::size_t{24}, big})
        for (std::uint32_t const cells : {8u, 16u})
            std::printf("%-8s %-6u %10.1f %10.1f %12.1f\n", mib == 24 ? "24 MiB" : "big", cells,
                        run(mib << 20, cells, 8, 1), run(mib << 20, cells, 256, 1),
                        run(mib << 20, cells, 256, 16));
    std::printf("(G Jx values/s; 3D, ghosts 2, a block per tile)\n");
}
