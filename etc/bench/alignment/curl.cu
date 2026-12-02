// per tile y += a * x on the device: tiles packed (8 B aligned starts), 32 B (sector) or 256 B
// aligned
#if defined(__HIP__)
#include <hip/hip_runtime.h>
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#define cudaMalloc hipMalloc
#define cudaMemset hipMemset
#define cudaMemcpy hipMemcpy
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaFree hipFree
#define cudaEvent_t hipEvent_t
#define cudaEventCreate hipEventCreate
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaGetLastError hipGetLastError
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceProp hipDeviceProp_t
#else
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Jx = d_y Bz - d_z By per tile on the Yee grid, 3D, a block per tile: tiles packed (8 B off), tile
//  starts 256 B aligned, or rows padded to 128 B too. Shapes (C order, z fastest), gw ghosts:
//  Jx (dual, primal, primal), By (dual, primal, dual), Bz (dual, dual, primal)
//  build (CUDA): clang++ -std=c++20 -O3 -x cuda --cuda-gpu-arch=sm_<arch> curl.cu -o curl_gpu
//  -lcudart build (HIP):  <rocm>/llvm/bin/clang++ -std=c++20 -O3 -x hip --offload-arch=gfx<arch>
//  curl.cu -o curl_gpu
//                -I<rocm>/include -L<rocm>/lib -lamdhip64
//  run:          ./curl_gpu [MiB of the large case, default 1024]

#define CK(x)                                                                                      \
    do                                                                                             \
    {                                                                                              \
        auto e = (x);                                                                              \
        if (e != cudaSuccess)                                                                      \
        {                                                                                          \
            std::printf("%s\n", cudaGetErrorString(e));                                            \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

struct Shape
{
    std::uint32_t n0, n1, n2, row; // row: the fastest dimension's stride (n2 or padded)
};

__global__ void curl_x(double* jx, double const* by, double const* bz, std::size_t const* oj,
                       std::size_t const* oy, std::size_t const* oz, Shape sj, Shape sy, Shape sz)
{
    auto const t          = blockIdx.x;
    double* J             = jx + oj[t];
    double const* By      = by + oy[t];
    double const* Bz      = bz + oz[t];
    std::uint32_t const n = sj.n0 * sj.n1 * sj.n2;
    for (std::uint32_t p = threadIdx.x; p < n; p += blockDim.x)
    {
        auto const k = p % sj.n2, j = (p / sj.n2) % sj.n1, i = p / (sj.n2 * sj.n1);
        if (j == 0 or k == 0 or j >= sz.n1 or k >= sy.n2)
            continue;
        auto const z = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
            return Bz[(a * sz.n1 + b) * sz.row + c];
        };
        auto const y = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
            return By[(a * sy.n1 + b) * sy.row + c];
        };
        J[(i * sj.n1 + j) * sj.row + k]
            = (z(i, j, k) - z(i, j - 1, k)) - (y(i, j, k) - y(i, j, k - 1));
    }
}

Shape shape(std::uint32_t c, std::uint32_t g, bool d0, bool d1, bool d2, std::uint32_t row_align)
{
    auto const len = [&](bool dual) { return c + 1 - (dual ? 1 : 0) + 2 * g; };
    Shape s{len(d0), len(d1), len(d2), 0};
    s.row = (s.n2 + row_align - 1) / row_align * row_align;
    return s;
}

double run(std::size_t total_bytes, std::uint32_t cells, std::size_t tile_align,
           std::uint32_t row_align)
{
    std::uint32_t const g      = 2;
    auto const sj              = shape(cells, g, true, false, false, row_align);
    auto const sy              = shape(cells, g, true, false, true, row_align);
    auto const sz              = shape(cells, g, true, true, false, row_align);
    auto const vals            = [](Shape s) { return std::size_t{s.n0} * s.n1 * s.row; };
    std::size_t const per_tile = vals(sj) + vals(sy) + vals(sz);
    std::size_t const n_tiles  = total_bytes / (per_tile * 8);
    auto const lay             = [&](Shape s, std::vector<std::size_t>& offs) {
        std::size_t const a = tile_align / 8;
        std::size_t at      = 1; // packed: 8 B past a boundary
        for (std::size_t t = 0; t < n_tiles; ++t)
        {
            if (a > 1)
                at = (at + a - 1) / a * a;
            offs.push_back(at), at += vals(s);
        }
        return at;
    };
    std::vector<std::size_t> oj, oy, oz;
    auto const nj = lay(sj, oj), ny = lay(sy, oy), nz = lay(sz, oz);
    double *J, *By, *Bz;
    std::size_t *doj, *doy, *doz;
    CK(cudaMalloc(&J, nj * 8));
    CK(cudaMalloc(&By, ny * 8));
    CK(cudaMalloc(&Bz, nz * 8));
    CK(cudaMemset(J, 0, nj * 8));
    CK(cudaMemset(By, 0, ny * 8));
    CK(cudaMemset(Bz, 0, nz * 8));
    for (auto [d, h] : {std::pair{&doj, &oj}, std::pair{&doy, &oy}, std::pair{&doz, &oz}})
    {
        CK(cudaMalloc(d, h->size() * 8));
        CK(cudaMemcpy(*d, h->data(), h->size() * 8, cudaMemcpyHostToDevice));
    }
    auto const launch = [&] { curl_x<<<n_tiles, 256>>>(J, By, Bz, doj, doy, doz, sj, sy, sz); };
    for (int i = 0; i < 5; ++i)
        launch();
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    int const reps = 50;
    CK(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i)
        launch();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaGetLastError());
    cudaFree(J), cudaFree(By), cudaFree(Bz), cudaFree(doj), cudaFree(doy), cudaFree(doz);
    std::size_t const outputs = n_tiles * std::size_t{sj.n0} * sj.n1 * sj.n2;
    return outputs * reps / (ms * 1e-3) / 1e9; // G outputs/s
}

int main(int argc, char** argv)
{
    std::size_t const big
        = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1024; // MiB, the 3 fields
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s\n", prop.name);
    std::printf("%-8s %-6s %10s %10s %12s\n", "fields", "cells", "packed", "tiles256", "rows128");
    for (std::size_t mib : {std::size_t{24}, big})
        for (std::uint32_t cells : {8u, 16u})
            std::printf("%-8s %-6u %10.1f %10.1f %12.1f\n", mib == 24 ? "24 MiB" : "big", cells,
                        run(mib << 20, cells, 8, 1), run(mib << 20, cells, 256, 1),
                        run(mib << 20, cells, 256, 16));
    std::printf("(G Jx values/s; 3D, ghosts 2, a block per tile)\n");
}
