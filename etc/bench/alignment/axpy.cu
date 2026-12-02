// y += a * x on the device over tiles laid out as a level's: flat over the packed values (level,
//  flat with a binary search or a per block table for the tile), or a block per tile with the
//  tiles packed (8 B past a boundary) or aligned to 32 / 64 / 128 / 256 B. GB/s, 24 B a value
//  build (CUDA): clang++ -std=c++20 -O3 -x cuda --cuda-gpu-arch=sm_<arch> axpy.cu -o axpy_gpu
//  -lcudart build (HIP):  <rocm>/llvm/bin/clang++ -std=c++20 -O3 -x hip --offload-arch=gfx<arch>
//  axpy.cu -o axpy_gpu
//                -I<rocm>/include -L<rocm>/lib -lamdhip64
//  run:          ./axpy_gpu [MiB of the large case, default 1024]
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
#include <tuple>
#include <vector>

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

__global__ void per_tile(double* y, double const* x, double a, std::size_t const* offs,
                         std::size_t const* sizes)
{
    auto const t = blockIdx.x;
    auto const o = offs[t], n = sizes[t];
    for (std::size_t j = threadIdx.x; j < n; j += blockDim.x)
        y[o + j] += a * x[o + j];
}

__global__ void level_wide(double* y, double const* x, double a, std::size_t n)
{
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n;
         i += std::size_t{gridDim.x} * blockDim.x)
        y[i] += a * x[i];
}

// flat over the packed tiles, N = n / threads_per_block blocks: each thread finds its tile in the
//  tiles' start offsets (binary search) and uses a per tile coefficient
__global__ void flat_tiles(double* y, double const* x, double const* coef, std::size_t const* offs,
                           std::size_t n_tiles, std::size_t n)
{
    auto const i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x;
    if (i >= n)
        return;
    std::size_t lo = 0, hi = n_tiles; // offs[lo] <= i < offs[hi]
    while (hi - lo > 1)
    {
        auto const mid = (lo + hi) / 2;
        if (offs[mid] <= i)
            lo = mid;
        else
            hi = mid;
    }
    y[i] += coef[lo] * x[i];
}

// flat as flat_tiles, a block's first tile from a table built once per layout (block_tile[b]: the
// tile
//  holding value b * blockDim), each thread stepping on from it
__global__ void flat_block_table(double* y, double const* x, double const* coef,
                                 std::size_t const* offs, std::uint32_t const* block_tile,
                                 std::size_t n)
{
    auto const i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x;
    if (i >= n)
        return;
    auto t = block_tile[blockIdx.x];
    while (offs[t + 1] <= i)
        ++t;
    y[i] += coef[t] * x[i];
}

// a tile's values, ghosts included: cells + 1 (primal) + 2 * ghosts per direction
std::size_t tile_values(int dim, int cells, int ghosts)
{
    std::size_t n = 1;
    for (int d = 0; d < dim; ++d)
        n *= std::size_t(cells + 1 + 2 * ghosts);
    return n;
}

double run(std::size_t total_bytes, int dim, int cells, std::size_t align_bytes, int mode)
{
    auto const tv                = tile_values(dim, cells, 2);
    std::size_t const align_vals = align_bytes / 8;
    std::vector<std::size_t> offs, sizes;
    std::size_t at = 1; // start one value in: packed starts 8 B past a boundary
    while ((at + tv) * 8 < total_bytes)
    {
        at = (at + align_vals - 1) / align_vals * align_vals;
        if (align_vals == 1 and offs.empty())
            at = 1;
        offs.push_back(at), sizes.push_back(tv), at += tv;
    }
    std::size_t const n = at;
    double *x, *y;
    std::size_t *d_offs, *d_sizes;
    CK(cudaMalloc(&x, n * 8));
    CK(cudaMalloc(&y, n * 8));
    CK(cudaMemset(x, 0, n * 8));
    CK(cudaMemset(y, 0, n * 8));
    CK(cudaMalloc(&d_offs, offs.size() * 8));
    CK(cudaMalloc(&d_sizes, sizes.size() * 8));
    CK(cudaMemcpy(d_offs, offs.data(), offs.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sizes, sizes.data(), sizes.size() * 8, cudaMemcpyHostToDevice));
    // tile starts with the end as a last entry (flat_block_table reads offs[t + 1]), the block
    // table
    std::vector<std::size_t> ends(offs);
    ends.push_back(n);
    std::size_t* d_ends;
    CK(cudaMalloc(&d_ends, ends.size() * 8));
    CK(cudaMemcpy(d_ends, ends.data(), ends.size() * 8, cudaMemcpyHostToDevice));
    std::size_t const n_blocks = (n + 255) / 256;
    std::vector<std::uint32_t> block_tile(n_blocks);
    for (std::size_t b = 0, t = 0; b < n_blocks; ++b)
    {
        while (t + 1 < offs.size() and offs[t + 1] <= b * 256)
            ++t;
        block_tile[b] = static_cast<std::uint32_t>(t);
    }
    std::uint32_t* d_block_tile;
    CK(cudaMalloc(&d_block_tile, n_blocks * 4));
    CK(cudaMemcpy(d_block_tile, block_tile.data(), n_blocks * 4, cudaMemcpyHostToDevice));
    double* coef;
    CK(cudaMalloc(&coef, offs.size() * 8));
    CK(cudaMemset(coef, 0, offs.size() * 8));
    auto const launch = [&] {
        if (mode == 0)
            level_wide<<<1024, 256>>>(y, x, 1e-12, n);
        else if (mode == 1)
            per_tile<<<offs.size(), 256>>>(y, x, 1e-12, d_offs, d_sizes);
        else if (mode == 2)
            flat_tiles<<<(n + 255) / 256, 256>>>(y, x, coef, d_offs, offs.size(), n);
        else
            flat_block_table<<<n_blocks, 256>>>(y, x, coef, d_ends, d_block_tile, n);
    };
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
    std::size_t values = 0;
    for (auto s : sizes)
        values += s;
    cudaFree(x), cudaFree(y), cudaFree(d_offs), cudaFree(d_sizes), cudaFree(coef), cudaFree(d_ends),
        cudaFree(d_block_tile);
    return values * 24. * reps / (ms * 1e-3) / 1e9; // GB/s: two loads and a store per value
}

int main(int argc, char** argv)
{
    std::size_t const big = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1024; // MiB
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s\n", prop.name);
    std::printf("%-8s %-4s %8s %10s %11s | %8s %8s %8s %8s %8s\n", "region", "tile", "level",
                "flat+search", "flat+table", "packed", "32B", "64B", "128B", "256B");
    for (std::size_t mib : {std::size_t{16}, big})
        for (auto [dim, cells, name] : {std::tuple{2, 32, "2D"}, std::tuple{3, 16, "3D"}})
        {
            auto const bytes = mib << 20;
            std::printf("%-8s %-4s %8.0f %10.0f %11.0f | %8.0f %8.0f %8.0f %8.0f %8.0f\n",
                        mib == 16 ? "16 MiB" : "big", name, run(bytes, dim, cells, 8, 0),
                        run(bytes, dim, cells, 8, 2), run(bytes, dim, cells, 8, 3),
                        run(bytes, dim, cells, 8, 1), run(bytes, dim, cells, 32, 1),
                        run(bytes, dim, cells, 64, 1), run(bytes, dim, cells, 128, 1),
                        run(bytes, dim, cells, 256, 1));
        }
    std::printf("(GB/s, 24 B a value; level and flat+tile over packed tiles, flat; right of |: a "
                "block per tile, tiles packed or aligned)\n");
}
