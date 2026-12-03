// a particle deposit (B-spline weights, order 1 or 3) onto one 3D patch's nodes (C order, z
//  fastest) on a GPU (mkn.gpu: CUDA or ROCm), the particles grouped by tile: a thread a particle
//  adding into the field (global atomics), or a block per tile adding into its window (the tile,
//  the weights' reach and a cell a particle may have moved out of it) in dynamic shared memory,
//  then the window into the field (global atomics: neighbouring windows overlap); each with or
//  without a warp reduction first (mkn::gpu::warp::add_by_key: one atomic a node a warp). Checked
//  against a serial deposit on the host. Particles a second (M/s)
//  build (CUDA): clang++ -std=c++20 -O3 -x cuda --cuda-gpu-arch=sm_<arch> -DMKN_GPU_CUDA=1
//                -I<mkn.gpu>/inc -I<mkn.kul>/inc deposit_gpu.cpp -o deposit_gpu -lcudart
//  build (ROCm): <rocm>/llvm/bin/clang++ -std=c++20 -O3 -x hip --offload-arch=gfx<arch>
//                -DMKN_GPU_ROCM=1 -I<mkn.gpu>/inc -I<mkn.kul>/inc deposit_gpu.cpp -o deposit_gpu
//                -I<rocm>/include -L<rocm>/lib -lamdhip64
//  run:          ./deposit_gpu [cells a side, default 128] [particles a cell, default 16]
#include "mkn/gpu.hpp"
#include "mkn/gpu/warp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace mkn::gpu;

// the weights' nodes for order o: floor(x) - lo .. floor(x) + hi
template<int o>
inline constexpr int lo = o == 1 ? 0 : 1;
template<int o>
inline constexpr int hi = o == 1 ? 1 : 2;

template<int o>
__host__ __device__ void weights(double const x, int& first, double (&w)[o + 1])
{
    int const i    = static_cast<int>(floor(x));
    double const d = x - i;
    if constexpr (o == 1)
    {
        first = i;
        w[0] = 1 - d, w[1] = d;
    }
    else // cubic B-spline, nodes floor(x) - 1 .. floor(x) + 2
    {
        first          = i - 1;
        double const e = 1 - d;
        w[0]           = e * e * e / 6;
        w[1]           = (3 * d * d * d - 6 * d * d + 4) / 6;
        w[2]           = (3 * e * e * e - 6 * e * e + 4) / 6;
        w[3]           = d * d * d / 6;
    }
}

struct Grid // nodes of n cells a side and g ghosts each side, C order
{
    int n, g;
    __host__ __device__ int side() const { return n + 1 + 2 * g; }
    __host__ __device__ std::size_t size() const { return std::size_t(side()) * side() * side(); }
    __host__ __device__ std::size_t at(int i, int j, int k) const
    {
        return (std::size_t(i + g) * side() + (j + g)) * side() + (k + g);
    }
};

struct Tiles // the patch's cells in tiles of t[0] x t[1] x t[2]
{
    int n, t[3], nt[3];
    int count() const { return nt[0] * nt[1] * nt[2]; }
    int of(int const i, int const j, int const k) const
    {
        return (i / t[0] * nt[1] + j / t[1]) * nt[2] + k / t[2];
    }
};

Tiles tiles_of(int const n, int const a, int const b, int const c)
{
    return {n, {a, b, c}, {(n + a - 1) / a, (n + b - 1) / b, (n + c - 1) / c}};
}

struct Host // SoA, grouped by tile: tile t's at [begin[t], begin[t + 1])
{
    std::vector<double> x, y, z, w;
    std::vector<std::size_t> begin;
};

// ppc particles a cell, each moved up to half a cell from it, grouped by the tile of their cell
Host make_particles(Tiles const& tiles, int const ppc)
{
    std::mt19937_64 rng{7};
    std::uniform_real_distribution<double> u{0., 1.}, m{-.5, .5};
    std::vector<std::vector<std::array<double, 4>>> per(tiles.count());
    for (int i = 0; i < tiles.n; ++i)
        for (int j = 0; j < tiles.n; ++j)
            for (int k = 0; k < tiles.n; ++k)
            {
                auto& in = per[tiles.of(i, j, k)];
                for (int p = 0; p < ppc; ++p)
                    in.push_back({i + u(rng) + m(rng), j + u(rng) + m(rng), k + u(rng) + m(rng),
                                  1. + u(rng)});
            }
    Host ps;
    ps.begin.push_back(0);
    for (auto const& in : per)
    {
        for (auto const& p : in)
            ps.x.push_back(p[0]), ps.y.push_back(p[1]), ps.z.push_back(p[2]), ps.w.push_back(p[3]);
        ps.begin.push_back(ps.x.size());
    }
    return ps;
}

template<int o>
std::vector<double> serial(Host const& ps, Grid const& grid)
{
    std::vector<double> rho(grid.size(), 0.);
    for (std::size_t p = 0; p < ps.x.size(); ++p)
    {
        int fi, fj, fk;
        double wi[o + 1], wj[o + 1], wk[o + 1];
        weights<o>(ps.x[p], fi, wi), weights<o>(ps.y[p], fj, wj), weights<o>(ps.z[p], fk, wk);
        for (int a = 0; a <= o; ++a)
            for (int b = 0; b <= o; ++b)
                for (int c = 0; c <= o; ++c)
                    rho[grid.at(fi + a, fj + b, fk + c)] += ps.w[p] * wi[a] * wj[b] * wk[c];
    }
    return rho;
}

__device__ double* window_memory()
{
    extern __shared__ double window_values[];
    return window_values;
}

struct Device
{
    explicit Device(Host const& h)
        : x{h.x}
        , y{h.y}
        , z{h.z}
        , w{h.w}
        , begin{h.begin}
    {
    }
    DeviceMem<double> x, y, z, w;
    DeviceMem<std::size_t> begin;
};

template<int o>
double time_ms(auto const& launch, DeviceMem<double>& rho)
{
    float best = 1e30f;
    for (int trial = 0; trial < 6; ++trial)
    {
        fill_async(rho.p, 0., rho.size()), mkn::gpu::sync();
        Event start, stop;
        start();
        launch();
        stop();
        if (trial) // the first warms up
            best = std::min(best, stop - start);
    }
    return best;
}

double check(DeviceMem<double>& rho, std::vector<double> const& reference, std::string const& name)
{
    std::vector<double> got(reference.size());
    rho.take(got);
    double worst = 0;
    for (std::size_t i = 0; i < got.size(); ++i)
        worst = std::max(worst, std::abs(got[i] - reference[i]));
    if (worst > 1e-9)
        std::fprintf(stderr, "%s: off the serial deposit by %g\n", name.c_str(), worst);
    return worst;
}

// reduce: lanes adding to the same node sum first, one atomic a node a warp (mkn::gpu::warp)
template<int o, bool reduce>
double global_atomics(Device const& d, std::size_t const n, Grid const grid, DeviceMem<double>& rho)
{
    auto const *const x = d.x.p, *const y = d.y.p, *const z = d.z.p, *const w = d.w.p;
    auto* const r   = rho.p;
    double const ms = time_ms<o>(
        [&] {
            DLauncher{dim3((n + 255) / 256), dim3(256)}([=] __device__() {
                std::size_t const p = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
                if (p >= n)
                    return;
                auto const mask = warp::active();
                int fi, fj, fk;
                double wi[o + 1], wj[o + 1], wk[o + 1];
                weights<o>(x[p], fi, wi), weights<o>(y[p], fj, wj), weights<o>(z[p], fk, wk);
                for (int a = 0; a <= o; ++a)
                    for (int b = 0; b <= o; ++b)
                        for (int c = 0; c <= o; ++c)
                        {
                            auto const at = grid.at(fi + a, fj + b, fk + c);
                            double v      = w[p] * wi[a] * wj[b] * wk[c];
                            if (!reduce or warp::add_by_key(mask, at, v))
                                atomicAdd(r + at, v);
                        }
            });
        },
        rho);
    return n / (ms * 1e-3) / 1e6;
}

template<int o, bool reduce>
double shared_windows(Device const& d, std::size_t const n, Tiles const& tiles, Grid const grid,
                      DeviceMem<double>& rho, std::size_t const threads)
{
    // a window: the tile's nodes, lo + 1 before (a particle moved half a cell back), hi + 1 after
    int const m0 = tiles.t[0] + lo<o> + hi<o> + 2, m1 = tiles.t[1] + lo<o> + hi<o> + 2,
              m2            = tiles.t[2] + lo<o> + hi<o> + 2;
    std::size_t const bytes = std::size_t(m0) * m1 * m2 * sizeof(double);
    if (bytes > getMaxSharedMemoryPerBlockOptin(getDevice()))
        return std::nan("");
    auto const *const x = d.x.p, *const y = d.y.p, *const z = d.z.p, *const w = d.w.p;
    auto const* const begin = d.begin.p;
    auto* const r           = rho.p;
    int const nt1 = tiles.nt[1], nt2 = tiles.nt[2], t0 = tiles.t[0], t1 = tiles.t[1],
              t2    = tiles.t[2];
    int const size  = m0 * m1 * m2;
    double const ms = time_ms<o>(
        [&] {
            DLauncher launcher{dim3(tiles.count()), dim3(threads)};
            launcher.ds = bytes;
            launcher([=] __device__() {
                double* const win = window_memory();
                int const tile    = blockIdx.x;
                // the window's first node
                int const o0 = tile / (nt1 * nt2) * t0 - lo<o> - 1,
                          o1 = tile / nt2 % nt1 * t1 - lo<o> - 1, o2 = tile % nt2 * t2 - lo<o> - 1;
                for (int v = threadIdx.x; v < size; v += blockDim.x)
                    win[v] = 0;
                __syncthreads();
                std::size_t const first = begin[tile], last = begin[tile + 1];
                // a particle's (q's) weights into the window, the value v: 0 for none
                auto const add = [&](std::size_t const q, bool const in) {
                    int fi, fj, fk;
                    double wi[o + 1], wj[o + 1], wk[o + 1];
                    weights<o>(x[q], fi, wi), weights<o>(y[q], fj, wj), weights<o>(z[q], fk, wk);
                    for (int a = 0; a <= o; ++a)
                        for (int b = 0; b <= o; ++b)
                            for (int c = 0; c <= o; ++c)
                            {
                                int const at
                                    = ((fi + a - o0) * m1 + (fj + b - o1)) * m2 + (fk + c - o2);
                                double v = in ? w[q] * wi[a] * wj[b] * wk[c] : 0.;
                                if (!reduce or warp::add_by_key(warp::active(), at, v))
                                    atomicAdd(win + at, v);
                            }
                };
                if constexpr (reduce)
                {
                    // every lane of a warp takes the last step, those past the tile's particles
                    //  adding nothing: the warp's lanes all reduce together
                    std::size_t const steps = (last - first + blockDim.x - 1) / blockDim.x;
                    for (std::size_t s = 0; s < steps; ++s)
                    {
                        std::size_t const p = first + s * blockDim.x + threadIdx.x;
                        add(p < last ? p : first, p < last);
                    }
                }
                else
                    for (std::size_t p = first + threadIdx.x; p < last; p += blockDim.x)
                        add(p, true);
                __syncthreads();
                for (int v = threadIdx.x; v < size; v += blockDim.x)
                    if (win[v] != 0)
                        atomicAdd(r + grid.at(o0 + v / (m1 * m2), o1 + v / m2 % m1, o2 + v % m2),
                                  win[v]);
            });
        },
        rho);
    return n / (ms * 1e-3) / 1e6;
}

template<int o>
void sweep(int const n, int const ppc)
{
    Grid const grid{n, 4};
    std::printf("\norder %d\n%-32s %8s %10s\n", o, "case", "M/s", "window KiB");
    int const shapes[][3]
        = {{4, 4, 4}, {4, 4, 16}, {16, 4, 4}, {8, 8, 8}, {8, 8, 16}, {16, 16, 16}};
    DeviceMem<double> rho(grid.size());
    std::vector<double> reference;
    {
        auto const h = make_particles(tiles_of(n, 8, 8, 8), ppc);
        reference    = serial<o>(h, grid);
        Device const d{h};
        for (bool const reduce : {false, true})
        {
            auto const name = reduce ? "global, warp reduced" : "global atomics";
            auto const g    = reduce ? global_atomics<o, true>(d, h.x.size(), grid, rho)
                                     : global_atomics<o, false>(d, h.x.size(), grid, rho);
            check(rho, reference, name);
            std::printf("%-32s %8.1f\n", name, g);
        }
    }
    for (auto const& s : shapes)
    {
        auto const tiles = tiles_of(n, s[0], s[1], s[2]);
        auto const h     = make_particles(tiles, ppc);
        Device const d{h};
        auto const kib = (s[0] + lo<o> + hi<o> + 2) * (s[1] + lo<o> + hi<o> + 2)
                         * (s[2] + lo<o> + hi<o> + 2) * 8. / 1024;
        for (std::size_t const threads : {128, 256})
            for (bool const reduce : {false, true})
            {
                auto const name = "windows " + std::to_string(s[0]) + "x" + std::to_string(s[1])
                                  + "x" + std::to_string(s[2]) + " /" + std::to_string(threads)
                                  + (reduce ? " reduced" : "");
                auto const g
                    = reduce ? shared_windows<o, true>(d, h.x.size(), tiles, grid, rho, threads)
                             : shared_windows<o, false>(d, h.x.size(), tiles, grid, rho, threads);
                if (std::isnan(g))
                {
                    std::printf("%-32s %8s %10.1f\n", name.c_str(), "-", kib);
                    continue;
                }
                check(rho, reference, name);
                std::printf("%-32s %8.1f %10.1f\n", name.c_str(), g, kib);
            }
    }
}

int main(int argc, char** argv)
{
    int const n   = argc > 1 ? std::atoi(argv[1]) : 128;
    int const ppc = argc > 2 ? std::atoi(argv[2]) : 16;
    if (n < 1 or ppc < 1)
    {
        std::fprintf(stderr, "cells a side and particles a cell must be positive\n");
        return 1;
    }
    std::printf("device: %s, %d^3 cells, %d particles a cell (%.1f M), shared memory a block up to "
                "%zu KiB\n",
                getDeviceProperties().name.c_str(), n, ppc, double(n) * n * n * ppc / 1e6,
                getMaxSharedMemoryPerBlockOptin(getDevice()) / 1024);
    sweep<1>(n, ppc);
    sweep<3>(n, ppc);
    std::printf("(M particles/s, best of 5 after a warm up; checked against a serial deposit, "
                "- : the window does not fit)\n");
}
