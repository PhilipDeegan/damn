// Jx = d_y Bz - d_z By per tile on the Yee grid, 3D, on one core: tiles packed (8 B off), tile
//  starts 64 B (a cache line) aligned, or rows padded to 64 B too. Shapes (C order, z fastest),
//  2 ghosts: Jx (dual, primal, primal), By (dual, primal, dual), Bz (dual, dual, primal)
//  build: g++ -std=c++20 -O3 -march=native curl.cpp -o curl
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

// MemAvailable: what can be allocated without swapping; a case that does not fit is skipped, as
//  Linux overcommits (an allocation succeeds and the process is killed when it touches the pages)
std::size_t available_bytes()
{
    std::size_t kib = 0;
    if (std::FILE* f = std::fopen("/proc/meminfo", "r"))
    {
        char line[128];
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "MemAvailable: %zu kB", &kib) == 1)
                break;
        std::fclose(f);
    }
    return kib ? kib << 10 : ~std::size_t{0};
}

struct Shape
{
    std::uint32_t n0, n1, n2, row;
};

Shape shape(std::uint32_t c, std::uint32_t g, bool d0, bool d1, bool d2, std::uint32_t row_align)
{
    auto const len = [&](bool dual) { return c + 1 - (dual ? 1 : 0) + 2 * g; };
    Shape s{len(d0), len(d1), len(d2), 0};
    s.row = (s.n2 + row_align - 1) / row_align * row_align;
    return s;
}

__attribute__((noinline)) void curl_x(double* __restrict J, double const* __restrict By,
                                      double const* __restrict Bz, Shape sj, Shape sy, Shape sz)
{
    for (std::uint32_t i = 0; i < sj.n0; ++i)
        for (std::uint32_t j = 1; j < sz.n1; ++j)
        {
            double* jr       = J + (std::size_t{i} * sj.n1 + j) * sj.row;
            double const* z0 = Bz + (std::size_t{i} * sz.n1 + j) * sz.row;
            double const* z1 = Bz + (std::size_t{i} * sz.n1 + j - 1) * sz.row;
            double const* y0 = By + (std::size_t{i} * sy.n1 + j) * sy.row;
            for (std::uint32_t k = 1; k < sy.n2; ++k)
                jr[k] = (z0[k] - z1[k]) - (y0[k] - y0[k - 1]);
        }
}

// a 64 B aligned block of values, freed with it: empty when the allocation failed
struct Free
{
    void operator()(double* const p) const { std::free(p); }
};
using Buffer_t = std::unique_ptr<double[], Free>;

Buffer_t allocate(std::size_t const values)
{
    std::size_t const bytes = (values * sizeof(double) + 63) / 64 * 64;
    return Buffer_t{static_cast<double*>(std::aligned_alloc(64, bytes))};
}

double run(std::size_t total_bytes, std::uint32_t cells, std::size_t tile_align,
           std::uint32_t row_align)
{
    std::uint32_t const g = 2;
    auto const sj         = shape(cells, g, true, false, false, row_align);
    auto const sy         = shape(cells, g, true, false, true, row_align);
    auto const sz         = shape(cells, g, true, true, false, row_align);
    auto const vals       = [](Shape s) { return std::size_t{s.n0} * s.n1 * s.row; };
    std::size_t const n_tiles
        = std::max<std::size_t>(1, total_bytes / ((vals(sj) + vals(sy) + vals(sz)) * 8));
    auto const lay = [&](Shape s, std::vector<std::size_t>& offs) {
        std::size_t const a = tile_align / 8;
        std::size_t at      = 1;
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
    auto const J_ = allocate(nj + 8), By_ = allocate(ny + 8), Bz_ = allocate(nz + 8);
    if (!J_ or !By_ or !Bz_)
    {
        std::fprintf(stderr, "curl: %zu tiles of %u cells: allocation failed, skipped\n", n_tiles,
                     cells);
        return std::numeric_limits<double>::quiet_NaN();
    }
    auto* const J  = J_.get();
    auto* const By = By_.get();
    auto* const Bz = Bz_.get();
    std::fill(J, J + nj, 0.), std::fill(By, By + ny, 1e-3), std::fill(Bz, Bz + nz, 2e-3);
    std::size_t const outputs = n_tiles * std::size_t{sj.n0} * (sz.n1 - 1) * (sy.n2 - 1);
    std::size_t const reps    = std::max<std::size_t>(3, (std::size_t{1} << 30) / (outputs * 24));
    double best               = 1e30;
    for (int trial = 0; trial < 5; ++trial)
    {
        auto const t0 = std::chrono::steady_clock::now();
        for (std::size_t r = 0; r < reps; ++r)
            for (std::size_t t = 0; t < n_tiles; ++t)
                curl_x(J + oj[t], By + oy[t], Bz + oz[t], sj, sy, sz);
        best = std::min(best,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
                            / reps);
    }
    double volatile sink = J[nj / 2];
    (void)sink;
    return outputs / best / 1e9; // G Jx values/s
}

int main()
{
    std::printf("%-12s %-6s %10s %10s %12s\n", "fields", "cells", "packed", "tiles64", "rows64");
    struct Size
    {
        char const* name;
        std::size_t bytes;
    };
    std::size_t const avail = available_bytes();
    for (auto const& s :
         {Size{"768 KiB", 768u << 10}, Size{"24 MiB", 24u << 20}, Size{"1 GiB", 1u << 30}})
        for (std::uint32_t cells : {8u, 16u})
            if (s.bytes + (s.bytes >> 2) > avail) // rows padded: up to a quarter more
                std::printf("%-12s %-6u skipped: %zu MiB available\n", s.name, cells, avail >> 20);
            else
                std::printf("%-12s %-6u %10.2f %10.2f %12.2f\n", s.name, cells,
                            run(s.bytes, cells, 8, 1), run(s.bytes, cells, 64, 1),
                            run(s.bytes, cells, 64, 8));
    std::printf("(G Jx values/s, one core; 3D, ghosts 2)\n");
}
