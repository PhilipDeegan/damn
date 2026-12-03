// a particle deposit (B-spline weights, order 1 or 3) onto one 3D patch's nodes (C order, z
//  fastest) on threads, the particles grouped by tile: tiles of one colour at a time (2 colours a
//  direction, a barrier between colours, the tiles of a colour shared out), against a serial
//  deposit (the reference every case is checked against) and atomic adds over every tile at once.
//  Same colour tiles' windows (a tile, the weights' reach and a cell a particle may have moved out
//  of it) never overlap when a tile is at least lo + hi + 2 cells long a direction; along z
//  (contiguous) they share no cache line when it is at least c + lo + hi + 1 (c values a line), so
//  the shapes sweep z apart from x / y (asymmetric tiles). Particles a second (M/s)
//  build: g++ -std=c++20 -O3 -march=native deposit.cpp -o deposit
//  run:   ./deposit [threads, default 8] [cells a side, default 64] [particles a cell, default 16]
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__cpp_lib_hardware_interference_size)
inline constexpr std::size_t line_bytes = std::hardware_destructive_interference_size;
#else
inline constexpr std::size_t line_bytes = 64;
#endif

// the weights' nodes for order o: floor(x) - lo .. floor(x) + hi
struct Order
{
    int o, lo, hi;
};
inline constexpr Order order_1{1, 0, 1}, order_3{3, 1, 2};

template<int o>
void weights(double const x, int& first, double (&w)[o + 1])
{
    if constexpr (o == 1)
    {
        first          = static_cast<int>(std::floor(x));
        double const d = x - first;
        w[0] = 1 - d, w[1] = d;
    }
    else // cubic B-spline, nodes floor(x) - 1 .. floor(x) + 2
    {
        int const i    = static_cast<int>(std::floor(x));
        double const d = x - i;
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
    int side() const { return n + 1 + 2 * g; }
    std::size_t size() const { return std::size_t(side()) * side() * side(); }
    std::size_t at(int i, int j, int k) const
    {
        return (std::size_t(i + g) * side() + (j + g)) * side() + (k + g);
    }
};

struct Tiles // the patch's cells in tiles of t[0] x t[1] x t[2] (the last ones shorter)
{
    int n, t[3], nt[3];
    Tiles(int const n_, int const a, int const b, int const c)
        : n{n_}
        , t{a, b, c}
        , nt{(n_ + a - 1) / a, (n_ + b - 1) / b, (n_ + c - 1) / c}
    {
    }
    int count() const { return nt[0] * nt[1] * nt[2]; }
    int colour(int const tile) const
    {
        int const a = tile / (nt[1] * nt[2]), b = tile / nt[2] % nt[1], c = tile % nt[2];
        return (a & 1) << 2 | (b & 1) << 1 | (c & 1);
    }
    int of(double const x, double const y, double const z) const
    {
        auto const in = [&](double const v, int const d) {
            return std::clamp(static_cast<int>(v) / t[d], 0, nt[d] - 1);
        };
        return (in(x, 0) * nt[1] + in(y, 1)) * nt[2] + in(z, 2);
    }
};

struct Particles // SoA, grouped by tile: tile t's at [begin[t], begin[t + 1])
{
    std::vector<double> x, y, z, w;
    std::vector<std::size_t> begin;
};

// ppc particles a cell, each moved up to half a cell from it (some out of their tile, as after a
//  push), grouped by the tile of their cell
Particles make_particles(Tiles const& tiles, int const ppc)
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
    Particles ps;
    ps.begin.push_back(0);
    for (auto const& in : per)
    {
        for (auto const& p : in)
            ps.x.push_back(p[0]), ps.y.push_back(p[1]), ps.z.push_back(p[2]), ps.w.push_back(p[3]);
        ps.begin.push_back(ps.x.size());
    }
    return ps;
}

template<int o, bool atomic>
void deposit_tile(Particles const& ps, int const tile, Grid const& grid, double* const rho)
{
    for (std::size_t p = ps.begin[tile]; p < ps.begin[tile + 1]; ++p)
    {
        int fi, fj, fk;
        double wi[o + 1], wj[o + 1], wk[o + 1];
        weights<o>(ps.x[p], fi, wi), weights<o>(ps.y[p], fj, wj), weights<o>(ps.z[p], fk, wk);
        for (int a = 0; a <= o; ++a)
            for (int b = 0; b <= o; ++b)
            {
                double* const row = rho + grid.at(fi + a, fj + b, fk);
                double const wab  = ps.w[p] * wi[a] * wj[b];
                for (int c = 0; c <= o; ++c)
                    if constexpr (atomic)
                        std::atomic_ref<double>{row[c]}.fetch_add(wab * wk[c],
                                                                  std::memory_order_relaxed);
                    else
                        row[c] += wab * wk[c];
            }
    }
}

// threads that run a job until told to stop, each job's tiles shared out through a counter
struct Team
{
    explicit Team(int const n)
        : start{n + 1}
        , done{n + 1}
    {
        for (int t = 0; t < n; ++t)
            threads.emplace_back([this] {
                while (true)
                {
                    start.arrive_and_wait();
                    if (stop)
                        return;
                    job();
                    done.arrive_and_wait();
                }
            });
    }
    ~Team()
    {
        stop = true;
        start.arrive_and_wait();
        for (auto& t : threads)
            t.join();
    }
    void operator()(std::function<void()> j)
    {
        job = std::move(j);
        start.arrive_and_wait();
        done.arrive_and_wait();
    }

    std::barrier<> start, done;
    std::function<void()> job;
    bool stop = false;
    std::vector<std::thread> threads;
};

template<int o>
double run_case(std::string const& name, Team& team, int const n, Tiles const& tiles, int const ppc,
                bool const coloured, bool const atomic, std::vector<double> const* reference,
                std::vector<double>* out)
{
    Grid const grid{n, 4};
    auto const ps = make_particles(tiles, ppc);
    std::vector<double> rho(grid.size());
    std::vector<std::vector<int>> by_colour(8);
    for (int t = 0; t < tiles.count(); ++t)
        by_colour[coloured ? tiles.colour(t) : 0].push_back(t);

    auto const once = [&] {
        std::fill(rho.begin(), rho.end(), 0.);
        for (auto const& list : by_colour)
        {
            if (list.empty())
                continue;
            std::atomic<std::size_t> next{0};
            team([&] {
                for (std::size_t i; (i = next.fetch_add(1)) < list.size();)
                    atomic ? deposit_tile<o, true>(ps, list[i], grid, rho.data())
                           : deposit_tile<o, false>(ps, list[i], grid, rho.data());
            });
        }
    };
    double best = 1e30;
    for (int trial = 0; trial < 5; ++trial)
    {
        auto const t0 = std::chrono::steady_clock::now();
        once();
        best = std::min(
            best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    if (reference)
    {
        double worst = 0;
        for (std::size_t i = 0; i < rho.size(); ++i)
            worst = std::max(worst, std::abs(rho[i] - (*reference)[i]));
        if (worst > 1e-9)
            std::fprintf(stderr, "%s: off the serial deposit by %g\n", name.c_str(), worst);
    }
    if (out)
        *out = rho;
    return ps.x.size() / best / 1e6;
}

template<int o>
void sweep(Order const order, int const threads, int const n, int const ppc)
{
    Team serial{1}, team{threads};
    std::size_t const c = line_bytes / sizeof(double);
    std::printf(
        "\norder %d: same colour windows apart from %d cells a side, no line shared along z "
        "from %zu (%zu B lines)\n",
        order.o, order.lo + order.hi + 2, c + order.lo + order.hi + 1, line_bytes);
    std::printf("%-22s %10s\n", "case", "M/s");
    std::vector<double> reference;
    auto const print
        = [](std::string const& s, double const v) { std::printf("%-22s %10.1f\n", s.c_str(), v); };
    print("serial", run_case<o>("serial", serial, n, Tiles{n, 8, 8, 8}, ppc, false, false, nullptr,
                                &reference));
    print("atomic, tiles 8^3",
          run_case<o>("atomic", team, n, Tiles{n, 8, 8, 8}, ppc, false, true, &reference, nullptr));
    // the same volumes with z short (lines shared) or long (not), then larger tiles
    int const shapes[][3]
        = {{4, 4, 4},  {4, 4, 8},  {4, 4, 16},   {16, 4, 4},  {8, 8, 4}, {4, 4, 32},
           {32, 4, 4}, {6, 6, 6},  {6, 6, 16},   {16, 6, 6},  {8, 8, 8}, {8, 8, 16},
           {16, 8, 8}, {8, 8, 32}, {16, 16, 16}, {32, 32, 32}};
    for (auto const& s : shapes)
    {
        if (std::min({s[0], s[1], s[2]}) < order.lo + order.hi + 2)
            continue; // same colour windows would overlap
        auto const name = "colours " + std::to_string(s[0]) + "x" + std::to_string(s[1]) + "x"
                          + std::to_string(s[2]);
        print(name, run_case<o>(name, team, n, Tiles{n, s[0], s[1], s[2]}, ppc, true, false,
                                &reference, nullptr));
    }
}

int main(int argc, char** argv)
{
    int const threads = argc > 1 ? std::atoi(argv[1]) : 8;
    int const n       = argc > 2 ? std::atoi(argv[2]) : 64;
    int const ppc     = argc > 3 ? std::atoi(argv[3]) : 16;
    if (threads < 1 or n < 1 or ppc < 1)
    {
        std::fprintf(stderr, "threads, cells a side and particles a cell must be positive\n");
        return 1;
    }
    std::printf("threads %d, %d^3 cells, %d particles a cell (%.1f M)\n", threads, n, ppc,
                double(n) * n * n * ppc / 1e6);
    sweep<1>(order_1, threads, n, ppc);
    sweep<3>(order_3, threads, n, ppc);
    std::printf("(M particles/s, best of 5; checked against the serial deposit)\n");
}
