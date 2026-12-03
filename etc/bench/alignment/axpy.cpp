// y += a * x with mkn.avx types on one core: aligned and unaligned load instructions on aligned
//  data, and unaligned loads on data one double past a boundary, from L1 to DRAM, AVX2 and AVX-512
//  build: g++ -std=c++20 -O3 -march=native -I<mkn.avx>/inc -I<mkn.kul>/inc axpy.cpp -o axpy
//  run:   taskset -c 2 ./axpy (ns per value)
#include "mkn/avx/types.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <limits>
#include <memory>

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

template<std::size_t N, bool aligned_instr>
__attribute__((noinline)) void axpy(double* __restrict y, double const* __restrict x, double a,
                                    std::size_t n)
{
    using T       = mkn::avx::Type_<double, N>;
    auto const va = T::set_v(a);
    for (std::size_t i = 0; i < n; i += N)
    {
        typename T::internal_type vx, vy;
        if constexpr (aligned_instr)
        {
            if constexpr (N == 4)
                vx = _mm256_load_pd(x + i), vy = _mm256_load_pd(y + i);
            else
                vx = _mm512_load_pd(x + i), vy = _mm512_load_pd(y + i);
            T::store(y + i, T::add(vy, T::mul(va, vx)));
        }
        else
        {
            vx = T::unaligned_load(x + i), vy = T::unaligned_load(y + i);
            T::unaligned_store(y + i, T::add(vy, T::mul(va, vx)));
        }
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

template<std::size_t N, bool aligned_instr>
double run(std::size_t n, std::size_t offset, std::size_t bytes_total)
{
    auto const xb = allocate(n + 16), yb = allocate(n + 16);
    if (!xb or !yb)
    {
        std::fprintf(stderr, "axpy: %zu values: allocation failed, skipped\n", n);
        return std::numeric_limits<double>::quiet_NaN();
    }
    for (std::size_t i = 0; i < n + 16; ++i)
        xb[i] = 1e-9 * i, yb[i] = 0;
    double* x              = xb.get() + offset;
    double* y              = yb.get() + offset;
    std::size_t const reps = std::max<std::size_t>(1, bytes_total / (n * 24));
    double best            = 1e30;
    for (int trial = 0; trial < 7; ++trial)
    {
        auto const t0 = std::chrono::steady_clock::now();
        for (std::size_t r = 0; r < reps; ++r)
            axpy<N, aligned_instr>(y, x, 1e-12, n);
        auto const t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        best         = std::min(best, t / (reps * n));
    }
    double volatile sink = y[n / 2];
    (void)sink;
    return best * 1e9; // ns per value
}

int main()
{
    struct Size
    {
        char const* name;
        std::size_t n;
    };
    Size const sizes[] = {{"L1 (2x16KiB)", 2048},
                          {"L2 (2x256KiB)", 32768},
                          {"L3 (2x16MiB)", 2u << 20},
                          {"DRAM (2x512MiB)", 64u << 20}};
    std::printf("%-16s %-8s %12s %12s %12s\n", "size", "width", "aligned/ld", "aligned/ldu",
                "offset8/ldu");
    std::size_t const avail = available_bytes();
    for (auto const& s : sizes)
    {
        if (2 * (s.n + 16) * sizeof(double) > avail)
        {
            std::printf("%-16s skipped: %zu MiB available\n", s.name, avail >> 20);
            continue;
        }
        std::size_t const work = s.n > (1u << 22) ? s.n * 24 * 4 : (std::size_t{1} << 32);
        std::printf("%-16s %-8s %12.4f %12.4f %12.4f\n", s.name, "AVX2", run<4, true>(s.n, 0, work),
                    run<4, false>(s.n, 0, work), run<4, false>(s.n, 1, work));
        std::printf("%-16s %-8s %12.4f %12.4f %12.4f\n", s.name, "AVX512",
                    run<8, true>(s.n, 0, work), run<8, false>(s.n, 0, work),
                    run<8, false>(s.n, 1, work));
    }
}
