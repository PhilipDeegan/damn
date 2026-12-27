#include "damn/core/math/fixed_fma.hpp"
#include "damn/core/math/lanes.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <cstddef>

namespace damn::core
{
namespace
{
    template<typename Lanes>
    void expect_lanes()
    {
        constexpr auto L = Lanes::L;
        std::array<double, L> a{}, b{}, out{};
        std::array<int, L> cells{}, cells_out{};
        for (std::size_t l = 0; l < L; ++l)
        {
            a[l]     = -1.5 + static_cast<double>(l);
            b[l]     = .25 * static_cast<double>(l + 1);
            cells[l] = static_cast<int>(l) * 3 - 2;
        }
        auto const va = Lanes::load(a.data()), vb = Lanes::load(b.data());

        Lanes::store(out.data(), floor(va) + va * vb - vb / Lanes::bc(2.));
        for (std::size_t l = 0; l < L; ++l)
            EXPECT_EQ(out[l], std::floor(a[l]) + a[l] * b[l] - b[l] / 2.) << l;

        auto const below = Lanes::lt(va, vb);
        Lanes::store(out.data(), Lanes::select(below, va, Lanes::abs(vb)));
        for (std::size_t l = 0; l < L; ++l)
            EXPECT_EQ(out[l], a[l] < b[l] ? a[l] : std::abs(b[l])) << l;
        EXPECT_EQ(Lanes::any(below), a[0] < b[0]);
        EXPECT_FALSE(Lanes::any(Lanes::gt(va, va)));

        out.fill(7);
        Lanes::mask_store(below, out.data(), Lanes::mask_load(below, a.data()));
        for (std::size_t l = 0; l < L; ++l)
            EXPECT_EQ(out[l], a[l] < b[l] ? a[l] : 7.) << l;

        Lanes::store_cells(cells_out.data(), Lanes::load_cells(cells.data(), L));
        EXPECT_EQ(cells_out, cells);
        Lanes::store(out.data(), Lanes::load_cells(cells.data(), L - 1));
        EXPECT_EQ(out[L - 1], 0.);
    }
} // namespace

TEST(Lanes, plainAsScalars)
{
    expect_lanes<lanes::Plain<4>>();
    expect_lanes<lanes::Plain<8>>();
}

TEST(Lanes, theBuildsAsScalars)
{
    expect_lanes<lanes::Build>();
}

TEST(FixedFma, oneRoundingRule)
{
    double const a = .1, b = .3, c = .7, d = .9;
#if DAMN_HAVE_FAST_FMA
    EXPECT_EQ(mul_add(c, d, a * b), std::fma(c, d, a * b));
#endif
    EXPECT_EQ(sum_of_products(a, b, c, d), mul_add(c, d, a * b));
    EXPECT_EQ(mul_add(2., 3., 1.), 7.);
}
} // namespace damn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
