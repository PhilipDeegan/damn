#include "damn/core/geometry/box.hpp"

#include "damn/amr/unset_values.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace probe
{
using Box1 = damn::core::Box<int, 1>;

// a resource over cells grown by one, its values T (a scalar, or an array of them)
template<typename T>
struct Grown
{
    std::vector<T> values; // from the cells' lower ghost
};

template<typename T>
Box1 ghost_box(Grown<T> const&, Box1 const& cells)
{
    return Box1{{cells.lower[0] - 1}, {cells.upper[0] + 1}};
}
template<typename T>
Box1 domain_box(Grown<T> const&, Box1 const& cells)
{
    return cells;
}
template<typename T>
T const& value(Grown<T> const& r, Box1 const& cells, damn::core::Point<int, 1> const& p)
{
    return r.values[static_cast<std::size_t>(p[0] - cells.lower[0] + 1)];
}
template<typename T>
T& value(Grown<T>& r, Box1 const& cells, damn::core::Point<int, 1> const& p)
{
    return r.values[static_cast<std::size_t>(p[0] - cells.lower[0] + 1)];
}
} // namespace probe

namespace damn::amr
{
TEST(UnsetValues, aNaNOrAnArraysNaNComponentIsUnset)
{
    auto const nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(unset(nan));
    EXPECT_FALSE(unset(1.));
    EXPECT_TRUE(unset(std::array<double, 2>{1., nan}));
    EXPECT_FALSE(unset(std::array<double, 2>{1., 2.}));
    EXPECT_FALSE(unset(3)); // not a floating point: never unset
}

TEST(UnsetValues, theFirstUnsetPointOfAnArrayValuedResource)
{
    probe::Box1 const cells{{0}, {3}};
    probe::Grown<std::array<double, 2>> r{std::vector<std::array<double, 2>>(6, {1., 1.})};
    EXPECT_FALSE(first_unset(r, cells, cells, {true}).has_value());
    r.values[3][1] = std::nan("");
    auto const at  = first_unset(r, cells, cells, {true});
    ASSERT_TRUE(at.has_value());
    EXPECT_EQ((*at)[0], 2);
    r.values[3][1] = 1.;
    r.values[0][0] = std::nan(""); // the lower ghost: past a non periodic boundary, not looked at
    EXPECT_FALSE(first_unset(r, cells, cells, {false}).has_value());
    EXPECT_TRUE(first_unset(r, cells, cells, {true}).has_value());
}
} // namespace damn::amr

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
