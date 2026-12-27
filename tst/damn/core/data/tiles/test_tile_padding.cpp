// expected values worked out by hand
#include "damn/core/data/tiles/tile_padding.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/centering.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace damn::core
{
namespace
{
    auto constexpr P = Centering::primal;
    auto constexpr D = Centering::dual;

    std::uint32_t constexpr gw = 2;
    Box<int, 3> const tile{{0, 0, 0}, {9, 7, 5}}; // 10 x 8 x 6 cells
} // namespace

static_assert(tile_shape(Box<int, 3>{{0, 0, 0}, {9, 7, 5}}, Centerings<3>{D, D, D}, gw,
                         TilePadding{.yee = true})
                  .values()
              == 14u * 13 * 11);

TEST(TilePadding, packedThePitchIsTheShape)
{
    auto const s = tile_shape(tile, Centerings<3>{P, D, D}, gw, TilePadding{});
    EXPECT_EQ(s.shape, (std::array<std::uint32_t, 3>{15, 12, 10}));
    EXPECT_EQ(s.pitch, s.shape);
    EXPECT_EQ(s.strides(), (std::array<std::size_t, 3>{120, 10, 1}));
    EXPECT_EQ(s.values(), 15u * 12 * 10);
}

TEST(TilePadding, yeePadsDualDirectionsButTheOutermost)
{
    auto const s = tile_shape(tile, Centerings<3>{D, D, D}, gw, TilePadding{.yee = true});
    EXPECT_EQ(s.shape, (std::array<std::uint32_t, 3>{14, 12, 10}));
    EXPECT_EQ(s.pitch, (std::array<std::uint32_t, 3>{14, 13, 11}));
    EXPECT_EQ(s.strides(), (std::array<std::size_t, 3>{143, 11, 1}));
    EXPECT_EQ(s.values(), 14u * 13 * 11);
}

TEST(TilePadding, yeeEveryCenteringTheSameStrides)
{
    TilePadding constexpr yee{.yee = true};
    auto const nodes = tile_shape(tile, Centerings<3>{P, P, P}, gw, yee);
    for (auto const& c : {Centerings<3>{P, D, D}, Centerings<3>{D, P, P}, Centerings<3>{D, D, D}})
        EXPECT_EQ(tile_shape(tile, c, gw, yee).strides(), nodes.strides());
}

TEST(TilePadding, alignIsNotPartOfTheShape)
{
    auto const c = Centerings<3>{D, P, D};
    EXPECT_EQ(tile_shape(tile, c, gw, TilePadding{.align = 8}).pitch,
              tile_shape(tile, c, gw, TilePadding{}).pitch);
}
} // namespace damn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
