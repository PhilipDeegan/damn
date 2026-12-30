// a level's patches as their tiles, and each tile's place in a field's slice per centering
//  (damn/amr/level_tile_set.hpp)

#include "damn/core/data/tiles/tile_padding.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/centered_box.hpp"

#include "damn/amr/level_tile_set.hpp"

#include "mkn/kul/math.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace damn::amr
{
namespace
{
    std::uint32_t constexpr gw = 2;

    template<std::size_t dim>
    using Box_t = damn::core::Box<int, dim>;

    std::vector<Box_t<2>> patches_2d()
    {
        return {Box_t<2>{{0, 0}, {9, 9}}, Box_t<2>{{10, 0}, {49, 29}}, Box_t<2>{{0, 30}, {63, 63}}};
    }

    std::size_t cells(auto const& box)
    {
        return mkn::kul::math::product(box.shape(), std::size_t{1});
    }

    // each patch's tiles cover it, one after another in its slice, aligned, the slice their sum
    template<LevelTileSpec spec>
    void check(LevelTileSet<spec> const& set, std::vector<Box_t<spec.dim>> const& patches)
    {
        using Set                   = LevelTileSet<spec>;
        std::size_t constexpr align = Set::default_padding.align;
        ASSERT_EQ(set.patches(), patches.size());
        for (std::size_t p = 0; p < patches.size(); ++p)
        {
            auto const tiles = set.tiles(p);
            ASSERT_GT(tiles.size(), 0u);
            std::size_t covered = 0;
            for (auto const& tile : tiles)
            {
                EXPECT_TRUE(damn::core::isIn(tile.lower, patches[p])
                            and damn::core::isIn(tile.upper, patches[p]));
                covered += cells(tile);
            }
            EXPECT_EQ(covered, cells(patches[p])); // the tiler's tiles do not overlap

            for (std::size_t c = 0; c < Set::n_centerings; ++c)
            {
                auto const centering = Set::centering_of(c);
                EXPECT_EQ(Set::index_of(centering), c);
                auto const offsets = set.offsets(centering, p);
                ASSERT_EQ(offsets.size(), tiles.size());
                std::size_t at = 0;
                for (std::size_t t = 0; t < tiles.size(); ++t)
                {
                    EXPECT_EQ(offsets[t], at);
                    EXPECT_EQ(offsets[t] % align, 0u);
                    auto const n = mkn::kul::math::product(
                        damn::core::alloc_shape(tiles[t], centering, gw), std::size_t{1});
                    at += (n + align - 1) / align * align;
                }
                EXPECT_EQ(set.slice(centering, p), at);
            }
        }
    }
} // namespace

TEST(LevelTileSet, untiled_a_patch_is_its_one_box)
{
    auto const patches = patches_2d();
    LevelTileSet<{.dim = 2, .tiled = false}> const set{patches, gw};
    check(set, patches);
    for (std::size_t p = 0; p < patches.size(); ++p)
    {
        ASSERT_EQ(set.tiles(p).size(), 1u);
        EXPECT_EQ(set.tiles(p)[0], patches[p]);
    }
}

TEST(LevelTileSet, tiled_the_patches_tiles_in_order)
{
    auto const patches = patches_2d();
    LevelTileSet<{.dim = 2, .tiled = true}> const set{patches, gw};
    check(set, patches);
    EXPECT_GT(set.tiles(2).size(), 1u); // 64x64 cells: more than one tile
}

TEST(LevelTileSet, three_dimensions)
{
    std::vector const patches{Box_t<3>{{0, 0, 0}, {15, 15, 15}}, Box_t<3>{{16, 0, 0}, {47, 23, 9}}};
    check(LevelTileSet<{.dim = 3, .tiled = true}>{patches, gw}, patches);
    check(LevelTileSet<{.dim = 3, .tiled = false}>{patches, gw}, patches);
}

TEST(LevelTileSet, yee_padding_every_centering_the_same_pitch_but_the_outermost)
{
    using Set = LevelTileSet<{.dim = 3, .tiled = true}>;
    std::vector const patches{Box_t<3>{{0, 0, 0}, {15, 15, 15}}};
    Set const set{patches, gw, damn::core::TilePadding{.yee = true}};
    auto const primal = set.shape(Set::centering_of(0), 0, 0);
    for (std::size_t c = 0; c < Set::n_centerings; ++c)
    {
        auto const shape = set.shape(Set::centering_of(c), 0, 0);
        EXPECT_EQ(shape.pitch[1], primal.pitch[1]);
        EXPECT_EQ(shape.pitch[2], primal.pitch[2]);
        EXPECT_EQ(shape.strides(), primal.strides());
        EXPECT_EQ(shape.pitch[0], shape.shape[0]); // the outermost not padded
    }
    // the tiles back to back, packed: each a tile's pitches long
    for (std::size_t c = 0; c < Set::n_centerings; ++c)
    {
        auto const centering = Set::centering_of(c);
        std::size_t at       = 0;
        for (std::size_t t = 0; t < set.tiles(0).size(); ++t)
        {
            EXPECT_EQ(set.offsets(centering, 0)[t], at);
            at += set.shape(centering, 0, t).values();
        }
        EXPECT_EQ(set.slice(centering, 0), at);
    }
}

TEST(LevelTileSet, padding_per_patch_and_per_tile)
{
    using Set          = LevelTileSet<{.dim = 2, .tiled = true}>;
    auto const patches = patches_2d();
    auto const padding = [](std::size_t const p, std::size_t const t) {
        return p == 0 ? damn::core::TilePadding{}
                      : damn::core::TilePadding{.align = t % 2 ? 8u : 4u, .yee = p == 2};
    };
    Set const set{patches, gw, padding};
    for (std::size_t p = 0; p < patches.size(); ++p)
        for (std::size_t c = 0; c < Set::n_centerings; ++c)
        {
            auto const centering = Set::centering_of(c);
            for (std::size_t t = 0; t < set.tiles(p).size(); ++t)
            {
                auto const want = padding(p, t);
                EXPECT_EQ(set.padding(p, t), want);
                EXPECT_EQ(set.offsets(centering, p)[t] % want.align, 0u);
                auto const shape = set.shape(centering, p, t);
                EXPECT_EQ(shape.pitch[1] > shape.shape[1],
                          want.yee and centering[1] == damn::core::Centering::dual);
            }
        }
}

TEST(LevelTileSet, align_zero_is_packed)
{
    using Set          = LevelTileSet<{.dim = 2, .tiled = true}>;
    auto const patches = patches_2d();
    Set const zero{patches, gw, damn::core::TilePadding{.align = 0}},
        one{patches, gw, damn::core::TilePadding{.align = 1}};
    for (std::size_t p = 0; p < patches.size(); ++p)
        for (std::size_t c = 0; c < Set::n_centerings; ++c)
        {
            auto const centering = Set::centering_of(c);
            EXPECT_EQ(zero.slice(centering, p), one.slice(centering, p));
            for (std::size_t t = 0; t < zero.tiles(p).size(); ++t)
                EXPECT_EQ(zero.offsets(centering, p)[t], one.offsets(centering, p)[t]);
        }
}

TEST(LevelTileSet, no_patches)
{
    LevelTileSet<{.dim = 1, .tiled = true}> const set{{}, gw};
    EXPECT_EQ(set.patches(), 0u);
}

} // namespace damn::amr


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
