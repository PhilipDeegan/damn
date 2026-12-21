// OneOf (a spec with modes) and the tiling spec's greedy axes

#include "damn/core/data/tiles/tile_set_mapper.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/one_of.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace damn::core
{
enum class Shape : std::uint8_t { square, circle };
} // namespace damn::core

template<>
struct mkn::kul::dao::names<damn::core::Shape>
{
    static constexpr std::string_view of[] = {"square", "circle"};
};

namespace damn::core
{
namespace
{
    struct Square
    {
        double side = 1;
    };
    struct Circle
    {
        double radius = 1;
    };
    using ShapeSpec = OneOf<Shape, Square, Circle>;

    double area(ShapeSpec const& spec)
    {
        struct Area
        {
            double operator()(Square const& s) const { return s.side * s.side; }
            double operator()(Circle const& c) const { return 3 * c.radius * c.radius; }
        };
        return spec(Area{});
    }

    // a tile set of boxes, as the mapper fills one
    template<std::size_t dim>
    struct BoxTiles
    {
        static constexpr std::size_t dimension = dim;
        using Box_t                            = Box<int, dim>;
        using value_type                       = Box_t;

        Box_t box_;
        std::vector<Box_t> tiles{};

        Box_t const& box() const { return box_; }
        auto& operator()() { return tiles; }
    };

    template<std::size_t dim>
    auto tiles_of(Box<int, dim> const& box, TilingSpec const& spec)
    {
        BoxTiles<dim> set{box};
        tile_set_make_tiles(set, spec);
        return set.tiles;
    }
} // namespace

TEST(OneOf, theActiveModesDaoIsUsed)
{
    auto spec = ShapeSpec::of<Shape::square>({.side = 2});
    EXPECT_EQ(spec.name(), "square");
    EXPECT_EQ(area(spec), 4);
    EXPECT_FALSE(spec.holds<Shape::circle>());

    spec.set<Shape::circle>({.radius = 2});
    EXPECT_EQ(area(spec), 12);
    EXPECT_TRUE(spec.holds<Shape::square>()); // kept: the mode can change back
    EXPECT_EQ(area(spec.select("square")), 4);
}

TEST(OneOf, aModeWithoutItsDaoOrAnUnknownNameThrows)
{
    auto spec = ShapeSpec::of<Shape::square>();
    EXPECT_THROW(spec.get<Shape::circle>(), std::runtime_error);
    EXPECT_THROW(area(spec.select("circle")), std::runtime_error);
    EXPECT_THROW(spec.select("triangle"), std::exception);
}

TEST(TilingSpec, greedyAxesAreTheOnlyOnesSplit)
{
    Box<int, 3> const box{{0, 0, 0}, {14, 14, 14}}; // odd: level 0, tiles of any size
    auto const tiles = [&](std::string const& axes) {
        return tiles_of(
            box, TilingSpec::of<TilingMode::greedy>({.min_tile_size = 4,
                                                     .max_tile_size = 5,
                                                     .greedy_axis = TilingOptions::axes_of(axes)}));
    };

    EXPECT_EQ(tiles("x,y,z").size(), 27u);

    auto const slabs = tiles("y");
    ASSERT_EQ(slabs.size(), 3u);
    for (auto const& t : slabs)
    {
        EXPECT_EQ(t.shape()[0], 15);
        EXPECT_EQ(t.shape()[1], 5);
        EXPECT_EQ(t.shape()[2], 15);
    }

    auto const pencils = tiles("z,x");
    ASSERT_EQ(pencils.size(), 9u);
    for (auto const& t : pencils)
        EXPECT_EQ(t.shape()[1], 15);
}

TEST(TilingSpec, countSpreadsTheLengthOverItsTiles)
{
    Box<int, 3> const box{{0, 0, 0}, {14, 14, 14}};
    auto const tiles = tiles_of(box, TilingSpec::of<TilingMode::count>({.counts = {2, 3, 1}}));
    ASSERT_EQ(tiles.size(), 6u);
    EXPECT_EQ(tile_lengths(TilingCount{.counts = {2, 3, 1}}, 15, 1, 0),
              (std::vector<std::size_t>{8, 7}));
    EXPECT_EQ(tile_lengths(TilingCount{.counts = {2, 3, 1}}, 15, 1, 2),
              (std::vector<std::size_t>{15}));
    // a fine level's (even) box: even lengths
    EXPECT_EQ(tile_lengths(TilingCount{.counts = {3, 1, 1}}, 20, 2, 0),
              (std::vector<std::size_t>{8, 6, 6}));
    // more tiles than cells: a cell (step) each
    EXPECT_EQ(tile_lengths(TilingCount{.counts = {9, 1, 1}}, 6, 2, 0),
              (std::vector<std::size_t>{2, 2, 2}));
}

TEST(TilingSpec, fitIsTheFewestTilesUnderEachAxisMax)
{
    TilingFit const fit{.max_tile_size = {5, 7, 15}};
    EXPECT_EQ(tile_lengths(fit, 15, 1, 0), (std::vector<std::size_t>{5, 5, 5}));
    EXPECT_EQ(tile_lengths(fit, 15, 1, 1), (std::vector<std::size_t>{5, 5, 5}));
    EXPECT_EQ(tile_lengths(fit, 15, 1, 2), (std::vector<std::size_t>{15}));
    EXPECT_EQ(tile_lengths(TilingFit{.max_tile_size = {10, 10, 10}}, 22, 1, 0),
              (std::vector<std::size_t>{8, 7, 7}));

    Box<int, 3> const box{{0, 0, 0}, {14, 14, 14}};
    EXPECT_EQ(tiles_of(box, TilingSpec::of<TilingMode::fit>(fit)).size(), 9u);

    // fine levels (step 2): a max of 1 can't be met, 2 can
    TilingFit const one{.max_tile_size = {1, 1, 1}};
    EXPECT_EQ(tile_lengths(one, 4, 1, 0), (std::vector<std::size_t>{1, 1, 1, 1}));
    EXPECT_THROW(tile_lengths(one, 4, 2, 0), std::runtime_error);
    EXPECT_EQ(tile_lengths(TilingFit{.max_tile_size = {2, 2, 2}}, 4, 2, 0),
              (std::vector<std::size_t>{2, 2}));
}

TEST(TilingSpec, greedyAxisNamesEachAxisOnce)
{
    EXPECT_THROW(TilingOptions::axes_of("x,x"), std::runtime_error);
    EXPECT_THROW(TilingOptions::axes_of("w"), std::runtime_error);
    EXPECT_THROW(TilingOptions::axes_of(""), std::runtime_error);
}

} // namespace damn::core

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
