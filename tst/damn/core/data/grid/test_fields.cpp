#include "damn/core/data/grid/box_copies.hpp"
#include "damn/core/data/grid/field.hpp"
#include "damn/core/data/grid/field_tiles.hpp"
#include "damn/core/data/grid/grid.hpp"
#include "damn/core/data/grid/grid_tiles.hpp"
#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/data/grid/tensorfield.hpp"
#include "damn/core/data/grid/vecfield.hpp"
#include "damn/core/data/ndarray/ndarray_vector.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/allocators.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace client
{
// a client's quantities: its scalars' centerings found by ADL, a vector's components
struct Quantity
{
    enum class Scalar : std::uint8_t { rho, bx, by, bz };
    enum class Vector : std::uint8_t { B };

    template<std::size_t rank>
    using TensorType = Vector;

    static constexpr std::array<Scalar, 3> componentsQuantities(Vector)
    {
        return {Scalar::bx, Scalar::by, Scalar::bz};
    }
};

template<std::size_t dim>
constexpr damn::core::Centerings<dim> centering(Quantity::Scalar const q)
{
    damn::core::Centerings<dim> c{};
    c.fill(damn::core::Centering::primal);
    if (q == Quantity::Scalar::by)
        c[0] = damn::core::Centering::dual;
    return c;
}

// an aggregate of fields with its own plain view
struct Pair
{
    int views = 0;
};
struct PairView
{
    int views;
};
inline PairView untiled_view_of(Pair const& p)
{
    return {p.views + 1};
}
} // namespace client


namespace damn::core
{
namespace
{
    using Scalar = client::Quantity::Scalar;

    struct Options
    {
        std::size_t dimension;
        std::uint32_t field_ghost_width;
    };
    using Layout_t = PatchLayout<Options{1, 2}>;
    using Array_t  = NdArrayVector<1, double>;
    using Grid_t   = Grid<Array_t, Scalar>;
    using Field_t  = Field<1, Scalar, double>;
    using Basic_t  = basic::Field<FieldOpts<Scalar, double>{1, AllocatorMode::CPU}>;
    using Tiles_t  = GridTileSet<Layout_t, Grid_t, Basic_t>;

    // 12 cells: tiles of 5 at most, the remainder rebalanced: 4, 4, 4
    TilingSpec const tiles_of_5 = TilingSpec::of<TilingMode::greedy>({.max_tile_size = 5});

    Layout_t layout_of_12()
    {
        Layout_t L{Box<int, 1>{{0}, {11}}, {0.1}, {}, 0};
        L.tiling = &tiles_of_5;
        return L;
    }

    // a value per AMR index, the same in every tile holding it
    double value_at(Point<int, 1> const& amr)
    {
        return 100. + amr[0];
    }
} // namespace


TEST(Fields, aGridOwnsAndAFieldViews)
{
    auto const L = layout_of_12();
    Grid_t grid{"rho", L, Scalar::rho, 2.};
    EXPECT_EQ(grid.shape(), alloc_shape(L, Scalar::rho));
    EXPECT_EQ(grid.physicalQuantity(), Scalar::rho);
    auto const view = make_field_from(Field_t{"rho", Scalar::rho}, grid.data());
    EXPECT_EQ(view.data(), grid.data());
    EXPECT_EQ(view.name(), "rho");
    EXPECT_DOUBLE_EQ(sum_field(Basic_t{Scalar::rho, grid.data(), grid.shape()}), 2. * grid.size());
}

TEST(Fields, aVecFieldsComponentsAreItsQuantitys)
{
    using VecField_t = VecField<Field_t, client::Quantity>;
    VecField_t const B{"B", client::Quantity::Vector::B};
    EXPECT_EQ(B[0].name(), "B_x");
    EXPECT_EQ(B[2].name(), "B_z");
    EXPECT_EQ(B[1].physicalQuantity(), Scalar::by);
}

TEST(Fields, tilesCoverThePatch)
{
    auto const L = layout_of_12();
    Tiles_t tiles{"rho", L, Scalar::rho, 0.};
    ASSERT_EQ(tile_count(tiles), 3u);
    EXPECT_EQ(tile_layout(tiles, 0).cells, (Box<int, 1>{{0}, {3}}));
    EXPECT_EQ(tile_layout(tiles, 2).cells, (Box<int, 1>{{8}, {11}}));
    EXPECT_DOUBLE_EQ(tile_layout(tiles, 2).origin[0], 0.8);
    // a tile's ghosts overlap its neighbours': more values than the untiled field
    Grid_t const untiled{"rho", L, Scalar::rho};
    EXPECT_GE(Tiles_t::values(L, Scalar::rho), untiled.size());
}

TEST(Fields, boxCopiesRoundTripThroughAnUntiledField)
{
    auto const L = layout_of_12();
    Tiles_t tiles{"rho", L, Scalar::rho, 0.};
    for (auto& tile : tiles())
        for_each_amr_local(
            tile.layout(), tile.ghost_box(),
            [&](auto const& amr, auto const& local) { tile(local) = value_at(amr); });

    auto& copies = box_copies<AllocatorMode::CPU, 1>();
    Grid_t untiled{"rho", L, Scalar::rho, -1.};
    owned_into(copies, untiled, tiles);
    copies.run();
    for_each_amr_local(L, centered_ghost_box(L, Scalar::rho),
                       [&](auto const& amr, auto const& local) {
                           EXPECT_DOUBLE_EQ(untiled(local), value_at(amr)) << amr;
                       });

    Tiles_t back{"rho", L, Scalar::rho, 0.};
    into_tile_ghosts(copies, back, untiled);
    copies.run();
    for (auto& tile : back())
        for_each_amr_local(tile.layout(), tile.ghost_box(),
                           [&](auto const& amr, auto const& local) {
                               EXPECT_DOUBLE_EQ(tile(local), value_at(amr)) << amr;
                           });
}

TEST(Fields, aClientsAggregateGivesItsOwnView)
{
    EXPECT_EQ(untiled_view(client::Pair{.views = 1}).views, 2);
}

} // namespace damn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
