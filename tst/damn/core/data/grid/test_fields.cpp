#include "damn/core/data/grid/box_copies.hpp"
#include "damn/core/data/grid/field.hpp"
#include "damn/core/data/grid/field_expr.hpp"
#include "damn/core/data/grid/field_tiles.hpp"
#include "damn/core/data/grid/grid.hpp"
#include "damn/core/data/grid/grid_tiles.hpp"
#include "damn/core/data/grid/level_fields.hpp"
#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/data/grid/tensorfield.hpp"
#include "damn/core/data/grid/vecfield.hpp"
#include "damn/core/data/ndarray/ndarray_vector.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/exec/field_transform.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/allocators.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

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

// a client's expression of two fields, the operators found by ADL
inline auto sum_of(auto const& a, auto const& b)
{
    return damn::core::of(a) + damn::core::of(b);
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

TEST(Fields, aScheduleThatThrowsLeavesNoCopyQueued)
{
    auto const L = layout_of_12();
    Tiles_t tiles{"rho", L, Scalar::rho, 7.};
    auto& copies = box_copies<AllocatorMode::CPU, 1>();
    Grid_t gone{"rho", L, Scalar::rho, -1.};
    EXPECT_THROW(copies.run([&](auto& c) {
        owned_into(c, gone, tiles);
        throw std::runtime_error("scheduling failed");
    }),
                 std::runtime_error);
    copies.run();
    for_each_amr_local(L, centered_ghost_box(L, Scalar::rho),
                       [&](auto const&, auto const& local) { EXPECT_DOUBLE_EQ(gone(local), -1.); });
}

TEST(Fields, aTileSetRebindsInPlaceOverOtherMemory)
{
    auto const L = layout_of_12();
    std::vector<double> a(Tiles_t::values(L, Scalar::rho), 1.);
    std::vector<double> b(a.size(), 2.);
    Tiles_t tiles{"rho", L, Scalar::rho, Tiles_t::Memory{a.data(), a.size()}};
    auto const* const at = &tiles.super();
    tiles.rebind(Tiles_t::Memory{b.data(), b.size()});
    EXPECT_EQ(&tiles.super(), at);
    EXPECT_EQ(tiles[0]().data(), b.data());
    for (auto& tile : tiles)
        for_each_amr_local(tile.layout(), tile.ghost_box(), [&](auto const&, auto const& local) {
            EXPECT_DOUBLE_EQ(tile(local), 2.);
        });
    EXPECT_THROW(tiles.rebind(Tiles_t::Memory{b.data(), b.size() - 1}), std::runtime_error);

    Tiles_t owning{"rho", L, Scalar::rho, 0.};
    EXPECT_THROW(owning.rebind(Tiles_t::Memory{b.data(), b.size()}), std::runtime_error);
}

TEST(Fields, aTransformReenteredOnItsThreadHasItsOwnItems)
{
    using field_transform::item_list;
    auto* outer_items = static_cast<void*>(nullptr);
    {
        auto const outer = item_list<AllocatorMode::CPU, int>();
        outer.items->push_back(1);
        outer_items = outer.items;
        {
            auto const inner = item_list<AllocatorMode::CPU, int>(); // a nested call's
            EXPECT_NE(static_cast<void*>(inner.items), outer_items);
            EXPECT_TRUE(inner.items->empty());
            inner.items->push_back(2);
        }
        EXPECT_EQ(*outer.items, std::vector<int>{1});
    }
    auto const again = item_list<AllocatorMode::CPU, int>(); // the outer's, kept and cleared
    EXPECT_EQ(static_cast<void*>(again.items), outer_items);
    EXPECT_TRUE(again.items->empty());
}

TEST(Fields, anOwnersViewIsOverItsValues)
{
    Grid_t grid{"rho", Scalar::rho, 4};
    EXPECT_TRUE(grid.isUsable());
    EXPECT_EQ(untiled_view(grid).data(), grid.data());
    auto const L = layout_of_12();
    Tiles_t tiles{"rho", L, Scalar::rho, 0.};
    EXPECT_EQ(untiled_view(tiles)()[0]().data(), tiles()[0]().data());
}

TEST(Fields, aReshapedGridsViewHasItsNewShape)
{
    Grid_t grid{"rho", Scalar::rho, std::array<std::uint32_t, 1>{9}, 1.};
    grid.reshape(std::array<std::uint32_t, 1>{4}); // within its capacity
    EXPECT_EQ((*grid).data(), grid.data());
    EXPECT_EQ((*grid).size(), 4u);
    grid.fill(3.);
    EXPECT_DOUBLE_EQ(grid.data()[3], 3.);
    EXPECT_DOUBLE_EQ(grid.data()[4], 1.); // beyond the shape: untouched
}

TEST(Fields, aReshapedGridsCopyHasItsShapesSize)
{
    Grid_t grid{"rho", Scalar::rho, std::array<std::uint32_t, 1>{9}, 1.};
    grid.reshape(std::array<std::uint32_t, 1>{4});
    Grid_t const copy{grid};
    EXPECT_EQ(copy.size(), 4u);
    Grid_t const moved{std::move(grid)};
    EXPECT_EQ(moved.size(), 4u);
}

TEST(Fields, aTensorOfGridsViewIsOverItsValues)
{
    using VecGrid_t = VecField<Grid_t, client::Quantity>;
    auto const L    = layout_of_12();
    VecGrid_t B{"B", client::Quantity::Vector::B, L};
    VecGrid_t const& cB = B;
    auto const view     = untiled_view(cB);
    auto const mview    = untiled_view(B);
    for (std::size_t i = 0; i < 3; ++i)
    {
        EXPECT_EQ(view[i].data(), B[i].data());
        EXPECT_EQ(mview[i].data(), B[i].data());
    }
}

TEST(Fields, copiesNeedTheSameTiles)
{
    auto const L     = layout_of_12();
    auto one_tile    = L;
    auto const whole = TilingSpec::of<TilingMode::greedy>({.max_tile_size = 12});
    one_tile.tiling  = &whole;
    Tiles_t three{"rho", L, Scalar::rho, 0.}, one{"rho", one_tile, Scalar::rho, 1.};
    EXPECT_THROW((*three).copyData(*one), std::runtime_error);
}

TEST(Fields, expressionsKeepTheirScalarsType)
{
    static_assert(std::is_same_v<decltype(expr::lift(1)), expr::Scalar<int>>);
    Grid_t a{"a", Scalar::rho, std::array<std::uint32_t, 1>{4}, 1.};
    Grid_t b{"b", Scalar::rho, std::array<std::uint32_t, 1>{4}, 2.};
    auto const e = client::sum_of(*a, *b);
    EXPECT_DOUBLE_EQ(e(Point<int, 1>{0}), 3.);
}

TEST(Fields, aTileIsAssignedOverASignedBox)
{
    using Layout2_t = PatchLayout<Options{2, 2}>;
    using Grid2_t   = Grid<NdArrayVector<2, double>, Scalar>;
    using Basic2_t  = basic::Field<FieldOpts<Scalar, double>{2, AllocatorMode::CPU}>;
    Layout2_t L{Box<int, 2>{{0, 0}, {3, 3}}, {0.1, 0.1}, {}, 0};
    GridTileSet<Layout2_t, Grid2_t, Basic2_t> tiles{"rho", L, Scalar::rho, 0.};
    Grid2_t const two{"two", L, Scalar::rho, 2.};
    auto& tile = tiles()[0];
    assign(tile, Box<int, 2>{{0, 0}, {1, 1}}, of(*two));
    EXPECT_DOUBLE_EQ(tile(Point<int, 2>{1, 1}), 2.);
    EXPECT_DOUBLE_EQ(tile(Point<int, 2>{2, 2}), 0.);
}

TEST(Fields, levelOpsMayRepeatAndBeFunctions)
{
    Grid_t grid{"rho", Scalar::rho, std::array<std::uint32_t, 1>{4}, 1.};
    LevelFields<AllocatorMode::CPU> fields;
    fields.add(*grid);
    auto const twice = [](double& v) { v *= 2; };
    LevelFields<AllocatorMode::CPU>::for_each_value(std::tie(fields), twice, twice);
    EXPECT_DOUBLE_EQ(grid.data()[3], 4.);
    void (*const plus_one)(double&) = [](double& v) { v += 1; };
    LevelFields<AllocatorMode::CPU>::for_each_value(std::tie(fields), plus_one);
    EXPECT_DOUBLE_EQ(grid.data()[0], 5.);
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
