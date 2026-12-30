#include "damn/core/data/grid/field_tiles.hpp"
#include "damn/core/data/grid/grid.hpp"
#include "damn/core/data/grid/grid_tiles.hpp"
#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/data/ndarray/ndarray_vector.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/centered_box.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/allocators.hpp"

#include "damn/amr/copy_dao.hpp"
#include "damn/amr/field_access.hpp"
#include "damn/amr/field_resource.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/amr/untiled.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace client
{
struct Quantity
{
    enum class Scalar : std::uint8_t { rho, ex };
};

template<std::size_t dim>
constexpr damn::core::Centerings<dim> centering(Quantity::Scalar const q)
{
    damn::core::Centerings<dim> c{};
    c.fill(damn::core::Centering::primal);
    if (q == Quantity::Scalar::ex)
        c[0] = damn::core::Centering::dual;
    return c;
}

struct Options
{
    std::size_t dimension;
    std::uint32_t field_ghost_width;
};
using Layout_t = damn::core::PatchLayout<Options{1, 2}>;
using Grid_t   = damn::core::Grid<damn::core::NdArrayVector<1, double>, Quantity::Scalar>;
using Basic_t  = damn::core::basic::Field<damn::core::FieldOpts<Quantity::Scalar, double>{
    1, damn::AllocatorMode::CPU}>;
using Tiles_t  = damn::core::GridTileSet<Layout_t, Grid_t, Basic_t>;

// a patch of two tiled fields, with their untiled temporaries and a grid table
struct Patch
{
    using Grid_t    = Tiles_t;
    using Untiled_t = damn::amr::UntiledFor_t<Tiles_t>;

    explicit Patch(Layout_t const& L)
        : layout{L}
        , rho{"rho", L, Quantity::Scalar::rho, 0.}
        , ex{"ex", L, Quantity::Scalar::ex, 0.}
    {
    }
    Patch(Patch const&) = delete;
    Patch(Patch&&)      = delete;

    Layout_t layout;
    Tiles_t rho, ex;
    Untiled_t untiled{};
};

void for_each_field_grid(Patch& patch, auto&& fn)
{
    fn(std::string{"rho"}, patch.rho);
    fn(std::string{"ex"}, patch.ex);
}

// a patch of two untiled fields, reached by accessors
struct UntiledPatch
{
    explicit UntiledPatch(Layout_t const& L)
        : rho{"rho", L, Quantity::Scalar::rho, 1.}
        , ex{"ex", L, Quantity::Scalar::ex, 2.}
    {
    }
    UntiledPatch(UntiledPatch const&) = delete;
    UntiledPatch(UntiledPatch&&)      = delete;

    Grid_t rho, ex;
    std::vector<Grid_t*> grid_table_{};
};

void for_each_fixed_field_grid(UntiledPatch& patch, auto&& fn)
{
    fn(std::string{"rho"}, patch.rho);
    fn(std::string{"ex"}, patch.ex);
}

template<typename P>
struct LevelData
{
    std::vector<std::unique_ptr<P>> data;
};
} // namespace client


namespace damn::amr
{
namespace
{
    using client::Grid_t;
    using client::Layout_t;
    using client::Tiles_t;
    using Scalar = client::Quantity::Scalar;

    // 12 cells: tiles of 4
    core::TilingSpec const tiles_of_5
        = core::TilingSpec::of<core::TilingMode::greedy>({.max_tile_size = 5});

    Layout_t layout_of_12(bool const tiled = true)
    {
        Layout_t L{core::Box<int, 1>{{0}, {11}}, {0.1}, {}, 0};
        if (tiled)
            L.tiling = &tiles_of_5;
        return L;
    }

    double value_at(core::Point<int, 1> const& amr)
    {
        return 100. + amr[0];
    }

    void fill_tiles(Tiles_t& tiles, auto&& value)
    {
        for (auto& tile : tiles())
            core::for_each_amr_local(
                tile.layout(), tile.ghost_box(),
                [&](auto const& amr, auto const& local) { tile(local) = value(amr); });
    }

    // fn(amr, the value of every tile whose ghost box holds amr)
    void for_each_tile_value(Tiles_t const& tiles, auto&& fn)
    {
        for (auto const& tile : tiles())
            core::for_each_amr_local(
                tile.layout(), tile.ghost_box(),
                [&](auto const& amr, auto const& local) { fn(amr, tile(local)); });
    }
} // namespace


TEST(FieldResources, aFieldResourceIsItsFieldOnItsCentering)
{
    auto const L     = layout_of_12(false);
    auto const cells = L.cells;
    Grid_t rho{"rho", L, Scalar::rho, 1.}, ex{"ex", L, Scalar::ex, 1.};
    auto const r = field_resource<2>(rho);
    auto const e = field_resource<2>(ex);
    EXPECT_EQ(r.field, std::addressof(rho));
    EXPECT_EQ(domain_box(r, cells).upper[0], domain_box(e, cells).upper[0] + 1);
    EXPECT_EQ(
        ghost_box(r, cells),
        (core::Box<int, 1>{core::centered_ghost_box(cells, client::centering<1>(Scalar::rho), 2)}));
    EXPECT_EQ(checkpoint_box(r, cells), ghost_box(r, cells));

    value(r, cells, core::Point<int, 1>{0}) = 5.;
    EXPECT_DOUBLE_EQ(rho(core::Point<std::uint32_t, 1>{2}), 5.);

    auto const span = box_span(r, cells);
    EXPECT_EQ(span.data(), rho.data());
    EXPECT_THROW((void)box_span(field_resource<3>(rho), cells), std::runtime_error);
}

TEST(FieldResources, aLeaseIsItsTilesValuesUntiled)
{
    auto const L = layout_of_12();
    Tiles_t tiles{"rho", L, Scalar::rho, 0.};
    fill_tiles(tiles, value_at);

    Untiled<Tiles_t> untiled;
    auto& tmp = untiled.lease("rho", tiles, L, Lease::read);
    EXPECT_TRUE(untiled.leased());
    EXPECT_EQ(untiled.find("rho"), &tmp);
    EXPECT_EQ(untiled.find("ex"), nullptr);
    EXPECT_EQ(&untiled.lease("rho", tiles, L, Lease::fill), &tmp); // once per operation
    core::for_each_amr_local(L, core::centered_box(L.cells, client::centering<1>(Scalar::rho)),
                             [&](auto const& amr, auto const& local) {
                                 EXPECT_DOUBLE_EQ(tmp(local), value_at(amr)) << amr;
                             });
    untiled.release();
    EXPECT_FALSE(untiled.leased());
}

TEST(FieldResources, fillAndSumLeasesAreWrittenBack)
{
    auto const L = layout_of_12();
    Tiles_t tiles{"rho", L, Scalar::rho, 0.};
    Untiled<Tiles_t> untiled;

    untiled.lease("rho", tiles, L, Lease::fill).fill(7.);
    untiled.release();
    for_each_tile_value(tiles,
                        [](auto const& amr, double const v) { EXPECT_DOUBLE_EQ(v, 7.) << amr; });

    // each tile's ghost box contributes: the sum is the count of tiles holding a node
    fill_tiles(tiles, [](auto const&) { return 1.; });
    auto& summed = untiled.lease("rho", tiles, L, Lease::read_summed);
    std::vector<double> holders(summed.size(), 0.);
    for_each_tile_value(tiles, [&](auto const& amr, double) {
        holders[core::amr_to_local(L.cells, amr, 2)[0]] += 1.;
    });
    for (std::size_t i = 0; i < summed.size(); ++i)
        EXPECT_DOUBLE_EQ(summed.data()[i], holders[i]) << i;
    untiled.release();
    for_each_tile_value(tiles,
                        [](auto const& amr, double const v) { EXPECT_DOUBLE_EQ(v, 1.) << amr; });
}

TEST(FieldResources, aWholePatchReadOrWriteOfATiledField)
{
    auto const L = layout_of_12();
    Tiles_t tiles{"rho", L, Scalar::rho, 0.};
    fill_tiles(tiles, value_at);
    with_untiled(tiles, [&](auto const& f) {
        EXPECT_DOUBLE_EQ(f(core::amr_to_local(L.cells, core::Point<int, 1>{5}, 2)),
                         value_at(core::Point<int, 1>{5}));
    });
    modify_untiled(tiles, [](auto& f) { f.fill(9.); });
    for_each_tile_value(tiles,
                        [](auto const& amr, double const v) { EXPECT_DOUBLE_EQ(v, 9.) << amr; });

    Grid_t grid{"rho", layout_of_12(false), Scalar::rho, 1.};
    with_untiled(grid, [&](auto const& f) { EXPECT_EQ(std::addressof(f), std::addressof(grid)); });
}

TEST(FieldResources, leasesEndWithTheirOperation)
{
    client::LevelData<client::Patch> ld;
    ld.data.push_back(std::make_unique<client::Patch>(layout_of_12()));
    auto& patch = *ld.data[0];
    {
        Leases leases;
        leases.add(ld, {"ex"}, lease_of<int>());
        ASSERT_NE(patch.untiled.find("ex"), nullptr);
        EXPECT_EQ(patch.untiled.find("rho"), nullptr);
        patch.untiled.find("ex")->fill(3.);
    }
    EXPECT_FALSE(patch.untiled.leased());
    for_each_tile_value(patch.ex,
                        [](auto const& amr, double const v) { EXPECT_DOUBLE_EQ(v, 3.) << amr; });
    static_assert(lease_of<std::decay_t<decltype(sum_borders)>>() == Lease::sum);
}

TEST(FieldResources, aFailedLeaseDropsOnlyItsOwn)
{
    auto const L = layout_of_12();
    Tiles_t rho{"rho", L, Scalar::rho, 0.}, ex{"ex", L, Scalar::ex, 0.};
    Untiled<Tiles_t> untiled;
    untiled.lease("rho", rho, L, Lease::fill);
    untiled.mark();
    auto* const dropped = &untiled.lease("ex", ex, L, Lease::fill);
    untiled.drop_since_mark();
    EXPECT_NE(untiled.find("rho"), nullptr);
    EXPECT_EQ(untiled.find("ex"), nullptr);
    EXPECT_EQ(&untiled.lease("ex", ex, L, Lease::fill), dropped); // its temporary free again
    untiled.release();
}

TEST(FieldResources, accessorsReachAPatchsGridsByPlace)
{
    auto const L = layout_of_12(false);
    client::LevelData<client::UntiledPatch> ld;
    ld.data.push_back(std::make_unique<client::UntiledPatch>(L));
    ld.data.push_back(std::make_unique<client::UntiledPatch>(L));
    auto& patch = *ld.data[0];

    auto const access = field_access<2>(patch, {ResourcePair{"rho", "ex"}});
    ASSERT_EQ(access.size(), 1u);
    fill_grid_tables(ld);
    for (auto const& data : ld.data) // one patch's indices hold for every patch
    {
        EXPECT_EQ(access[0].src(data).field, std::addressof(data->rho));
        EXPECT_EQ(access[0].dst(data).field, std::addressof(data->ex));
        EXPECT_DOUBLE_EQ(value(access[0].dst(data), L.cells, core::Point<int, 1>{3}), 2.);
    }
    EXPECT_THROW(field_access<2>(patch, {ResourcePair{"rho", "particles"}}), std::runtime_error);

    auto const level = level_field_access<FieldGhostWidths{2, 2}>(
        patch, patch, {LevelPair{.coarse = "rho", .fine = "ex"}});
    ASSERT_TRUE(level);
    EXPECT_EQ((*level)[0].coarse_new(ld.data[1]).field, std::addressof(ld.data[1]->rho));
    EXPECT_DOUBLE_EQ(value((*level)[0].fine(ld.data[1]), L.cells, core::Point<int, 1>{3}), 2.);
    EXPECT_FALSE((level_field_access<FieldGhostWidths{2, 2}>(
        patch, patch, {LevelPair{.coarse = "rho", .fine = "particles"}})));
}

} // namespace damn::amr


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
