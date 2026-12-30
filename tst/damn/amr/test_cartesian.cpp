#include "damn/core/geometry/box.hpp"

#include "damn/amr/cartesian/coupling.hpp"
#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/cartesian/links.hpp"
#include "damn/amr/cartesian/patch_shape.hpp"
#include "damn/amr/cost.hpp"
#include "damn/amr/coupling.hpp"
#include "damn/amr/decompose.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/physical_boundary.hpp"
#include "damn/amr/topology.hpp"

#include "damn/input/amr.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace damn::amr
{
namespace
{
    using Box2 = core::Box<int, 2>;

    Box2 box(int x0, int y0, int x1, int y1)
    {
        return Box2{{x0, y0}, {x1, y1}};
    }

    // level 0 the domain (40 x 40) in one patch, level 1 one patch over its middle
    Hierarchy<2> two_levels()
    {
        Hierarchy<2> h;
        h.domain     = box(0, 0, 39, 39);
        h.periodic   = {true, true};
        h.max_levels = 3;
        h.ratio      = 2;
        set_level(h, Level<2>{0, {{h.domain, 0, 0}}});
        set_level(h, Level<2>{1, {{box(20, 20, 59, 59), 0, 0}}});
        return h;
    }

    // a level's patch data of ids only, its patches' boxes
    struct IdPatch
    {
        static constexpr std::size_t field_ghost_width = 2;
        int id;
    };
    struct LevelOfIds
    {
        std::vector<std::unique_ptr<IdPatch>> data;
        std::vector<Patch<2>> patches;
    };

    Weigh<2> by_cells()
    {
        return [](int, std::vector<Box2> const& boxes) { return cell_weights(boxes); };
    }
} // namespace

TEST(Cartesian, PatchShapeChopsTheLevel)
{
    auto const h        = two_levels();
    auto const topology = single_node(1);
    Decompose<2> const in{topology, by_cells(), {.largest = {10, 10}}};
    auto const level = decompose_level(h, 0, {h.domain}, in);
    ASSERT_EQ(level.patches.size(), 16u);
    for (auto const& p : level.patches)
        EXPECT_EQ(p.box.shape()[0], 10);
}

TEST(Cartesian, PlannedLevelIsTakenAsPlanned)
{
    auto const h        = two_levels();
    auto const topology = single_node(1);
    auto const in       = [&] { return Decompose<2>{topology, by_cells(), {{10, 10}}}; };
    // a plan from level 1 on: level 1 in its first slot
    std::vector<Level<2>> const planned{h.levels[1]};
    bool made        = false;
    auto const level = decompose_level(h, 1, {box(20, 20, 59, 59)}, planned, [&] {
        made = true;
        return in();
    });
    EXPECT_FALSE(made); // the input only where a level is decomposed
    EXPECT_EQ(level.number, 1);
    EXPECT_EQ(level.patches, planned[0].patches);
    // as many cells elsewhere, or fewer: planned on other cells
    EXPECT_THROW(std::ignore = decompose_level(h, 1, {box(22, 20, 61, 59)}, planned, in),
                 std::runtime_error);
    EXPECT_THROW(std::ignore = decompose_level(h, 1, {box(20, 20, 39, 39)}, planned, in),
                 std::runtime_error);
    // the same cells in other boxes: as planned
    EXPECT_EQ(
        decompose_level(h, 1, {box(20, 20, 39, 59), box(40, 20, 59, 59)}, planned, in).patches,
        planned[0].patches);
}

TEST(Cartesian, UnplannedLevelIsDecomposed)
{
    auto const h        = two_levels();
    auto const topology = single_node(1);
    auto const level = decompose_level(h, 2, {box(40, 40, 79, 79)}, std::vector<Level<2>>{}, [&] {
        return Decompose<2>{topology, by_cells(), {.largest = {20, 20}}};
    });
    EXPECT_EQ(level.patches.size(), 4u);
}

TEST(Cartesian, UnplannedLevelIsSplitByTheFinerLevel)
{
    auto const h        = two_levels();
    auto const topology = single_node(1);
    auto const in       = [&] {
        Decompose<2> d{topology, by_cells(), {.largest = {20, 20}}};
        d.coupling = Coupling{.band = 2};
        return d;
    };
    std::vector<Box2> const boxes{box(20, 20, 59, 59)}, finer{box(60, 60, 79, 79)};
    auto const split  = decompose_level(h, 1, boxes, std::vector<Level<2>>{}, in, &finer);
    auto const direct = decompose_level(h, 1, boxes, in(), &finer);
    EXPECT_EQ(split.patches, direct.patches);
    // without the finer level: its coupled cells not chopped apart
    EXPECT_GT(split.patches.size(),
              decompose_level(h, 1, boxes, std::vector<Level<2>>{}, in).patches.size());
}

TEST(Cartesian, EachClassIsChoppedAtItsSize)
{
    auto const h        = two_levels();
    auto const topology = single_node(1);
    Coupling const coupling{.band = 2, .edge = 2};
    Decompose<2> in{
        topology, by_cells(), {.largest = {40, 40}, .coupled = {{8, 8}}, .edge = {{10, 10}}}};
    in.coupling = coupling;
    std::vector<Box2> const boxes{box(20, 20, 59, 59)}, finer{box(60, 60, 79, 79)};
    auto const regions = coupled_regions(h, 1, finer, coupling);
    auto const within  = [](Box2 const& b, std::vector<Box2> const& region) {
        std::size_t cells = 0;
        for (auto const& r : region)
            if (auto const o = b * r)
                cells += static_cast<std::size_t>(o->size());
        return cells == static_cast<std::size_t>(b.size());
    };
    std::size_t counted[3]{};
    for (auto const& p : decompose_level(h, 1, boxes, in, &finer).patches)
    {
        auto const shape = p.box.shape().toArray();
        auto const max   = *std::ranges::max_element(shape);
        auto const k = within(p.box, regions.coupled) ? 0u : within(p.box, regions.edge) ? 1u : 2u;
        ++counted[k];
        if (k < 2)
        {
            EXPECT_LE(max, k == 0 ? 8 : 10) << p.box;
        }
    }
    EXPECT_GT(counted[0], 0u);
    EXPECT_GT(counted[1], 0u);
    EXPECT_GT(counted[2], 0u);
}

TEST(Cartesian, CouplingFromTheLevelsReach)
{
    // the finer level reads 7 of its cells into this one: 4 of this level's at ratio 2
    static_assert(cartesian::coupling({.same = 3}, {.coarser = 7}, 2, 0).band == 4);
    static_assert(cartesian::coupling({.same = 3}, {.coarser = 8}, 2, 0).band == 4);
    static_assert(cartesian::coupling({.same = 3}, {.coarser = 8}, 2, 0).edge == 0);
    static_assert(cartesian::coupling({.same = 3}, {.coarser = 8}, 2, 2).edge == 6);
    EXPECT_TRUE(cartesian::coupling({}, {}, 2, 0).on()); // band 0: the cells under the finer level
}

TEST(Cartesian, PatchShapeFromTheInput)
{
    auto const h = two_levels();
    damn::input::Amr amr;
    amr.smallest_patch_size = {4, 4};
    auto const by_level     = cartesian::patch_shape_from(amr, h);
    EXPECT_EQ(by_level.largest, (std::array<std::size_t, 2>{40, 40})); // the domain
    EXPECT_EQ(by_level.smallest, (std::array<std::size_t, 2>{4, 4}));
    ASSERT_EQ(by_level.per_level.size(), 3u); // each level's domain
    EXPECT_EQ(by_level.per_level[2], (std::array<std::size_t, 2>{160, 160}));

    amr.largest_patch_size = {10, 20};
    auto const largest     = cartesian::patch_shape_from(amr, h);
    EXPECT_EQ(largest.largest, (std::array<std::size_t, 2>{10, 20}));
    EXPECT_TRUE(largest.per_level.empty());

    amr.largest_patch_size.clear();
    auto far       = h; // level 1 at 2^30: the last level's domain not refined past it
    far.domain     = box(1 << 29, 0, (1 << 29) + 39, 39);
    far.max_levels = 2;
    EXPECT_EQ(cartesian::patch_shape_from(amr, far).per_level.size(), 2u);

    amr.smallest_patch_size = {4, 0};
    EXPECT_THROW(std::ignore = cartesian::patch_shape_from(amr, h), std::runtime_error);
}

TEST(Cartesian, LinkingALevelGivesItANewGeneration)
{
    cartesian::Hierarchy<2> h;
    h.boxes    = two_levels();
    h.topology = single_node(1);
    h.levels.resize(2);
    cartesian::Reach const reach = {.same = 3, .coarser = 6, .ghosts = 2};
    cartesian::link(h, 1, h.boxes.levels[1].patches, reach);
    cartesian::link(h, 0, h.boxes.levels[0].patches, reach);
    EXPECT_EQ(h.levels[1].generation, 1u);
    EXPECT_EQ(h.levels[0].generation, 2u);
    EXPECT_TRUE(h.levels[1].links.to_coarser);
    cartesian::link(h, 1, h.boxes.levels[1].patches, reach); // made again: never one twice
    EXPECT_EQ(h.levels[1].generation, 3u);

    auto too_wide   = reach;
    too_wide.ghosts = 81; // past the periodic level 1's 80 cells
    EXPECT_THROW(cartesian::link(h, 1, h.boxes.levels[1].patches, too_wide), std::runtime_error);
    EXPECT_EQ(h.levels[1].generation, 3u); // as it was
    EXPECT_EQ(h.generations, 3u);
}

TEST(Cartesian, ALevelsPlaceAndSubstepsInItsCoarserLevelsStep)
{
    cartesian::Hierarchy<2> h;
    h.boxes = two_levels(); // ratio 2, 3 levels
    h.levels.resize(2);
    EXPECT_EQ(cartesian::alpha(h, 1, 5.), 1.); // no coarser step: the coarser level's data now
    h.levels[1].coarse_t  = 4.;
    h.levels[1].coarse_dt = 2.;
    EXPECT_EQ(cartesian::alpha(h, 1, 5.), .5);

    EXPECT_EQ(cartesian::time_ratios(h), (std::vector<int>{1, 4, 4})); // dt ~ dx^2 by default
    h.time_ratio_powers = {0, 1};
    EXPECT_EQ(cartesian::time_ratios(h), (std::vector<int>{1, 2, 4}));
    h.time_ratio = 3;
    EXPECT_EQ(cartesian::time_ratio(h, 2), 3);
}

TEST(Cartesian, PhysicalBoundariesOfTheLevelsPatchesThatHaveAny)
{
    auto h     = two_levels();
    h.periodic = {false, true}; // x bounded
    LevelOfIds ld;
    for (int i = 0; auto const& b : {box(0, 0, 19, 39), box(20, 0, 29, 39)})
    {
        ld.data.push_back(std::make_unique<IdPatch>(IdPatch{i++}));
        ld.patches.push_back(Patch<2>{.box = b});
    }
    std::vector<int> with;
    physical_boundaries(h, ld, 0, [&](IdPatch& p, auto const& regions) {
        with.push_back(p.id);
        for (auto const& r : regions)
            EXPECT_EQ(r.sides[0], -1); // past x's lower face only
    });
    EXPECT_EQ(with, std::vector<int>{0}); // the other one is within x
}

TEST(Cartesian, LinksOfLevelZeroHaveNoCoarser)
{
    auto const h     = two_levels();
    auto const links = cartesian::link(h, 0, h.levels[0].patches, 0, single_node(1),
                                       {.same = 3, .coarser = 6, .ghosts = 2});
    EXPECT_EQ(links.neighbours.reach, 3);
    EXPECT_FALSE(links.to_coarser);
    EXPECT_TRUE(links.level_ghost_cells.empty());
}

TEST(Cartesian, LevelGhostCellsAreTheGhostBoxLessTheLevel)
{
    auto const h     = two_levels();
    auto const links = cartesian::link(h, 1, h.levels[1].patches, 0, single_node(1),
                                       {.same = 3, .coarser = 6, .ghosts = 2});
    ASSERT_TRUE(links.to_coarser.has_value());
    if (links.to_coarser)
    {
        EXPECT_EQ(links.to_coarser->reach, 6);
    }
    ASSERT_EQ(links.level_ghost_cells.size(), 1u);
    // the patch's 2 ghost cells all round: none covered by the level's one patch
    std::size_t cells = 0;
    for (auto const& b : links.level_ghost_cells[0])
    {
        cells += b.size();
        EXPECT_FALSE(b * box(20, 20, 59, 59));
    }
    EXPECT_EQ(cells, 44u * 44u - 40u * 40u);
}

TEST(Cartesian, LevelGhostCellsWrapAcrossPeriodicBoundaries)
{
    auto h = two_levels(); // level 1: 0..79 a direction, periodic
    set_level(h, Level<2>{1, {{box(0, 20, 19, 59), 0, 0}, {box(60, 20, 79, 59), 0, 1}}});
    auto const links = cartesian::link(h, 1, h.levels[1].patches, 0, single_node(1),
                                       {.same = 3, .coarser = 6, .ghosts = 2});
    ASSERT_EQ(links.level_ghost_cells.size(), 2u);
    // each patch's 2 ghost cells all round, less the 2 x 40 its neighbour's image covers across x
    for (auto const& ghosts : links.level_ghost_cells)
    {
        std::size_t cells = 0;
        for (auto const& b : ghosts)
            cells += b.size();
        EXPECT_EQ(cells, 24u * 44u - 20u * 40u - 2u * 40u);
    }
}

// level 1 is 80 cells a periodic direction: ghosts wider reach past the images next to it
TEST(Cartesian, GhostsWiderThanAPeriodicLevelThrow)
{
    auto const h = two_levels();
    EXPECT_NO_THROW((void)cartesian::link(h, 1, h.levels[1].patches, 0, single_node(1),
                                          {.same = 3, .coarser = 6, .ghosts = 80}));
    EXPECT_THROW((void)cartesian::link(h, 1, h.levels[1].patches, 0, single_node(1),
                                       {.same = 3, .coarser = 6, .ghosts = 81}),
                 std::runtime_error);
}

} // namespace damn::amr

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
