// a simulation's grid and mesh refinement as input: defaults, derived members, checks

#include "damn/input/amr.hpp"
#include "damn/input/grid.hpp"
#include "mkn/kul/dao.hpp"

#include "gtest/gtest.h"

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace damn::input
{

static_assert(mkn::kul::dao::Dao<Grid>);
static_assert(mkn::kul::dao::Dao<Amr>);
static_assert(mkn::kul::dao::Dao<Tagging>);
static_assert(mkn::kul::dao::Dao<TaggedQuantity>);
static_assert(mkn::kul::dao::Dao<RefinementBoxes>);

TEST(InputGrid, twoOfThree)
{
    auto const g = resolved(Grid{.cells = {200, 100}, .dl = {.4, .4}});
    EXPECT_EQ(g.cells, (std::vector<int>{200, 100}));
    EXPECT_EQ(g.dl, (std::vector<double>{.4, .4}));
    EXPECT_EQ(g.origin, (std::vector<double>{0, 0}));
    EXPECT_EQ(g.periodic, (std::vector<bool>{true, true}));
    EXPECT_TRUE(g.domain_size.empty());

    // the whole cells that fit, dl the domain over them
    auto const s = resolved(Grid{.dl = {.3}, .domain_size = {10.}});
    EXPECT_EQ(s.cells, (std::vector<int>{33}));
    EXPECT_DOUBLE_EQ(s.dl[0], 10. / 33);

    auto const c = resolved(Grid{.cells = {20}, .domain_size = {10.}});
    EXPECT_DOUBLE_EQ(c.dl[0], .5);
}

TEST(InputGrid, refused)
{
    EXPECT_THROW(resolved(Grid{.cells = {20}}), std::runtime_error); // one of three
    EXPECT_THROW(resolved(Grid{.cells = {20}, .dl = {.1}, .domain_size = {2.}}),
                 std::runtime_error);                                           // all three
    EXPECT_THROW(resolved(Grid{.cells = {9}, .dl = {.1}}), std::runtime_error); // < 10
    EXPECT_THROW(resolved(Grid{.cells = {20, 20}, .dl = {.1}}), std::runtime_error);
    EXPECT_THROW(resolved(Grid{.cells = {20}, .dl = {-.1}}), std::runtime_error);
    EXPECT_THROW(resolved(Grid{.dl = {1.}, .domain_size = {9.}}), std::runtime_error); // 9 cells
    EXPECT_NO_THROW(resolved(Grid{.cells = {20, 0}, .dl = {.1, 0}})); // invariant direction
    EXPECT_THROW(resolved(Grid{.cells = {20, 0}, .dl = {.1, .1}}), std::runtime_error);
    EXPECT_EQ(resolved(Grid{.cells = {20, 0}, .domain_size = {2., 0.}}).dl,
              (std::vector<double>{.1, 0})); // invariant: dl 0
    EXPECT_THROW(resolved(Grid{.cells = {20, 0}, .domain_size = {2., 1.}}), std::runtime_error);
    EXPECT_EQ(resolved(Grid{.dl = {.1, 0}, .domain_size = {2., 0.}}).cells,
              (std::vector<int>{20, 0}));
    EXPECT_THROW(resolved(Grid{.dl = {0.}, .domain_size = {10.}}), std::runtime_error);    // inf
    EXPECT_THROW(resolved(Grid{.dl = {1e-10}, .domain_size = {10.}}), std::runtime_error); // int
}

TEST(InputAmr, defaults)
{
    auto const grid = resolved(Grid{.cells = {200, 100}, .dl = {.4, .4}});
    auto const amr  = resolved(Amr{}, grid);
    EXPECT_EQ(amr.max_nbr_levels, 1);
    EXPECT_EQ(amr.smallest_patch_size, (std::vector<int>{3, 3}));
    EXPECT_TRUE(amr.largest_patch_size.empty());
    EXPECT_TRUE(amr.nesting_buffer.empty()); // no levels past 0
    EXPECT_EQ(amr.tag_buffer, 1);
    EXPECT_EQ(amr.clustering, Clustering::tile);
    EXPECT_FALSE(amr.refines());
}

TEST(InputAmr, refinementBoxes)
{
    auto const grid = resolved(Grid{.cells = {100}, .dl = {.2}});
    Amr amr{.smallest_patch_size = {10}};
    amr.refinement.set<Refinement::boxes>({.levels = {{{.lower = {10}, .upper = {19}}}}});
    auto const r = resolved(amr, grid);
    EXPECT_EQ(r.max_nbr_levels, 2);
    EXPECT_EQ(r.nesting_buffer, (std::vector<int>{1}));
    EXPECT_TRUE(r.refines());

    amr.refinement.set<Refinement::boxes>({.levels = {{{.lower = {10, 0}, .upper = {19, 1}}}}});
    EXPECT_THROW(resolved(amr, grid), std::runtime_error); // 2D boxes in 1D
}

TEST(InputAmr, tagging)
{
    auto const grid = resolved(Grid{.cells = {200, 100}, .dl = {.4, .4}});
    Amr amr{.max_nbr_levels = 3, .smallest_patch_size = {8}, .nesting_buffer = {2}};
    amr.refinement.set<Refinement::tagging>();
    auto const r = resolved(amr, grid);
    EXPECT_EQ(r.max_nbr_levels, 3);
    EXPECT_EQ(r.smallest_patch_size, (std::vector<int>{8, 8})); // one for every dimension
    EXPECT_EQ(r.nesting_buffer, (std::vector<int>{2, 2}));
    EXPECT_EQ(r.refinement.get<Refinement::tagging>().threshold, .1);

    EXPECT_EQ(resolved(Amr{}, grid).max_nbr_levels, 1); // missing: 1
}

// quantities with their criterion's parameters, tag boxes per level from 1, checked
TEST(InputAmr, taggingQuantities)
{
    auto const grid   = resolved(Grid{.cells = {200, 100}, .dl = {.4, .4}});
    auto const tagged = [](Tagging t, int const levels = 3) {
        Amr amr{.max_nbr_levels = levels};
        amr.refinement.set<Refinement::tagging>(std::move(t));
        return amr;
    };
    Tagging const lohner{
        .method = "lohner-per-direction",
        .quantities
        = {{.name = "Bx", .threshold = .3, .parameters = {{"reltol", .01}}}, {.name = "By"}},
        .tag_boxes
        = {{{.lower = {20, 20}, .upper = {39, 39}}}, {{.lower = {50, 50}, .upper = {59, 59}}}}};
    auto const r = resolved(tagged(lohner), grid).refinement.get<Refinement::tagging>();
    ASSERT_EQ(r.quantities.size(), 2u);
    EXPECT_EQ(r.quantities[0].parameters[0].value, .01);
    EXPECT_EQ(r.quantities[1].threshold, .1); // its default
    EXPECT_EQ(r.tag_boxes.size(), 2u);

    EXPECT_THROW(resolved(tagged(lohner, 2), grid), std::runtime_error); // 2 levels of boxes
    EXPECT_THROW(resolved(tagged({.threshold = std::nan("")}), grid), std::runtime_error);
    EXPECT_THROW(resolved(tagged({.quantities = {{.threshold = .2}}}), grid),
                 std::runtime_error); // no name
    EXPECT_THROW(resolved(tagged({.quantities
                                  = {{.name = "B",
                                      .parameters
                                      = {{"reltol", std::numeric_limits<double>::infinity()}}}}}),
                          grid),
                 std::runtime_error);
    EXPECT_THROW(resolved(tagged({.tag_boxes = {{{.lower = {5}, .upper = {9}}}}}), grid),
                 std::runtime_error); // 1D in 2D
    EXPECT_THROW(resolved(tagged({.tag_boxes = {{{.lower = {9, 9}, .upper = {5, 9}}}}}), grid),
                 std::runtime_error); // lower above upper
}

TEST(InputAmr, invariantDirection) // no cells: no size bounds there
{
    auto const grid = resolved(Grid{.cells = {20, 0}, .dl = {.1, 0}});
    EXPECT_EQ(resolved(Amr{}, grid).smallest_patch_size, (std::vector<int>{3, 3}));
    Amr tagging{.max_nbr_levels = 2};
    tagging.refinement.set<Refinement::tagging>();
    EXPECT_EQ(resolved(tagging, grid).nesting_buffer, (std::vector<int>{1, 1}));
}

TEST(InputAmr, refused)
{
    auto const grid = resolved(Grid{.cells = {200, 100}, .dl = {.4, .4}});
    auto tagged     = [](Amr amr) {
        amr.refinement.set<Refinement::tagging>();
        return amr;
    };
    EXPECT_THROW(resolved(Amr{.smallest_patch_size = {2}}, grid), std::runtime_error);
    EXPECT_THROW(resolved(Amr{.smallest_patch_size = {300}}, grid), std::runtime_error);
    EXPECT_THROW(resolved(Amr{.smallest_patch_size = {3, 3, 3}}, grid), std::runtime_error);
    EXPECT_THROW(resolved(Amr{.smallest_patch_size = {8}, .largest_patch_size = {6}}, grid),
                 std::runtime_error);
    EXPECT_THROW(resolved(tagged({.max_nbr_levels = 2, .nesting_buffer = {0}}), grid),
                 std::runtime_error);
    EXPECT_THROW(resolved(tagged({.max_nbr_levels = 2, .nesting_buffer = {2}}), grid),
                 std::runtime_error); // more than half of 3
    EXPECT_THROW(resolved(tagged({.max_nbr_levels = 2, .nesting_buffer = {2147483647}}), grid),
                 std::runtime_error); // no overflow
    EXPECT_THROW(resolved(tagged({.max_nbr_levels = 0}), grid), std::runtime_error);
    EXPECT_THROW(resolved(Amr{.refinement_order = 1}, grid), std::runtime_error);
    // no levels past 0: a nesting buffer has no effect, and is dropped
    EXPECT_TRUE(resolved(Amr{.nesting_buffer = {0}}, grid).nesting_buffer.empty());
}

} // namespace damn::input

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
