#include "damn/core/exec/level_graph.hpp"
#include "damn/core/geometry/box.hpp"

#include "gtest/gtest.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace damn::core::level_graph_test
{
template<std::size_t dim>
struct TestLevel
{
    using Box_t = Box<int, dim>;

    explicit TestLevel(std::vector<Box_t> boxes_)
        : boxes{std::move(boxes_)}
    {
        std::size_t c = 0; // unequal, repeatable weights
        for (auto const& box : boxes)
            for (auto& v : weights.emplace_back(box.size()))
                v = 50 + static_cast<double>(c++ * 37 % 50);
        for (auto const& w : weights)
            spans.emplace_back(w);
    }

    std::vector<Box_t> boxes;
    std::vector<std::vector<double>> weights;
    std::vector<std::span<double const>> spans;
};

// nodes of a patch: its cells grown by the extent, C order
template<std::size_t dim>
struct Nodes
{
    Nodes(std::vector<Box<int, dim>> const& boxes, Extent const e)
        : extent{e}
    {
        for (auto const& box : boxes)
        {
            auto& shape   = shapes.emplace_back();
            std::size_t n = 1;
            for (std::size_t a = 0; a < dim; ++a)
                n *= static_cast<std::size_t>(shape[a] = box.shape()[a] + e.reach());
            values.emplace_back(n, 0);
            lowers.push_back(box.lower);
        }
    }

    // a cell adds 1 to every node of its stencil; a relaxed load and store, so a race loses
    // adds
    void deposit(std::size_t const p, Box<int, dim> const& cells)
    {
        auto cell = cells.lower;
        while (true)
        {
            std::array<int, dim> o{};
            o.fill(-extent.lo);
            while (true)
            {
                std::size_t idx = 0;
                for (std::size_t a = 0; a < dim; ++a)
                    idx = idx * static_cast<std::size_t>(shapes[p][a])
                          + static_cast<std::size_t>(cell[a] - lowers[p][a] + extent.lo + o[a]);
                std::atomic_ref<long> node{values[p][idx]};
                node.store(node.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
                if (!next(o, -extent.lo, extent.hi))
                    break;
            }
            if (!next_cell(cell, cells))
                break;
        }
    }

    static bool next(std::array<int, dim>& o, int const lo, int const hi)
    {
        for (std::size_t a = dim; a > 0; --a)
            if (++o[a - 1] <= hi)
                return true;
            else
                o[a - 1] = lo;
        return false;
    }
    static bool next_cell(auto& cell, Box<int, dim> const& cells)
    {
        for (std::size_t a = dim; a > 0; --a)
            if (++cell[a - 1] <= cells.upper[a - 1])
                return true;
            else
                cell[a - 1] = cells.lower[a - 1];
        return false;
    }

    Extent extent;
    std::vector<std::array<int, dim>> shapes;
    std::vector<typename Box<int, dim>::Point_t> lowers;
    std::vector<std::vector<long>> values;
};

// every two pieces of a patch whose windows meet are ordered: one reaches the other in the
// graph
template<std::size_t dim>
void expect_ordered(LevelGraph<dim> const& g, LevelGraphSetup const& setup)
{
    auto const n = g.pieces.size();
    std::vector<std::vector<bool>> reaches(n, std::vector<bool>(n, false));
    for (std::size_t s = 0; s < n; ++s)
    {
        std::vector<std::size_t> stack{s};
        while (!stack.empty())
        {
            auto const i = stack.back();
            stack.pop_back();
            for (auto k = g.after_from[i]; k < g.after_from[i + 1]; ++k)
                if (auto const j = g.after[k]; !reaches[s][j])
                    reaches[s][j] = true, stack.push_back(j);
        }
    }
    int const lo = setup.extent.lo, hi = setup.extent.hi;
    int const extra = setup.separation == Separation::line ? setup.line.values() - 1 : 0;
    auto const meet = [&](auto const& a, auto const& b) {
        for (std::size_t d = 0; d < dim; ++d)
        {
            int const e = d == dim - 1 ? extra : 0;
            if (a.upper[d] + hi + e < b.lower[d] - lo or b.upper[d] + hi + e < a.lower[d] - lo)
                return false;
        }
        return true;
    };
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i + 1; j < n; ++j)
        {
            if (g.pieces[i].patch == g.pieces[j].patch
                and meet(g.pieces[i].cells, g.pieces[j].cells))
            {
                EXPECT_TRUE(reaches[i][j] or reaches[j][i]) << "pieces " << i << " " << j;
            }
        }
}

template<std::size_t dim>
void expect_exact(TestLevel<dim> const& level, LevelGraphSetup const& setup, int const steps)
{
    LevelGraph<dim> g;
    g.build(level.boxes, level.spans, setup);

    std::size_t covered = 0, cells = 0;
    for (auto const& piece : g.pieces)
        covered += piece.cells.size();
    for (auto const& box : level.boxes)
        cells += box.size();
    EXPECT_EQ(covered, cells);
    expect_ordered(g, setup);

    Nodes<dim> want{level.boxes, setup.extent}, got{level.boxes, setup.extent};
    for (int s = 0; s < steps; ++s)
    {
        for (std::size_t p = 0; p < level.boxes.size(); ++p)
            want.deposit(p, level.boxes[p]);
        g.run([&](std::size_t const p, auto const& c) { got.deposit(p, c); });
    }
    EXPECT_EQ(got.values, want.values);
}

std::array constexpr extents{Extent::point(), Extent::stencil(1, 1), Extent::stencil(2, 2),
                             Extent::stencil(1, 2)};
std::array constexpr separations{Separation::node, Separation::line};

struct LevelGraphTest : ::testing::Test
{
    static void SetUpTestSuite() { init_graph(3); }
    static void TearDownTestSuite() { init_graph(0); }
};


TEST_F(LevelGraphTest, oneDimensionIsExact)
{
    std::vector<Box<int, 1>> boxes{{{0}, {1023}}};
    for (int i = 0; i < 20; ++i)
        boxes.push_back({{2000 + i * 100}, {2000 + i * 100 + 60}});
    TestLevel<1> const level{boxes};
    for (auto const e : extents)
        for (auto const sep : separations)
            expect_exact(level, {.extent = e, .separation = sep}, 20);
}

TEST_F(LevelGraphTest, slabsAndBlocksAreExact)
{
    TestLevel<2> const flat{{{{0, 0}, {127, 63}}, {{200, 0}, {215, 15}}, {{300, 0}, {363, 63}}}};
    TestLevel<3> const deep{{{{0, 0, 0}, {63, 31, 31}}, {{100, 0, 0}, {107, 7, 7}}}};
    for (auto const e : extents)
        for (auto const sep : separations)
        {
            for (std::size_t axis : {0u, 1u})
                expect_exact(flat, {.extent = e, .separation = sep, .axis = axis}, 5);
            expect_exact(flat, {.extent = e, .separation = sep, .cut = Cut::blocks}, 5);
            expect_exact(deep, {.extent = e, .separation = sep}, 2);
            expect_exact(deep, {.extent = e, .separation = sep, .cut = Cut::blocks}, 2);
        }
}

TEST_F(LevelGraphTest, aHeavyPatchIsCutAndItemsWaitForNothing)
{
    TestLevel<1> const level{{{{0}, {1023}}, {{2000}, {2015}}}};
    LevelGraph<1> g;
    g.build(level.boxes, level.spans, {.extent = Extent::stencil(1, 1)});
    std::size_t items = 0;
    for (std::size_t i = 0; i < g.pieces.size(); ++i)
    {
        if (g.pieces[i].gaps == 0)
            ++items;
        EXPECT_EQ(g.waits[i], g.pieces[i].gaps == 0 ? 0u : 2u); // a remainder: on its two items
    }
    EXPECT_GT(items, 4u);
}

TEST_F(LevelGraphTest, rethrowsAfterEveryPieceIsTaken)
{
    TestLevel<1> const level{{{{0}, {1023}}}};
    LevelGraph<1> g;
    g.build(level.boxes, level.spans, {.extent = Extent::stencil(1, 1)});
    std::atomic<std::size_t> ran{0};
    EXPECT_THROW(g.run([&](std::size_t, auto const& c) {
        ++ran;
        if (c.lower[0] == 0)
            throw std::runtime_error{"piece"};
    }),
                 std::runtime_error);
    EXPECT_EQ(ran.load(), g.pieces.size());
}

TEST(LevelGraph, runsOnTheCallingThreadWithoutWorkers)
{
    init_graph(0);
    TestLevel<1> const level{{{{0}, {255}}}};
    expect_exact(level, {.extent = Extent::stencil(2, 2)}, 3);
}

} // namespace damn::core::level_graph_test


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
