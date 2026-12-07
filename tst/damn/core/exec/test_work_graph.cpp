#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/exec/work_graph.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/reset.hpp"
#include "damn/core/sys/monitoring.hpp"

#include "mkn/kul/span.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace damn::core::work_graph_test
{
template<std::size_t dim>
struct TestBoxes
{
    using Box_t = Box<int, dim>;

    explicit TestBoxes(std::vector<Box_t> boxes_)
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

// nodes of a box: its cells grown by the extent, C order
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

// every two pieces of a box whose windows meet are ordered: one reaches the other in the
// graph
template<std::size_t dim>
void expect_ordered(WorkGraph<dim> const& g, WorkGraphSetup const& setup)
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
            if (g.pieces[i].box == g.pieces[j].box and meet(g.pieces[i].cells, g.pieces[j].cells))
            {
                EXPECT_TRUE(reaches[i][j] or reaches[j][i]) << "pieces " << i << " " << j;
            }
        }
}

template<std::size_t dim>
void expect_exact(TestBoxes<dim> const& work, WorkGraphSetup const& setup, int const steps)
{
    WorkGraph<dim> g;
    g.build(work.boxes, work.spans, setup);

    std::size_t covered = 0, cells = 0;
    for (auto const& piece : g.pieces)
        covered += piece.cells.size();
    for (auto const& box : work.boxes)
        cells += box.size();
    EXPECT_EQ(covered, cells);
    expect_ordered(g, setup);

    Nodes<dim> want{work.boxes, setup.extent}, got{work.boxes, setup.extent};
    for (int s = 0; s < steps; ++s)
    {
        for (std::size_t p = 0; p < work.boxes.size(); ++p)
            want.deposit(p, work.boxes[p]);
        g.run([&](std::size_t const p, auto const& c) { got.deposit(p, c); });
    }
    EXPECT_EQ(got.values, want.values);
}

std::array constexpr extents{Extent::point(), Extent::stencil(1, 1), Extent::stencil(2, 2),
                             Extent::stencil(1, 2)};
std::array constexpr separations{Separation::node, Separation::line};

struct WorkGraphTest : ::testing::Test
{
    static void SetUpTestSuite() { init_graph(3); }
    static void TearDownTestSuite() { init_graph(0); }
};


TEST_F(WorkGraphTest, oneDimensionIsExact)
{
    std::vector<Box<int, 1>> boxes{{{0}, {1023}}};
    for (int i = 0; i < 20; ++i)
        boxes.push_back({{2000 + i * 100}, {2000 + i * 100 + 60}});
    TestBoxes<1> const work{boxes};
    for (auto const e : extents)
        for (auto const sep : separations)
            expect_exact(work, {.extent = e, .separation = sep}, 20);
}

TEST_F(WorkGraphTest, slabsAndBlocksAreExact)
{
    TestBoxes<2> const flat{{{{0, 0}, {127, 63}}, {{200, 0}, {215, 15}}, {{300, 0}, {363, 63}}}};
    TestBoxes<3> const deep{{{{0, 0, 0}, {63, 31, 31}}, {{100, 0, 0}, {107, 7, 7}}}};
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

TEST_F(WorkGraphTest, aHeavyBoxIsCutAndItemsWaitForNothing)
{
    TestBoxes<1> const work{{{{0}, {1023}}, {{2000}, {2015}}}};
    WorkGraph<1> g;
    g.build(work.boxes, work.spans, {.extent = Extent::stencil(1, 1)});
    std::size_t items = 0;
    for (std::size_t i = 0; i < g.pieces.size(); ++i)
    {
        if (g.pieces[i].gaps == 0)
            ++items;
        EXPECT_EQ(g.waits[i], g.pieces[i].gaps == 0 ? 0u : 2u); // a remainder: on its two items
    }
    EXPECT_GT(items, 4u);
}

TEST_F(WorkGraphTest, rethrowsAfterEveryPieceIsTaken)
{
    TestBoxes<1> const work{{{{0}, {1023}}}};
    WorkGraph<1> g;
    g.build(work.boxes, work.spans, {.extent = Extent::stencil(1, 1)});
    std::atomic<std::size_t> ran{0};
    EXPECT_THROW(g.run([&](std::size_t, auto const& c) {
        ++ran;
        if (c.lower[0] == 0)
            throw std::runtime_error{"piece"};
    }),
                 std::runtime_error);
    EXPECT_EQ(ran.load(), g.pieces.size());
}

TEST_F(WorkGraphTest, groupedBoxesShareStorageWhereTheyMeet)
{
    // 1D: group 0 two tiles of one patch side by side ([0, 3], [4, 7]: tile 0's deposit reaches
    //  node 4, tile 1's), group 1 a box over the same cells ([0, 3]) in storage of its own
    std::vector<Box<int, 1>> const boxes{{{0}, {3}}, {{4}, {7}}, {{0}, {3}}};
    auto const layout = std::make_shared<mkn::kul::NestedSpanLayout<2> const>(
        std::array<std::vector<std::size_t>, 1>{std::vector<std::size_t>{2, 1}},
        std::vector<std::size_t>{4, 4, 4});
    std::vector<double> const ones(layout->size(), 1.);
    mkn::kul::NestedSpanSet<double const, 2> const weights{ones.data(), layout};

    WorkGraph<1> g;
    g.build(boxes, weights, {.extent = Extent::stencil(0, 1)}, 3);
    ASSERT_EQ(g.pieces.size(), 3u); // light boxes: a piece each
    EXPECT_EQ(g.waits[0], 0u);
    EXPECT_EQ(g.waits[1], 1u) << "the patch's second tile waits for its neighbour";
    EXPECT_EQ(g.waits[2], 0u) << "another group's box waits for nothing";

    // and runs as one: each tile adds its cells' weights to the nodes its extent reaches
    std::vector<int> patch(9, 0), other(5, 0);
    g.run([&](std::size_t const b, auto const& cells) {
        auto& nodes = b < 2 ? patch : other;
        for (int c = cells.lower[0]; c <= cells.upper[0]; ++c)
            ++nodes[c], ++nodes[c + 1];
    });
    std::vector<int> const both{1, 2, 2, 2, 2, 2, 2, 2, 1};
    EXPECT_EQ(patch, both);
    EXPECT_EQ(other, (std::vector<int>{1, 2, 2, 2, 1}));
}

TEST(WorkGraph, runsOnTheCallingThreadWithoutWorkers)
{
    init_graph(0);
    TestBoxes<1> const work{{{{0}, {255}}}};
    expect_exact(work, {.extent = Extent::stencil(2, 2)}, 3);
}

TEST(WorkGraph, restartedWorkersRunOnlyNewRuns)
{
    TestBoxes<1> const work{{{{0}, {1023}}}};
    WorkGraph<1> g;
    for (std::size_t threads : {3u, 3u, 1u})
    {
        init_graph(threads);
        g.build(work.boxes, work.spans, {.extent = Extent::stencil(1, 1)});
        for (int run = 0; run < 3; ++run)
        {
            std::atomic<std::size_t> ran{0};
            g.run([&](std::size_t, auto const&) { ++ran; });
            EXPECT_EQ(ran.load(), g.pieces.size());
        }
    }
    init_graph(0);
}

// its allocations counted (MonitoredAllocator): a graph rebuilt over boxes no larger, and every
//  run, allocate nothing (per step code)
TEST_F(WorkGraphTest, rebuildsAndRunsWithoutAllocating)
{
    auto constexpr allocations
        = [] { return MemoryMonitoring::COUNT("MonitoredAllocator::allocate"); };
    TestBoxes<2> const work{{{{0, 0}, {127, 63}}, {{200, 0}, {215, 15}}, {{300, 0}, {363, 63}}}};
    for (auto const cut : {Cut::slabs, Cut::blocks})
    {
        WorkGraphSetup const setup{.extent = Extent::stencil(1, 2), .cut = cut};
        WorkGraph<2, MonitoredAllocator<std::byte>> g;
        g.build(work.boxes, work.spans, setup);
        g.run([](std::size_t, auto const&) {});
        auto const before = allocations();
        ASSERT_GT(before, 0u); // the first build allocated through it
        for (int step = 0; step < 3; ++step)
        {
            g.build(work.boxes, work.spans, setup);
            g.run([](std::size_t, auto const&) {});
        }
        EXPECT_EQ(allocations(), before);
    }
}

// weight moved from one box to the other: as many pieces, cut the other way round, and the meetings
//  move between pieces: a rebuild still allocates nothing
TEST_F(WorkGraphTest, rebuildsWithWeightMovedWithoutAllocating)
{
    auto constexpr allocations
        = [] { return MemoryMonitoring::COUNT("MonitoredAllocator::allocate"); };
    TestBoxes<1> work{{{{0}, {63}}, {{64}, {127}}}};
    auto const weigh = [&](double const a, double const b) {
        std::ranges::fill(work.weights[0], a);
        std::ranges::fill(work.weights[1], b);
    };
    WorkGraphSetup const setup{.extent = Extent::stencil(1, 1)};
    WorkGraph<1, MonitoredAllocator<std::byte>> g;
    weigh(3, 1);
    g.build(work.boxes, work.spans, setup, 2);
    g.run([](std::size_t, auto const&) {});
    auto const pieces = g.pieces.size();
    auto const before = allocations();
    weigh(1, 3);
    g.build(work.boxes, work.spans, setup, 2);
    g.run([](std::size_t, auto const&) {});
    EXPECT_EQ(g.pieces.size(), pieces);
    EXPECT_EQ(allocations(), before);
}

// the workers hold one job: a run from inside a piece, or from another thread during one, throws
//  and the run in flight finishes
TEST_F(WorkGraphTest, runsDoNotOverlapOrNest)
{
    TestBoxes<1> const work{{{{0}, {1023}}}};
    WorkGraph<1> outer, inner;
    outer.build(work.boxes, work.spans, {.extent = Extent::stencil(1, 1)});
    inner.build(work.boxes, work.spans, {.extent = Extent::stencil(1, 1)});
    std::atomic<std::size_t> ran{0};
    EXPECT_THROW(outer.run([&](std::size_t, auto const& c) {
        ++ran;
        if (c.lower[0] == 0)
            inner.run([](std::size_t, auto const&) {});
    }),
                 std::logic_error);
    EXPECT_EQ(ran.load(), outer.pieces.size());

    std::exception_ptr other;
    outer.run([&](std::size_t, auto const& c) {
        if (c.lower[0] == 0)
            std::thread{[&] {
                try
                {
                    inner.run([](std::size_t, auto const&) {});
                }
                catch (...)
                {
                    other = std::current_exception();
                }
            }}.join();
    });
    EXPECT_THROW(std::rethrow_exception(other), std::logic_error);

    EXPECT_THROW(outer.run([](std::size_t, auto const& c) {
        if (c.lower[0] == 0)
            init_graph(3);
    }),
                 std::logic_error);

    ran = 0;
    outer.run([&](std::size_t, auto const&) { ++ran; });
    EXPECT_EQ(ran.load(), outer.pieces.size());
}

// runs from two threads over disjoint ranges (WorkersScope) go at once, each on its caller and
//  its own threads: both in flight together (each waits in a piece for the other to start); a
//  range over a thread another run holds throws, that run finishing
TEST_F(WorkGraphTest, disjointRangesRunAtOnce)
{
    TestBoxes<1> const work{{{{0}, {1023}}}};
    WorkGraph<1> a, b;
    {
        WorkersScope const scope{{1, 1}};
        EXPECT_EQ(GraphWorkers::INSTANCE().size(), 2u);
        a.build(work.boxes, work.spans, {.extent = Extent::stencil(1, 1)});
    }
    EXPECT_EQ(GraphWorkers::INSTANCE().size(), 4u); // the range back: every thread
    b.build(work.boxes, work.spans, {.extent = Extent::stencil(1, 1)}, 3);

    std::atomic<int> started{0};
    auto const meet = [&] { // the first piece of each run waits for the other run's
        if (started.fetch_add(1) < 2)
            while (started.load() < 2)
                std::this_thread::yield();
    };
    std::atomic<std::size_t> ran_a{0}, ran_b{0};
    std::exception_ptr error;
    std::thread other{[&] {
        try
        {
            WorkersScope const scope{{2, 2}};
            b.run([&](std::size_t, auto const& c) {
                if (c.lower[0] == 0)
                    meet();
                ++ran_b;
            });
        }
        catch (...)
        {
            error = std::current_exception();
        }
    }};
    {
        WorkersScope const scope{{1, 1}};
        a.run([&](std::size_t, auto const& c) {
            if (c.lower[0] == 0)
                meet();
            ++ran_a;
        });
    }
    other.join();
    EXPECT_FALSE(error);
    EXPECT_EQ(ran_a.load(), a.pieces.size());
    EXPECT_EQ(ran_b.load(), b.pieces.size());

    std::exception_ptr overlap;
    {
        WorkersScope const scope{{1, 2}};
        a.run([&](std::size_t, auto const& c) {
            if (c.lower[0] == 0)
                std::thread{[&] {
                    try
                    {
                        WorkersScope const scope{{2, 2}};
                        b.run([](std::size_t, auto const&) {});
                    }
                    catch (...)
                    {
                        overlap = std::current_exception();
                    }
                }}.join();
        });
    }
    EXPECT_THROW(std::rethrow_exception(overlap), std::logic_error);
}

// a run holds its threads until it ends: its workers done, the caller still working, a run from
//  another thread over a range overlapping it throws
TEST_F(WorkGraphTest, aRunHoldsItsThreadsUntilItEnds)
{
    struct Context
    {
        std::atomic<std::size_t> workers_done{0};
        std::exception_ptr other;
    } context;
    WorkersScope const scope{{1, 2}};
    GraphWorkers::INSTANCE()(
        [](void* const c, std::size_t const w) {
            auto& ctx = *static_cast<Context*>(c);
            if (w > 0)
            {
                ++ctx.workers_done;
                return;
            }
            while (ctx.workers_done.load() < 2)
                std::this_thread::yield();
            std::this_thread::sleep_for(std::chrono::milliseconds{10}); // their jobs returned
            std::thread{[&] {
                try
                {
                    WorkersScope const overlapping{{2, 2}};
                    GraphWorkers::INSTANCE()([](void*, std::size_t) {}, nullptr);
                }
                catch (...)
                {
                    ctx.other = std::current_exception();
                }
            }}.join();
        },
        &context);
    ASSERT_TRUE(context.other) << "the overlapping run went ahead";
    EXPECT_THROW(std::rethrow_exception(context.other), std::logic_error);
}

// one thread: the last item releases two remainders, one run straight after it, the other queued
//  behind the heavier one cell box, so a remainder runs last
TEST(WorkGraph, releasedPiecesQueueByWeight)
{
    init_graph(0);
    std::vector<Box<int, 1>> const boxes{{{0}, {99}}, {{200}, {200}}};
    std::vector<double> const light(100, 100), heavy(1, 1000);
    std::vector<std::span<double const>> const weights{light, heavy};
    WorkGraph<1> g;
    g.build(boxes, weights, {.extent = Extent::stencil(1, 1)}, 2);
    ASSERT_GT(g.pieces.size(), 4u);
    std::vector<std::size_t> order;
    g.run([&](std::size_t const b, auto const&) { order.push_back(b); });
    ASSERT_EQ(order.size(), g.pieces.size());
    EXPECT_EQ(order.back(), 0u);
}


// a reset joins every thread (a leaf: its context's, the node: every context's), graphs run on
//  the calling thread after it, setup starts them again
TEST(Reset, joinsThreadsAndSetupStartsThemAgain)
{
    TestBoxes<1> const work{{{{0}, {1023}}}};
    WorkGraph<1> g;
    init_graph(3);
    ThreadPool::INSTANCE().configure(1, 1);
    reset<Reset::graph_threads>();
    EXPECT_EQ(GraphWorkers::INSTANCE().all(), 1u);
    EXPECT_TRUE(ThreadPool::INSTANCE().running());

    init_graph(3);
    ThreadPool::INSTANCE().configure(2, 2);
    reset();
    EXPECT_EQ(GraphWorkers::INSTANCE().all(), 1u);
    EXPECT_FALSE(ThreadPool::INSTANCE().running());
    g.build(work.boxes, work.spans, {.extent = Extent::stencil(1, 1)});
    std::atomic<std::size_t> ran{0};
    g.run([&](std::size_t, auto const&) { ++ran; });
    EXPECT_EQ(ran.load(), g.pieces.size());

    init_graph(3);
    ThreadPool::INSTANCE().configure(1, 1);
    EXPECT_EQ(GraphWorkers::INSTANCE().all(), 4u);
    EXPECT_TRUE(ThreadPool::INSTANCE().running());
    reset();
}

} // namespace damn::core::work_graph_test


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
