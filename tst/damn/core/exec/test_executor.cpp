#include "damn/core/exec/executor.hpp"
#include "damn/core/exec/fan_out.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace damn::core
{
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

// compute standing in for patch work: a core kept busy (arithmetic, not only clock reads) until
//  the deadline, as CPU monitors and the scheduler see real work
void spin(std::chrono::milliseconds const d)
{
    auto const end = Clock::now() + d;
    double x = 1.0, y = 0.999999;
    while (Clock::now() < end)
        for (int i = 0; i < 4096; ++i)
            x = x * y + 1e-9;
    double volatile sink = x;
    (void)sink;
}

double ms_since(Clock::time_point const t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Trace
{
    std::mutex m;
    std::vector<std::size_t> order;
    void operator()(std::size_t const i)
    {
        std::scoped_lock lock{m};
        order.push_back(i);
    }
};

// no threads: the calling thread runs every task, lowest priority value first among the ready
TEST(Executor, inlineRunsReadyTasksByPriority)
{
    Executor ex{{{.threads = 0}}};
    TaskGraph g;
    Trace trace;
    auto const root = g.add([&] { trace(0); });
    for (std::size_t i = 1; i <= 4; ++i)
        g.after(g.add([&, i] { trace(i); }, {.priority = int(5 - i)}), root);
    ex.wait(ex.submit(std::move(g)));
    EXPECT_EQ(trace.order, (std::vector<std::size_t>{0, 4, 3, 2, 1}));
}

// one thread: tasks readied together are taken by priority, submission order on ties
TEST(Executor, workerTakesByPriority)
{
    Executor ex{{{.threads = 1}}};
    TaskGraph g;
    Trace trace;
    auto const root = g.add([&] { spin(50ms); });
    for (std::size_t i = 0; i < 6; ++i)
        g.after(g.add([&, i] { trace(i); }, {.priority = int(i % 3)}), root);
    ex.wait(ex.submit(std::move(g)));
    EXPECT_EQ(trace.order, (std::vector<std::size_t>{0, 3, 1, 4, 2, 5}));
}

// a group's thread takes the most costly of a priority first; ties by submission
TEST(Executor, ownGroupTakesTheCostliestFirst)
{
    Executor ex{{{.threads = 1}}};
    TaskGraph g;
    Trace trace;
    auto const root      = g.add([&] { spin(50ms); });
    double const costs[] = {2, 5, 1, 5, 3};
    for (std::size_t i = 0; i < 5; ++i)
        g.after(g.add([&, i] { trace(i); }, {.cost = costs[i]}), root);
    g.after(g.add([&] { trace(9); }, {.priority = -1, .cost = 0}), root);
    ex.wait(ex.submit(std::move(g)));
    EXPECT_EQ(trace.order, (std::vector<std::size_t>{9, 1, 3, 4, 0, 2}));
}

// a worker group's queue: the other group's thread takes the cheapest under its cap, the owner
//  the costliest
TEST(Executor, cheapestUnderTheCapToOthers)
{
    // group 0's thread busy until group 1's took the two under its cap, so group 1's thread
    //  meets group 0's queue whole (bounded: a broken executor fails the order, not hangs)
    Executor ex{{{.threads = 1}, {.threads = 1, .also = {0}, .also_cost = 2.5}}};
    std::mutex m;
    std::vector<std::pair<double, std::size_t>> taken; // cost, group of the thread
    std::atomic<std::size_t> cheap = 0;                // taken by group 1's thread
    thread_local std::size_t mine  = 9;
    TaskGraph g;
    auto const hold = g.add(
        [&] {
            mine            = 0;
            auto const till = Clock::now() + 5s;
            while (cheap.load() < 2 and Clock::now() < till)
                std::this_thread::yield();
        },
        {.group = 0, .cost = 100});
    auto const wake = g.add([&] { mine = 1; }, {.group = 1});
    for (double const cost : {3.0, 1.0, 4.0, 2.0})
    {
        auto const t = g.add(
            [&, cost] {
                spin(20ms);
                std::scoped_lock lock{m};
                taken.emplace_back(cost, mine);
                if (mine == 1)
                    ++cheap;
            },
            {.group = 0, .cost = cost});
        g.after(t, wake);
    }
    std::ignore = hold;
    ex.wait(ex.submit(std::move(g)));
    ASSERT_EQ(taken.size(), 4u);
    for (auto const& [cost, by] : taken)
    {
        if (by == 1)
        {
            EXPECT_LE(cost, 2.5) << "group 1's thread took " << cost;
        }
    }
    // group 1's thread, idle while group 0's spins: the cheapest first, then the next under its
    //  cap; group 0's the costly ones
    EXPECT_EQ(taken[0], (std::pair<double, std::size_t>{1.0, 1}));
    EXPECT_EQ(taken[1], (std::pair<double, std::size_t>{2.0, 1}));
    EXPECT_EQ(taken[2].second, 0u);
    EXPECT_EQ(taken[3].second, 0u);
}

// fan_out: every k once, on the installed executor in chunks; in order without one
TEST(Executor, fanOutRunsEachOnce)
{
    std::vector<std::atomic<int>> hits(1000);
    auto const each = [&](std::size_t const k) { hits[k].fetch_add(1); };
    {
        Executor ex{{{.threads = 4}}};
        fan_out_to() = {.executor = &ex, .group = 0, .tasks = 16};
        bool met     = false;
        fan_out(hits.size(), each, [&] { met = true; });
        fan_out_to() = {};
        EXPECT_TRUE(met);
    }
    for (auto const& h : hits)
        EXPECT_EQ(h.load(), 1);

    Trace trace;
    fan_out(5, [&](std::size_t const k) { trace(k); }); // none installed: in order, here
    EXPECT_EQ(trace.order, (std::vector<std::size_t>{0, 1, 2, 3, 4}));

    Executor ex{{{.threads = 2}}};
    fan_out_to() = {.executor = &ex, .group = 0, .tasks = 4};
    EXPECT_THROW(fan_out(8,
                         [](std::size_t const k) {
                             if (k == 5)
                                 throw std::runtime_error("k 5");
                         }),
                 std::runtime_error);
    fan_out_to() = {};
}

// main tasks and polls on the calling thread, group tasks never
TEST(Executor, mainAndPollsOnTheCallingThread)
{
    Executor ex{{{.threads = 2}}};
    auto const caller = std::this_thread::get_id();
    std::atomic<int> off_main{0}, on_main{0};
    TaskGraph g;
    for (int i = 0; i < 4; ++i)
    {
        auto const w = g.add([&] { off_main += std::this_thread::get_id() != caller; });
        auto const m
            = g.add([&] { on_main += std::this_thread::get_id() == caller; }, {.runs = Runs::main});
        g.after(m, w);
    }
    int polls = 0;
    g.add_poll([&] {
        on_main += std::this_thread::get_id() == caller;
        return ++polls == 3;
    });
    ex.wait(ex.submit(std::move(g)));
    EXPECT_EQ(off_main, 4);
    EXPECT_EQ(on_main, 4 + 3);
}

// polls pending together run lowest priority first, whatever their submission order
TEST(Executor, pollsByPriority)
{
    Executor ex{{{.threads = 0}}};
    TaskGraph g;
    Trace trace;
    g.add_poll([&] { return trace(0), true; }, 10);
    g.add_poll([&] { return trace(1), true; }, -10);
    ex.wait(ex.submit(std::move(g)));
    EXPECT_EQ(trace.order, (std::vector<std::size_t>{1, 0}));
}

// progress() calls a pending poll once, even one that readies a main task each time
TEST(Executor, progressCallsAPollOnce)
{
    Executor ex{{{.threads = 0}}};
    std::vector<Executor::Run> mains;
    int polls = 0, ran = 0;
    bool stop = false;
    TaskGraph g;
    g.add_poll([&] {
        ++polls;
        TaskGraph m;
        m.add([&] { ++ran; }, {.runs = Runs::main});
        mains.push_back(ex.submit(std::move(m)));
        return stop;
    });
    auto const run = ex.submit(std::move(g));
    ex.progress();
    EXPECT_EQ(polls, 1);
    EXPECT_EQ(ran, 1);
    EXPECT_FALSE(run.finished());
    stop = true;
    ex.wait(run);
    EXPECT_TRUE(run.finished());
}

// independent work over n threads: close to total / n, nothing serialised
TEST(Executor, makespanNearTheBound)
{
    std::size_t constexpr threads = 2, tasks = 6;
    auto constexpr each = 200ms;
    Executor ex{{{.threads = threads}}};
    TaskGraph g;
    for (std::size_t i = 0; i < tasks; ++i)
        g.add([&] { spin(each); });
    auto const t0 = Clock::now();
    ex.wait(ex.submit(std::move(g)));
    double const bound = double(tasks / threads) * double(each.count());
    double const took  = ms_since(t0);
    std::printf("makespan %.1f ms, bound %.1f ms\n", took, bound);
    EXPECT_GE(took, bound * 0.95);
    EXPECT_LE(took, bound * 1.2);
}

// a chain (finer level's substeps) waited on while a low priority group (deferred clusters)
//  works beside it: the wait returns with them still going, and the whole takes less than one
//  after the other
TEST(Executor, deferredWorkOverlaps)
{
    std::size_t constexpr compute = 0, background = 1;
    Executor ex{{{.threads = 1}, {.threads = 1, .nice = 5}}};
    TaskGraph g;
    std::vector<TaskGraph::Id> chain;
    for (int i = 0; i < 3; ++i)
    {
        chain.push_back(g.add([&] { spin(200ms); }, {.group = compute}));
        if (i)
            g.after(chain.back(), chain[chain.size() - 2]);
    }
    std::vector<TaskGraph::Id> deferred;
    for (int i = 0; i < 4; ++i)
        deferred.push_back(g.add([&] { spin(200ms); }, {.priority = 10, .group = background}));
    auto const t0  = Clock::now();
    auto const run = ex.submit(std::move(g));
    ex.wait(run, chain);
    double const chain_ms = ms_since(t0);
    EXPECT_FALSE(run.finished());
    ex.wait(run);
    double const all_ms = ms_since(t0);
    std::printf("chain %.1f ms, all %.1f ms (in sequence %d)\n", chain_ms, all_ms, 7 * 200);
    EXPECT_LE(chain_ms, 600 * 1.2);
    EXPECT_LE(all_ms, 800 * 1.2);
}

// a group taking another's tasks when its own queue is empty: group 0's one thread busy, group 1
//  runs the rest of group 0's tasks
TEST(Executor, alsoTakesFromOtherGroups)
{
    Executor ex{{{.threads = 1}, {.threads = 1, .also = {0}}}};
    std::mutex m;
    std::vector<std::thread::id> ids;
    TaskGraph g;
    for (int i = 0; i < 4; ++i)
        g.add(
            [&] {
                spin(100ms);
                std::scoped_lock lock{m};
                ids.push_back(std::this_thread::get_id());
            },
            {.group = 0});
    auto const t0 = Clock::now();
    ex.wait(ex.submit(std::move(g)));
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(std::unique(ids.begin(), ids.end()) - ids.begin(), 2);
    EXPECT_LE(ms_since(t0), 200 * 1.2);
}

// the calling thread keeps polling while every worker computes: a flag set mid task is seen
//  within a few ms
TEST(Executor, pollsAnswerWhileWorkersCompute)
{
    Executor ex{{{.threads = 2}}};
    ex.poll_interval = 200us;
    std::atomic<std::int64_t> set_at{0};
    double seen_after = -1;
    TaskGraph g;
    g.add([&] { spin(300ms); });
    g.add([&] {
        spin(100ms);
        set_at = Clock::now().time_since_epoch().count();
        spin(200ms);
    });
    g.add_poll([&] {
        if (!set_at)
            return false;
        seen_after = double(Clock::now().time_since_epoch().count() - set_at) / 1e6;
        return true;
    });
    ex.wait(ex.submit(std::move(g)));
    std::printf("poll saw the flag after %.3f ms\n", seen_after);
    EXPECT_GE(seen_after, 0);
    EXPECT_LE(seen_after, 5);
}

// a throwing task: its dependents never run, the wait rethrows once the run's tasks ended
TEST(Executor, exceptionStopsDependents)
{
    for (std::size_t const threads : {0, 2})
    {
        Executor ex{{{.threads = threads}}};
        std::atomic<bool> after{false};
        TaskGraph g;
        auto const bad = g.add([] { throw std::runtime_error("bad"); });
        g.after(g.add([&] { after = true; }), bad);
        g.add([] { spin(20ms); });
        auto const run = ex.submit(std::move(g));
        EXPECT_THROW(ex.wait(run), std::runtime_error);
        EXPECT_FALSE(after);
    }
}

// a main task's nested wait on its own run, failed: ends once the workers' tasks have, not on the
//  task it is in. Ordered by handshakes (bounded): the main task waits first, the failure is
//  recorded before the task waited for ends
TEST(Executor, nestedWaitOnAFailedRunEnds)
{
    Executor ex{{{.threads = 2}}};
    TaskGraph g;
    std::atomic<bool> entered{false};
    std::atomic<Executor::Run const*> self{nullptr};
    auto const until = [](auto const& ready) {
        auto const till = Clock::now() + 5s;
        while (!ready() and Clock::now() < till)
            std::this_thread::yield();
    };
    auto const bad  = g.add([&] {
        until([&] { return entered.load(); });
        throw std::runtime_error("bad");
    });
    auto const slow = g.add([&, bad] { // done (its run's error with it) under the executor's lock
        until([&] { return self.load() and self.load()->done(bad); });
    });
    g.add(
        [&] {
            entered = true;
            ex.wait(*self.load(), std::array{slow});
        },
        {.runs = Runs::main}); // run only in the wait below, after self is set
    auto const run = ex.submit(std::move(g));
    self           = &run;
    EXPECT_THROW(ex.wait(run), std::runtime_error);
    EXPECT_TRUE(entered);
}

// another group's thread takes equal costs in submission order
TEST(Executor, cheapestTiesBySubmission)
{
    Executor ex{{{.threads = 1}, {.threads = 1, .also = {0}, .also_cost = 50}}};
    std::mutex m;
    std::vector<std::size_t> order;
    std::atomic<std::size_t> stolen = 0;
    thread_local std::size_t mine   = 9;
    TaskGraph g;
    g.add(
        [&] { // group 0's thread busy until group 1's took them all (bounded)
            mine            = 0;
            auto const till = Clock::now() + 5s;
            while (stolen.load() < 3 and Clock::now() < till)
                std::this_thread::yield();
        },
        {.group = 0, .cost = 100});
    auto const wake = g.add([&] { mine = 1; }, {.group = 1});
    for (std::size_t i = 0; i < 3; ++i)
        g.after(g.add(
                    [&, i] {
                        std::scoped_lock lock{m};
                        order.push_back(i);
                        if (mine == 1)
                            ++stolen;
                    },
                    {.group = 0, .cost = 1}),
                wake);
    ex.wait(ex.submit(std::move(g)));
    EXPECT_EQ(stolen.load(), 3u); // else the hold timed out: the owner's order, not the steal's
    EXPECT_EQ(order, (std::vector<std::size_t>{0, 1, 2}));
}

// the same graph with and without threads: the same values (each task a function of its
//  dependencies' values)
TEST(Executor, threadsChangeNothingButTime)
{
    auto const values = [](std::size_t const threads) {
        std::size_t constexpr n = 24;
        std::vector<double> v(n, 0);
        Executor ex{{{.threads = threads}, {.threads = threads ? 1u : 0u, .nice = 5}}};
        TaskGraph g;
        for (std::size_t i = 0; i < n; ++i)
        {
            g.add(
                [&v, i] {
                    double x = double(i) + 1;
                    if (i >= 3)
                        x += v[i - 1] * 0.5 + v[i - 3] * 0.25;
                    spin(5ms);
                    v[i] = x;
                },
                {.priority = int(i % 4), .group = i % 5 == 4 ? 1u : 0u});
            if (i >= 3)
            {
                g.after(i, i - 1);
                g.after(i, i - 3);
            }
        }
        ex.wait(ex.submit(std::move(g)));
        return v;
    };
    EXPECT_EQ(values(0), values(3));
}

// what a task costs the executor beyond its work: empty tasks, independent (queueing) and as a
//  chain (each a hand over to whichever thread takes the next). A task should be well above it
//  (doc/core/exec/executor.md#granularity); the bound only catches a pathological regression
TEST(Executor, overheadPerTask)
{
    std::size_t constexpr n = 20000;
    auto const per_task     = [&](std::size_t const threads, bool const chain) {
        Executor ex{{{.threads = threads}}};
        TaskGraph g;
        for (std::size_t i = 0; i < n; ++i)
        {
            g.add([] {});
            if (chain and i)
                g.after(i, i - 1);
        }
        auto const t0 = Clock::now();
        ex.wait(ex.submit(std::move(g)));
        return ms_since(t0) * 1e3 / double(n); // us
    };
    for (std::size_t const threads : {0, 2})
        for (bool const chain : {false, true})
        {
            auto const us = per_task(threads, chain);
            std::printf("overhead: %zu threads, %s: %.2f us a task\n", threads,
                        chain ? "chain" : "independent", us);
            EXPECT_LT(us, 100.);
        }
}

} // namespace damn::core

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
