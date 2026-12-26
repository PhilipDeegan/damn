#ifndef DAMN_TST_CORE_EXEC_THREAD_POOL_TESTS_HPP
#define DAMN_TST_CORE_EXEC_THREAD_POOL_TESTS_HPP

// built threaded and synchronous (DAMN_THREAD_POOL_SYNC): the same results either way

#include "damn/core/exec/cpus.hpp"
#include "damn/core/exec/fan_out.hpp"
#include "damn/core/exec/reset.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/reset_ids.hpp"

#include "damn/session.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <latch>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace damn::core
{
namespace
{
    struct Pools
    {
        explicit Pools(std::size_t const pools = 3, std::size_t const threads = 2)
        {
            ThreadPool::INSTANCE().configure(pools, threads);
        }
        ~Pools() { ThreadPool::INSTANCE().configure(1, 1); }
    };

    // the view of patch i
    struct View
    {
        std::size_t patch;
    };
} // namespace


TEST(ThreadPool, patchExecRunsEveryPatchOnce)
{
    Pools pools;
    std::vector<std::atomic<int>> runs(17);
    ThreadPool::INSTANCE().patch_exec(
        runs.size(), [](std::size_t const i) { return View{i}; },
        [&](View const& v) { ++runs[v.patch]; });
    for (auto const& r : runs)
        EXPECT_EQ(r, 1);
}

// a patch a free thread, of any pool: 4 pools of 1 thread or 1 pool of 4 run 4 patches at once
//  (each waits, a while at most, until all 4 run)
TEST(ThreadPool, patchExecUsesEveryThreadOfEveryPool)
{
    if constexpr (ThreadPool::synchronous)
        GTEST_SKIP() << "synchronous pools: no threads";
    for (auto const& [pools_n, threads] : {std::pair{4u, 1u}, std::pair{1u, 4u}, std::pair{2u, 2u}})
    {
        Pools pools{pools_n, threads};
        std::atomic<std::size_t> running{0}, peak{0};
        ThreadPool::INSTANCE().patch_exec(
            4, [](std::size_t const i) { return View{i}; },
            [&](View const&) {
                auto const now = ++running;
                for (auto p = peak.load(); p < now and !peak.compare_exchange_weak(p, now);)
                    ;
                auto const until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (peak < 4 and std::chrono::steady_clock::now() < until)
                    std::this_thread::yield();
                --running; // peak: tasks running together, not started
            });
        EXPECT_EQ(peak, 4u) << pools_n << " pools of " << threads;
    }
}

// a throwing task or view frees its slot: the call rethrows, the next runs (same layout)
TEST(ThreadPool, patchExecRecoversFromAThrowingTaskOrView)
{
    for (auto const& [pools_n, threads] : {std::pair{1u, 1u}, std::pair{1u, 2u}})
    {
        Pools pools{pools_n, threads};
        auto& tp       = ThreadPool::INSTANCE();
        auto const any = [](std::size_t const i) { return View{i}; };
        EXPECT_THROW(tp.patch_exec(2, any, [](View const&) { throw std::runtime_error("fn"); }),
                     std::runtime_error);
        EXPECT_THROW(tp.patch_exec(
                         2,
                         [](std::size_t const i) {
                             if (i == 1)
                                 throw std::runtime_error("view");
                             return View{i};
                         },
                         [](View const&) {}),
                     std::runtime_error);
        tp.sync(); // nothing left from the failed calls
        std::vector<std::atomic<int>> runs(3);
        tp.patch_exec(runs.size(), any, [&](View const& v) { ++runs[v.patch]; });
        for (auto const& r : runs)
            EXPECT_EQ(r, 1);
    }
}

TEST(ThreadPool, tileExecRunsEveryTileOnce)
{
    Pools pools;
    std::size_t constexpr patches = 5, tiles = 7;
    std::vector<std::atomic<int>> runs(patches * tiles);
    ThreadPool::INSTANCE().tile_exec(
        patches, [](std::size_t const i) { return View{i}; }, [](View const&) { return tiles; },
        [&](View const& v, std::size_t const t) { ++runs[v.patch * tiles + t]; });
    for (auto const& r : runs)
        EXPECT_EQ(r, 1);
}

TEST(ThreadPool, aTaskExceptionIsRethrownOnSync)
{
    Pools pools;
    auto& tp = ThreadPool::INSTANCE();
    tp.async([] { throw std::runtime_error("task"); });
    EXPECT_THROW(tp.sync(), std::runtime_error);
    EXPECT_NO_THROW(tp.sync()); // once
}

// a reset drops a task's exception no sync() took: the next setup's runs start clean
TEST(ThreadPool, aResetDropsAnUnsyncedTaskException)
{
    Pools pools;
    auto& tp = ThreadPool::INSTANCE();
    tp.async([] { throw std::runtime_error("task"); });
    reset<Reset::pool_threads>();
    tp.configure(3, 2);
    std::atomic<int> ran{0};
    tp.async([&] { ++ran; });
    EXPECT_NO_THROW(tp.sync());
    EXPECT_EQ(ran, 1);
}

// synchronous: on the calling thread, in submission order
TEST(ThreadPool, whereTasksRun)
{
    Pools pools;
    auto const caller = std::this_thread::get_id();
    std::vector<std::size_t> order;
    std::atomic<int> on_caller = 0;
    ThreadPool::INSTANCE().patch_exec(
        9, [](std::size_t const i) { return View{i}; },
        [&](View const& v) {
            if (std::this_thread::get_id() == caller)
            {
                ++on_caller;
                order.push_back(v.patch);
            }
        });
    if constexpr (ThreadPool::synchronous)
    {
        EXPECT_EQ(on_caller, 9);
        for (std::size_t i = 0; i < order.size(); ++i)
            EXPECT_EQ(order[i], i);
    }
    else
        EXPECT_EQ(on_caller, 0); // the pools' threads
}

// the sibling pool: its own threads, none of the compute pools'; without one, the caller's
TEST(ThreadPool, siblingTasksRunOnTheirOwnThreads)
{
    auto& tp = ThreadPool::INSTANCE();
    tp.configure(ThreadPool::Layout{.pools = 2, .threads = 2, .siblings = 3});
    auto const caller = std::this_thread::get_id();
    std::mutex mutex;
    std::vector<std::thread::id> compute, sibling;
    tp.patch_exec(
        16, [](std::size_t const i) { return View{i}; },
        [&](View const&) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::scoped_lock lock{mutex};
            compute.push_back(std::this_thread::get_id());
        });
    for (int k = 0; k < 16; ++k)
        tp.sibling_task([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::scoped_lock lock{mutex};
            sibling.push_back(std::this_thread::get_id());
        });
    tp.sibling_wait();
    ASSERT_EQ(sibling.size(), 16u);
    EXPECT_EQ(tp.siblings(), 3u);
    for (auto const id : sibling)
    {
        if constexpr (ThreadPool::synchronous)
            EXPECT_EQ(id, caller);
        else
        {
            EXPECT_NE(id, caller);
            EXPECT_EQ(std::count(compute.begin(), compute.end(), id), 0);
        }
    }

    tp.configure(2, 2); // no sibling pool
    EXPECT_EQ(tp.siblings(), 0u);
    std::thread::id ran;
    tp.sibling_task([&] { ran = std::this_thread::get_id(); });
    tp.sibling_wait();
    EXPECT_EQ(ran, caller);
    tp.configure(1, 1);
}

// pinned (cpus::split): compute threads on cores' first CPUs, sibling threads on their second
TEST(ThreadPool, pinnedThreadsRunOnTheirCpus)
{
    auto const cores = cpus::cores();
    if (cores.size() < 2 or cores[0].size() < 2 or cores[1].size() < 2)
        GTEST_SKIP() << "needs the first 2 cores with SMT siblings";
    auto const before = cpus::allowed();
    auto const pin    = cpus::split(2, 2);
    auto& tp          = ThreadPool::INSTANCE();
    tp.configure(ThreadPool::Layout{.pools = 2, .threads = 1, .siblings = 2, .pin = pin});
    EXPECT_EQ(cpus::current(), pin.main);

    std::mutex mutex;
    std::vector<int> compute, sibling;
    tp.patch_exec(
        16, [](std::size_t const i) { return View{i}; },
        [&](View const&) {
            std::scoped_lock lock{mutex};
            compute.push_back(cpus::current());
        });
    for (int k = 0; k < 16; ++k)
        tp.sibling_task([&] {
            std::scoped_lock lock{mutex};
            sibling.push_back(cpus::current());
        });
    tp.sibling_wait();
    tp.configure(1, 1);
    EXPECT_TRUE(cpus::pin(before));

    auto const in = [](std::vector<int> const& set, int const cpu) {
        return std::find(set.begin(), set.end(), cpu) != set.end();
    };
    if constexpr (!ThreadPool::synchronous) // synchronous: all on the caller, pin.main
    {
        for (auto const cpu : compute)
            EXPECT_TRUE(in(pin.compute, cpu)) << cpu;
        for (auto const cpu : sibling)
            EXPECT_TRUE(in(pin.siblings, cpu)) << cpu;
    }
    for (std::size_t k = 0; k < pin.compute.size(); ++k) // a core's two CPUs
        EXPECT_EQ(cpus::core_of(pin.compute[k]), cpus::core_of(pin.siblings[k]));
}

// only the calling thread pinned: the threads keep the CPUs it had, not its new one
TEST(ThreadPool, threadsWithoutACpuKeepTheCallersFormerCpus)
{
    auto const before = cpus::allowed();
    if (before.size() < 2)
        GTEST_SKIP() << "needs 2 CPUs";
    auto& tp = ThreadPool::INSTANCE();
    tp.configure(ThreadPool::Layout{
        .pools = 2, .threads = 1, .siblings = 1, .pin = {.main = before.back()}});
    EXPECT_EQ(cpus::allowed(), std::vector{before.back()});

    std::mutex mutex;
    std::vector<std::vector<int>> seen;
    tp.patch_exec(
        4, [](std::size_t const i) { return View{i}; },
        [&](View const&) {
            std::scoped_lock lock{mutex};
            seen.push_back(cpus::allowed());
        });
    tp.sibling_task([&] {
        std::scoped_lock lock{mutex};
        seen.push_back(cpus::allowed());
    });
    tp.sibling_wait();
    tp.configure(2, 1); // threads made again while the caller is still pinned
    tp.patch_exec(
        4, [](std::size_t const i) { return View{i}; },
        [&](View const&) {
            std::scoped_lock lock{mutex};
            seen.push_back(cpus::allowed());
        });
    tp.configure(1, 1);
    EXPECT_TRUE(cpus::pin(before));
    if constexpr (!ThreadPool::synchronous)
    {
        for (auto const& cpus : seen)
            EXPECT_EQ(cpus, before);
    }
}

TEST(ThreadPool, aThreadListedAsMinusOneIsNotPinned)
{
    auto const before = cpus::allowed();
    if (before.size() < 2)
        GTEST_SKIP() << "needs 2 CPUs";
    auto& tp = ThreadPool::INSTANCE();
    tp.configure(ThreadPool::Layout{
        .pools = 1, .threads = 2, .siblings = 1, .pin = {.compute = {-1, before[0]}}});

    std::mutex mutex;
    std::vector<std::vector<int>> seen;
    tp.patch_exec(
        8, [](std::size_t const i) { return View{i}; },
        [&](View const&) {
            std::scoped_lock lock{mutex};
            seen.push_back(cpus::allowed());
        });
    tp.configure(1, 1);
    if constexpr (!ThreadPool::synchronous)
    {
        for (auto const& cpus : seen)
            EXPECT_TRUE(cpus == before or cpus == std::vector{before[0]});
    }
}

namespace
{
    // the binary's session (its threads joined at exit, before phlop's timer goes)
    auto const session = damn::make_session();
} // namespace

TEST(Session, madeAtFileScopeWithThePools)
{
    ASSERT_TRUE(session);
    EXPECT_TRUE(ThreadPool::INSTANCE().running());
}

// with hooks: on_done once per patch, on the calling thread; the dispatch order kept
//  (synchronous: the tasks' order too)
TEST(ThreadPool, patchExecHooks)
{
    Pools pools;
    std::size_t constexpr n = 13;
    auto const caller       = std::this_thread::get_id();
    std::vector<std::size_t> order(n), dispatched, done(n, 0), ran;
    for (std::size_t k = 0; k < n; ++k)
        order[k] = n - 1 - k;
    std::atomic<bool> off_caller = false;
    std::mutex ran_mutex;

    ThreadPool::INSTANCE().patch_exec(
        n,
        [&](std::size_t const i) {
            dispatched.push_back(i); // views are made on the calling thread, in dispatch order
            return View{i};
        },
        [&](View const& v) {
            std::scoped_lock lock{ran_mutex};
            ran.push_back(v.patch);
        },
        ThreadPool::PatchHooks{.order = order,
                               .on_done =
                                   [&](std::size_t const i) {
                                       off_caller
                                           = off_caller or std::this_thread::get_id() != caller;
                                       ++done[i];
                                   },
                               .idle = [] {}});

    EXPECT_EQ(dispatched, order);
    EXPECT_FALSE(off_caller);
    for (auto const d : done)
        EXPECT_EQ(d, 1u);
    if constexpr (ThreadPool::synchronous)
    {
        EXPECT_EQ(ran, order);
    }
    EXPECT_THROW(ThreadPool::INSTANCE().patch_exec(
                     n, [](std::size_t const i) { return View{i}; }, [](View const&) {},
                     ThreadPool::PatchHooks{.order   = std::span{order}.first(2),
                                            .on_done = [](std::size_t) {},
                                            .idle    = [] {}}),
                 std::runtime_error);
    for (auto const bad : {std::size_t{0}, n}) // a patch twice (one missing), one out of range
    {
        auto wrong = order;
        wrong[1]   = bad == 0 ? wrong[0] : n;
        EXPECT_THROW(ThreadPool::INSTANCE().patch_exec(
                         n, [](std::size_t const i) { return View{i}; }, [](View const&) {},
                         ThreadPool::PatchHooks{
                             .order = wrong, .on_done = [](std::size_t) {}, .idle = [] {}}),
                     std::runtime_error);
    }
}

// a hook throwing after a task did: the hook's exception leaves, the task's is dropped (the next
//  patch_exec does not rethrow it)
TEST(ThreadPool, patchExecHookThrowDropsTheTasks)
{
    Pools pools;
    std::size_t constexpr n = 4;
    auto const make         = [](std::size_t const i) { return View{i}; };
    EXPECT_THROW(
        ThreadPool::INSTANCE().patch_exec(
            n, make,
            [](View const& v) {
                if (v.patch == 0)
                    throw std::runtime_error("task");
            },
            ThreadPool::PatchHooks{.on_done = [](std::size_t) { throw std::logic_error("hook"); },
                                   .idle    = [] {}}),
        std::logic_error);
    EXPECT_NO_THROW(ThreadPool::INSTANCE().patch_exec(n, make, [](View const&) {}));
    EXPECT_TRUE(ThreadPool::INSTANCE().all_finished());
}

// fan_out through the pools (FanOutTo::run): every k once, a task's own fan_out in order on its
//  thread (patch_exec does not nest), a task's exception rethrown
TEST(ThreadPool, fanOutRunsOnThePools)
{
    Pools pools{2, 2};
    fan_out_to() = {.run = &ThreadPool::fan_out_run, .tasks = 8};
    std::vector<std::atomic<int>> hits(1000), nested(1000 * 3);
    fan_out(hits.size(), [&](std::size_t const k) {
        hits[k].fetch_add(1);
        fan_out(3, [&](std::size_t const j) { nested[k * 3 + j].fetch_add(1); });
    });
    for (auto const& h : hits)
        EXPECT_EQ(h.load(), 1);
    for (auto const& h : nested)
        EXPECT_EQ(h.load(), 1);
    EXPECT_FALSE(ThreadPool::in_task());
    EXPECT_THROW(fan_out(8,
                         [](std::size_t const k) {
                             if (k == 5)
                                 throw std::runtime_error("k 5");
                         }),
                 std::runtime_error);
    fan_out_to() = {};
}

// fan_out between an async() and its sync(): it waits for its own tasks, not for the async one
//  (which waits for the caller here: waiting for the pools would never return), and leaves an
//  async task's exception to sync(). Synchronous pools run an async() task on the caller, before
//  it goes on: none can wait for it
TEST(ThreadPool, fanOutWaitsForItsOwnWorkOnly)
{
    Pools pools{2, 2};
    fan_out_to() = {.run = &ThreadPool::fan_out_run, .tasks = 8};
    auto& tp     = ThreadPool::INSTANCE();
    if (!ThreadPool::synchronous)
    {
        auto const lock = tp.dispatching();
        std::atomic<bool> released{false}, timed_out{false};
        tp.async([&] {
            auto const until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (!released.load() and std::chrono::steady_clock::now() < until)
                std::this_thread::yield();
            timed_out = !released.load();
        });
        std::vector<std::atomic<int>> hits(64);
        fan_out(hits.size(), [&](std::size_t const k) { hits[k].fetch_add(1); });
        released = true; // after the fan-out returned: the async task waited for this
        tp.sync();
        EXPECT_FALSE(timed_out.load());
        for (auto const& h : hits)
            EXPECT_EQ(h.load(), 1);
    }
    {
        auto const lock = tp.dispatching();
        std::atomic<bool> thrown{false};
        tp.async([&] {
            thrown = true;
            throw std::runtime_error("async");
        });
        while (!thrown.load())
            std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(5)); // its guard keeps it
        EXPECT_NO_THROW(fan_out(8, [](std::size_t) {}));
        EXPECT_THROW(
            {
                try
                {
                    tp.sync();
                }
                catch (std::runtime_error const& e)
                {
                    EXPECT_STREQ(e.what(), "async");
                    throw;
                }
            },
            std::runtime_error);
    }
    fan_out_to() = {};
}

// fan_out within a patch_exec on its own thread (make_view) and from a task submitted to a pool
//  directly: in order on that thread, every k once, the outer views intact (a nested patch_exec
//  would take their slots; a direct task waiting on the pools would wait on itself)
TEST(ThreadPool, fanOutInlineWithinADispatch)
{
    Pools pools{2, 2};
    fan_out_to()            = {.run = &ThreadPool::fan_out_run, .tasks = 8};
    std::size_t constexpr n = 16;
    std::vector<std::atomic<int>> hits(n), nested(n * 3);
    std::vector<std::atomic<bool>> off_thread(n);
    auto const caller = std::this_thread::get_id();
    ThreadPool::INSTANCE().patch_exec(
        n,
        [&](std::size_t const i) {
            fan_out(3, [&](std::size_t const j) {
                off_thread[i] = off_thread[i] or std::this_thread::get_id() != caller;
                nested[i * 3 + j].fetch_add(1);
            });
            return std::vector<std::size_t>(64, i); // the view: intact until its task reads it
        },
        [&](auto const& view) {
            for (auto const v : view)
                if (v != view[0])
                    return;
            hits[view[0]].fetch_add(1);
        });
    for (std::size_t i = 0; i < n; ++i)
    {
        EXPECT_EQ(hits[i].load(), 1) << i;
        EXPECT_FALSE(off_thread[i].load()) << i; // make_view's fan_out on the caller
    }
    for (auto const& h : nested)
        EXPECT_EQ(h.load(), 1);

    std::atomic<int> direct{0};
    std::atomic<bool> direct_on_its_thread{true};
    std::latch ran{1};
    ThreadPool::pool(0).detach_task([&] {
        auto const self = std::this_thread::get_id();
        fan_out(8, [&](std::size_t) {
            direct.fetch_add(1);
            if (std::this_thread::get_id() != self)
                direct_on_its_thread = false;
        });
        ran.count_down();
    });
    ran.wait();
    EXPECT_EQ(direct.load(), 8);
    EXPECT_TRUE(direct_on_its_thread.load());
    fan_out_to() = {};
}

// tile_exec's make_view throwing after a patch's tiles went out: they have all run when the
//  exception leaves (they hold fn and their views)
TEST(ThreadPool, tileExecJoinsBeforeAViewsExceptionLeaves)
{
    Pools pools{2, 2};
    std::size_t static constexpr tiles = 8; // static: no capture (hipcc wants one of a local)
    std::atomic<std::size_t> ran{0};
    EXPECT_THROW(ThreadPool::INSTANCE().tile_exec(
                     2,
                     [](std::size_t const i) {
                         if (i == 1)
                             throw std::runtime_error("patch 1");
                         return i;
                     },
                     [](auto const&) { return tiles; },
                     [&](auto const&, std::size_t) {
                         std::this_thread::sleep_for(std::chrono::milliseconds(20));
                         ran.fetch_add(1);
                     }),
                 std::runtime_error);
    EXPECT_EQ(ran.load(), tiles); // patch 0's, joined before the throw left
}

} // namespace damn::core

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

#endif // DAMN_TST_CORE_EXEC_THREAD_POOL_TESTS_HPP
