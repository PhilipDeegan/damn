#ifndef DAMN_TST_CORE_EXEC_THREAD_POOL_TESTS_HPP
#define DAMN_TST_CORE_EXEC_THREAD_POOL_TESTS_HPP

// built threaded and synchronous (DAMN_THREAD_POOL_SYNC): the same results either way

#include "damn/core/exec/reset.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/reset_ids.hpp"

#include "damn/session.hpp"

#include "gtest/gtest.h"

#include <atomic>
#include <chrono>
#include <cstddef>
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

} // namespace damn::core

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

#endif // DAMN_TST_CORE_EXEC_THREAD_POOL_TESTS_HPP
