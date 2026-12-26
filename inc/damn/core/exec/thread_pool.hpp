#ifndef DAMN_CORE_EXEC_THREAD_POOL_HPP
#define DAMN_CORE_EXEC_THREAD_POOL_HPP

// ThreadPool: n_pools BS thread pools of threads_per_pool threads. patch_exec: a patch a task on
// the first free thread of any pool (4 pools of 1 thread or 1 pool of 4 alike); tile_exec: a
// patch to an idle pool, its tiles to that pool's threads. Beside them, a sibling pool (none by
// default): threads for data movement (copies' local moves), isolated from the compute pools,
// meant for the compute cores' SMT siblings (cpus::split). Threads pinned by a Layout's placement
//
// -DDAMN_THREAD_POOL_SYNC=1: every pool is synchronous, a task runs on the calling thread when
// it is submitted, in submission order. The same calls and results, no threads: serial numbers
// for timings and hardware counters (which count the calling thread), and simpler debugging

#include "BS_thread_pool.hpp"
#include "damn/core/exec/cpus.hpp"
#include "damn/core/exec/fan_out.hpp"
#include "damn/core/memory/scratch.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <exception>
#include <latch>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(DAMN_THREAD_POOL_SYNC)
#define DAMN_THREAD_POOL_SYNC 0
#endif

namespace damn::core
{
// a pool whose tasks run when submitted, on the submitting thread: what ThreadPool uses with
// DAMN_THREAD_POOL_SYNC
struct SynchronousPool
{
    explicit SynchronousPool(std::size_t const /*threads*/) {}

    void detach_task(auto&& task) { task(); }
    MKN_KUL_FN_SIG_RET std::size_t get_tasks_total() const { return 0; } // all done when submitted
    void wait() {}
    bool wait_for(auto const&) const { return true; } // never anything left to wait for
};

struct ThreadPool
{
    bool static constexpr synchronous = DAMN_THREAD_POOL_SYNC;
    using Pool
        = std::conditional_t<synchronous, SynchronousPool, ::BS::thread_pool<::BS::tp::none>>;

    static inline std::size_t n_pools          = 1;
    static inline std::size_t threads_per_pool = 1;

    auto static inline const _1ms = std::chrono::milliseconds(1);
    // patch_exec with hooks: how long a busy pool is waited for before the hooks run again
    static constexpr std::chrono::microseconds hooks_wait{20};

    ThreadPool() { configure(n_pools, threads_per_pool); }

    // the pools' shape, and where their threads run (pin: none, unpinned)
    struct Layout
    {
        std::size_t pools = 1, threads = 1; // compute: pools of threads
        std::size_t siblings = 0;           // the sibling pool's threads, none: no sibling pool
        cpus::Placement pin{};              // empty or a CPU per thread (cpus::split)
    };

    // (re)builds the pools, only while no task is in flight
    void configure(std::size_t const pools, std::size_t const threads)
    {
        configure(Layout{.pools = pools, .threads = threads});
    }

    // pinned: each compute and sibling thread on its CPU as it starts, the calling thread on
    //  pin.main after (so threads without a CPU do not start on it). Throws if a thread could not
    //  be pinned (no pools left)
    void configure(Layout const& layout)
    {
        if (layout.pools == 0 or layout.threads == 0)
            throw std::runtime_error("ThreadPool: pools and threads_per_pool must be > 0");
        auto const& pin = layout.pin;
        if (!pin.compute.empty() and pin.compute.size() != layout.pools * layout.threads)
            throw std::runtime_error("ThreadPool: a CPU per compute thread, or none");
        if (!pin.siblings.empty() and pin.siblings.size() != layout.siblings)
            throw std::runtime_error("ThreadPool: a CPU per sibling thread, or none");

        stop();
        n_pools          = layout.pools;
        threads_per_pool = layout.threads;
        mutices          = std::vector<std::mutex>(n_pools);
        try
        {
            thread_pools.reserve(n_pools);
            for (std::size_t i = 0; i < n_pools; ++i)
                thread_pools.emplace_back(make_pool_(threads_per_pool, pin.compute, i));
            if (layout.siblings > 0)
                sibling_pool = make_pool_(layout.siblings, pin.siblings, 0);
            sibling_threads_ = layout.siblings;
            if (pin.main >= 0 and !main_pinned_)
                unpinned_ = cpus::allowed();
            if (!cpus::pin(pin.main))
                throw std::runtime_error("ThreadPool: the calling thread not pinned");
            main_pinned_ = main_pinned_ or pin.main >= 0;
        }
        catch (...)
        {
            stop();
            throw;
        }
    }

    // joins and destroys every pool's threads, configure() is needed before further use. A task's
    //  exception no sync() took is dropped: the next runs start clean
    void stop()
    {
        sibling_pool.reset();
        sibling_threads_ = 0;
        thread_pools.clear(); // BS's destructor waits for queued tasks, then joins
        pool_idx = 0;
        std::scoped_lock lock{error_mutex_};
        error_ = nullptr;
    }

    MKN_KUL_FN_SIG_RET bool running() const { return !thread_pools.empty(); }

    // whether this thread is running one of the pools' tasks (a synchronous pool's too)
    MKN_KUL_FN_SIG_RET static bool in_task() { return in_task_(); }

    // FanOutTo::run on the pools: task(t) for every t < n; every one runs, the first exception
    //  rethrown after. Its own work only: helper tasks on the pools and this thread claim the
    //  indices in turn, and this thread waits for the claimed ones alone, not for the pools (an
    //  async() task outstanding, which may wait on this thread, is not waited for), its errors
    //  its own (an async() task's stay for sync()). A helper that starts once every index is
    //  claimed does nothing. In order on this thread when the pools cannot take them, stopping
    //  at a task's exception: in one of their tasks or on any pool's thread (a task submitted to
    //  a pool directly), within a patch_exec or tile_exec on this thread (make_view, a hook), or
    //  with one thread in all
    static void fan_out_run(std::size_t const n, FanOutTask const task)
    {
        if (in_task() or dispatch_depth_() > 0 or ::BS::this_thread::get_pool().has_value()
            or n_pools * threads_per_pool < 2 or n < 2)
        {
            for (std::size_t t = 0; t < n; ++t)
                task(t);
            return;
        }
        INSTANCE().fan_out_(n, task);
    }

    // the sibling pool's threads, 0: none
    MKN_KUL_FN_SIG_RET std::size_t siblings() const { return sibling_threads_; }

    // fn() on a sibling thread, or here if there are none; fn must not throw (nothing keeps its
    //  exception: the caller's to catch and keep)
    void sibling_task(auto&& fn)
    {
        if (sibling_pool)
            sibling_pool->detach_task(std::forward<decltype(fn)>(fn));
        else
            fn();
    }

    // every sibling task has run
    void sibling_wait()
    {
        if (sibling_pool)
            sibling_pool->wait();
    }

    static ThreadPool& INSTANCE()
    {
        static ThreadPool i;
        return i;
    }

    auto& get_pool(std::size_t const idx)
    {
        assert(n_pools > 0);
        assert(threads_per_pool > 0);
        assert(idx < thread_pools.size());
        return *thread_pools[idx];
    }

    auto& get_mutex(std::size_t const idx)
    {
        assert(idx < mutices.size());
        return mutices[idx];
    }

    static auto& pool(std::size_t const idx = 0) { return INSTANCE().get_pool(idx); }
    static auto& mutex(std::size_t const idx = 0) { return INSTANCE().get_mutex(idx); }

    void async(auto&& fn)
    {
        assert(thread_pools.size());
        thread_pools[first_ready_idx()]->detach_task(guard(fn));
    }

    // BS's worker loop swallows exceptions: every task goes through guard(fn), which keeps the
    // first one thrown for sync() to rethrow on the calling thread, where it takes the same path
    // as in a serial run (the caller's handler: abort, or an emergency dump)
    auto guard(auto&& fn)
    {
        return [this, fn = std::forward<decltype(fn)>(fn)]() mutable {
            InTask const in{};
            try
            {
                fn();
            }
            catch (...)
            {
                std::scoped_lock lock{error_mutex_};
                if (!error_)
                    error_ = std::current_exception();
            }
        };
    }

    // the pools take one dispatcher at a time (their view slots, the round robin, sync's join
    //  are its): patch_exec and tile_exec hold this, as does whoever detaches tasks itself until
    //  its sync(); recursive, so a dispatcher's own nested calls go through
    MKN_KUL_FN_SIG_RET std::unique_lock<std::recursive_mutex> dispatching()
    {
        return std::unique_lock{dispatch_mutex_};
    }

    // all tasks of all pools have run on return, rethrows the first exception of any of them
    void sync()
    {
        join_();
        rethrow_();
    }

    // patch_exec / tile_exec: view = make_view(i) is built once per patch into a free slot (a
    //  thread's: patch_exec's free again when its task ends; tile_exec's a pool's, free once it
    //  is idle). Views are only ever built and destroyed on this (calling) thread: they may copy
    //  python callables whose copy/destruction takes the GIL, which this thread holds while
    //  waiting in sync() -> deadlock if done in a task

    // patch_exec's hooks, keeping this (calling) thread at work while patches run, e.g. MPI from
    //  one thread:
    //   order    the dispatch order (indices into [0, n_patches)), empty: 0, 1, ...
    //   on_done  on_done(i) on this thread once fn has run for patch i
    //   idle     idle() on this thread while it waits for a free thread
    // a patch whose fn throws gets no on_done; the first exception is rethrown on return, unless a
    //  hook throws: its exception leaves (after the tasks are joined), the tasks' is dropped
    template<typename OnDone, typename Idle>
    struct PatchHooks
    {
        std::span<std::size_t const> order{};
        OnDone on_done;
        Idle idle;
    };
    struct NoDone
    {
        void operator()(std::size_t const /*i*/) const {}
    };
    struct Yield
    {
        void operator()() const { std::this_thread::yield(); }
    };

    // fn(view) for every patch i in [0, n_patches) has run on return, a task per patch on the
    //  first free thread of any pool
    void patch_exec(std::size_t const n_patches, auto const& make_view, auto const& fn)
    {
        patch_exec(n_patches, make_view, fn, PatchHooks<NoDone, Yield>{});
    }

    template<typename OnDone, typename Idle>
    void patch_exec(std::size_t const n_patches, auto const& make_view, auto const& fn,
                    PatchHooks<OnDone, Idle> const& hooks)
    {
        using View                 = std::remove_cvref_t<decltype(make_view(std::size_t{0}))>;
        constexpr bool tracks_done = !std::is_same_v<OnDone, NoDone>;
        constexpr bool hooked      = tracks_done or !std::is_same_v<Idle, Yield>;
        auto const lock            = dispatching();
        InDispatch const in_dispatch{};
        if (!hooks.order.empty())
            check_order_(hooks.order, n_patches);
        auto& slots = view_slots_<View>(n_pools * threads_per_pool);
        auto& used  = slots_used_(slots.size()); // none: calls don't nest, each ends joined

        std::mutex done_mutex;
        ScratchVector<std::size_t> done, ready; // swapped: the workers append while hooks run
        auto const drain = [&] {
            if constexpr (tracks_done)
            {
                {
                    std::scoped_lock lock{done_mutex};
                    std::swap(*ready, *done);
                }
                for (auto const i : ready)
                    hooks.on_done(i);
                (*ready).clear();
            }
        };
        auto const between = [&] { // then up to hooks_wait for a task to end: no spinning on idle
            drain();
            hooks.idle();
            thread_pools[pool_idx % n_pools]->wait_for(hooks_wait);
        };

        // the tasks joined (they hold fn and their views), then the views destroyed here: on
        //  return, and before a make_view or submission exception leaves
        auto const finish = [&]() {
            join_();
            for (auto& slot : slots) // don't keep views of patch data past this call
                slot.reset();
        };
        try
        {
            for (std::size_t k = 0; k < n_patches; ++k)
            {
                auto const i        = hooks.order.empty() ? k : hooks.order[k];
                auto const pool_idx = first_free_idx(between);
                std::size_t slot
                    = 0; // a free one: a free thread's task ended, its slot freed first
                while (used[slot].load(std::memory_order_acquire))
                    slot = (slot + 1) % slots.size();
                used[slot].store(true, std::memory_order_relaxed);
                try
                {
                    auto& view       = slots[slot].emplace(make_view(i));
                    auto* const flag = &used[slot];
                    if constexpr (tracks_done)
                        get_pool(pool_idx).detach_task(
                            guard([&fn, &view, &done_mutex, &done, flag, i] {
                                SlotRelease const release{flag}; // fn's exception too: guard()
                                fn(view);
                                std::scoped_lock lock{done_mutex};
                                done.push_back(i);
                            }));
                    else
                        get_pool(pool_idx).detach_task(guard([&fn, &view, flag] {
                            SlotRelease const release{flag}; // fn's exception too: guard() keeps it
                            fn(view);
                        }));
                }
                catch (...)
                { // no task took it
                    used[slot].store(false, std::memory_order_relaxed);
                    throw;
                }
            }
            if constexpr (hooked)
                while (!all_finished(hooks_wait))
                    between();
        }
        catch (...)
        { // make_view's, a submission's or a hook's: it leaves, a task's exception is dropped
            finish();
            drop_error_();
            throw;
        }
        finish();
        try
        {
            drain();
        }
        catch (...)
        {
            drop_error_();
            throw;
        }
        rethrow_();
    }

    // fn(view, t) for every tile t in [0, n_tiles(view)) of every patch i has run on return, the
    // tiles of a patch are tasks on its pool's threads
    void tile_exec(std::size_t const n_patches, auto const& make_view, auto const& n_tiles,
                   auto const& fn)
    {
        using View      = std::remove_cvref_t<decltype(make_view(std::size_t{0}))>;
        auto const lock = dispatching();
        InDispatch const in_dispatch{};
        auto& slots = view_slots_<View>(n_pools);

        // the tasks joined (they hold fn and their views), then the views destroyed here: on
        //  return, and before a make_view, n_tiles or submission exception leaves
        auto const finish = [&]() {
            join_();
            for (auto& slot : slots) // don't keep views of patch data past this call
                slot.reset();
        };
        try
        {
            for (std::size_t i = 0; i < n_patches; ++i)
            {
                auto const pool_idx = first_ready_idx();
                auto& view          = slots[pool_idx].emplace(make_view(i));
                auto const tile_cnt = n_tiles(view);
                for (std::size_t t = 0; t < tile_cnt; ++t)
                    get_pool(pool_idx).detach_task(guard([&fn, &view, t] { fn(view, t); }));
            }
        }
        catch (...)
        { // make_view's, n_tiles' or a submission's: it leaves, a task's exception is dropped
            finish();
            drop_error_();
            throw;
        }
        finish();
        rethrow_();
    }

    MKN_KUL_FN_SIG_RET bool all_finished() const { return all_finished(_1ms); }
    MKN_KUL_FN_SIG_RET bool all_finished(auto const& wait) const
    {
        for (std::size_t i = 0; i < n_pools; ++i)
            if (!thread_pools[i]->wait_for(wait))
                return false;
        return true;
    }


    auto is_finished(std::size_t const idx) const
    {
        if (!thread_pools[idx]->wait_for(_1ms))
            return false;

        return true;
    }

    void wait() { sync(); }

    std::size_t first_ready_idx()
    {
        // round robin from the last pool taken, polling until one is idle
        while (true)
        {
            for (; pool_idx < n_pools; ++pool_idx)
                if (thread_pools[pool_idx]->wait_for(_1ms))
                    return (++pool_idx) - 1;
            pool_idx = 0;
        }
    }

    // round robin from the last pool taken, the first with a thread free (fewer unfinished tasks
    //  than threads), between() until one is
    std::size_t first_free_idx(auto const& between)
    {
        pool_idx %= n_pools; // first_ready_idx leaves it at n_pools
        while (true)
        {
            for (std::size_t k = 0; k < n_pools; ++k, pool_idx = (pool_idx + 1) % n_pools)
                if (thread_pools[pool_idx]->get_tasks_total() < threads_per_pool)
                    return std::exchange(pool_idx, (pool_idx + 1) % n_pools);
            between();
        }
    }
    std::size_t first_free_idx() { return first_free_idx(Yield{}); }

    auto& operator()() { return thread_pools[first_ready_idx()]; }

    std::vector<std::mutex> mutices;
    std::vector<std::shared_ptr<Pool>> thread_pools;
    std::shared_ptr<Pool> sibling_pool; // none: sibling tasks run on the caller
    std::size_t sibling_threads_ = 0;

private:
    MKN_KUL_FN_SIG_RET static bool& in_task_()
    {
        thread_local bool in = false;
        return in;
    }

    // this thread's patch_exec / tile_exec calls under way: InDispatch while one runs
    MKN_KUL_FN_SIG_RET static std::size_t& dispatch_depth_()
    {
        thread_local std::size_t depth = 0;
        return depth;
    }
    struct InDispatch
    {
        InDispatch() { ++dispatch_depth_(); }
        ~InDispatch() { --dispatch_depth_(); }
        InDispatch(InDispatch const&)            = delete;
        InDispatch& operator=(InDispatch const&) = delete;
    };

    // in_task() while it lives: set around each task, nested ones keep the outer's
    struct InTask
    {
        bool const was = in_task_();
        InTask() { in_task_() = true; }
        ~InTask() { in_task_() = was; }
        InTask(InTask const&)            = delete;
        InTask& operator=(InTask const&) = delete;
    };

    // a dispatch order is each of the n patches once
    static void check_order_(std::span<std::size_t const> const order, std::size_t const n)
    {
        if (order.size() != n)
            throw std::runtime_error("ThreadPool::patch_exec: an order not of n_patches");
        std::vector<char> seen(n, 0);
        for (auto const i : order)
            if (i >= n or std::exchange(seen[i], 1))
                throw std::runtime_error("ThreadPool::patch_exec: an order not each patch once");
    }

    // n threads, thread t on cpus[first * n + t] as it starts (cpus empty or -1: unpinned, on the
    //  CPUs the calling thread had before configure first pinned it). Throws if one could not be
    template<typename P = Pool>
    std::shared_ptr<Pool> make_pool_(std::size_t const n, std::vector<int> const& cpus,
                                     std::size_t const first)
    {
        if constexpr (synchronous)
            return std::make_shared<P>(n);
        else
        {
            // where configure pinned the caller, else they would start on its CPU
            auto const unpinned = main_pinned_ ? unpinned_ : std::vector<int>{};
            std::vector<std::vector<int>> mine;
            if (!cpus.empty())
                for (std::size_t t = 0; t < n; ++t)
                    if (auto const cpu = cpus[first * n + t]; cpu >= 0)
                        mine.push_back({cpu});
                    else
                        mine.push_back(unpinned);
            else if (main_pinned_)
                mine.assign(n, unpinned);
            if (mine.empty())
                return std::make_shared<P>(n);

            struct Started
            {
                explicit Started(std::size_t const n)
                    : left{static_cast<std::ptrdiff_t>(n)}
                {
                }
                std::latch left;
                std::atomic<bool> failed{false};
            };
            auto const started = std::make_shared<Started>(n);
            auto pool
                = std::make_shared<P>(n, [mine = std::move(mine), started](std::size_t const t) {
                      if (!cpus::pin(mine[t]))
                          started->failed = true;
                      started->left.count_down();
                  });
            started->left.wait();
            if (started->failed)
                throw std::runtime_error("ThreadPool: a thread not pinned");
            return pool;
        }
    }

    bool main_pinned_ = false;    // configure has pinned the calling thread
    std::vector<int> unpinned_{}; // its CPUs before

    // per View type, not per call site: calls don't nest, each empties its slots before
    //  returning (n: a slot a thread, patch_exec, or a pool, tile_exec)
    template<typename View>
    auto& view_slots_(std::size_t const n)
    {
        static std::vector<std::optional<View>> slots;
        if (slots.size() != n) // reconfigured, or the other call's count: the slots are empty
            slots.resize(n);
        return slots;
    }
    // patch_exec's slots in use: none on entry (set there, cleared by the task that used it)
    std::vector<std::atomic<bool>>& slots_used_(std::size_t const n)
    {
        if (slots_used.size() != n)
            slots_used = std::vector<std::atomic<bool>>(n);
        for (auto& used : slots_used)
            used.store(false, std::memory_order_relaxed);
        return slots_used;
    }
    // a patch_exec task's slot freed as it ends, by return or exception
    struct SlotRelease
    {
        std::atomic<bool>* flag;
        ~SlotRelease() { flag->store(false, std::memory_order_release); }
    };
    std::vector<std::atomic<bool>> slots_used;

    // fan_out_run's on the pools: the state its helpers share (they may start after it returns)
    struct FanOut
    {
        FanOutTask task;
        std::size_t n;
        std::atomic<std::size_t> next{0}, done{0};
        std::mutex error_mutex{};
        std::exception_ptr error = nullptr;

        // claims and runs indices until none is left
        void work()
        {
            for (std::size_t t; (t = next.fetch_add(1, std::memory_order_relaxed)) < n;)
            {
                try
                {
                    task(t);
                }
                catch (...)
                {
                    std::scoped_lock lock{error_mutex};
                    if (!error)
                        error = std::current_exception();
                }
                if (done.fetch_add(1, std::memory_order_acq_rel) + 1 == n)
                    done.notify_all();
            }
        }
    };

    void fan_out_(std::size_t const n, FanOutTask const task)
    {
        auto const state = std::make_shared<FanOut>(task, n);
        // a helper per thread but this one's share, none past n - 1
        auto const helpers = std::min(n - 1, n_pools * threads_per_pool);
        for (std::size_t h = 0; h < helpers; ++h)
            get_pool(h % thread_pools.size()).detach_task([state] {
                InTask const in{};
                state->work();
            });
        {
            InTask const in{}; // a nested fan_out in task: in order here, as on a helper
            state->work();
        }
        for (auto d = state->done.load(std::memory_order_acquire); d < n;
             d      = state->done.load(std::memory_order_acquire))
            state->done.wait(d, std::memory_order_acquire);
        if (state->error)
            std::rethrow_exception(state->error);
    }

    void join_()
    {
        for (auto& p : thread_pools)
            p->wait();
    }

    void rethrow_()
    {
        if (auto error = std::exchange(error_, nullptr))
            std::rethrow_exception(error);
    }

    // another exception leaves instead: the next runs start clean
    void drop_error_()
    {
        std::scoped_lock lock{error_mutex_};
        error_ = nullptr;
    }

    std::size_t pool_idx = 0;
    std::mutex error_mutex_;
    std::recursive_mutex dispatch_mutex_;
    std::exception_ptr error_ = nullptr;
};


} // namespace damn::core


#endif /* DAMN_CORE_UTILITIES_MPI_H */
