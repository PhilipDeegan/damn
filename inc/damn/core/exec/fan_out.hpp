#ifndef DAMN_CORE_EXEC_FAN_OUT_HPP
#define DAMN_CORE_EXEC_FAN_OUT_HPP

// fan_out(n, fn): fn(k) for k < n as tasks of the Executor group a process installed, the thread
// driving it doing other work meanwhile, else in order here: loops over patches or pieces that
// call sites write once. doc/core/exec/executor.md

#include "damn/core/exec/executor.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <type_traits>
#include <utility>

namespace damn::core
{
// where fan_out sends its tasks: none, in order on the calling thread
struct FanOutTo
{
    Executor* executor = nullptr;
    std::size_t group  = 0;
    // the most tasks a fan_out makes (runs of consecutive k), 0: a task each; a few per worker
    //  keep a task's work above what handing it out costs
    std::size_t tasks = 0;
    // if set, every task's run time added to it (nanoseconds): the workers' share of a phase
    std::atomic<std::uint64_t>* busy_ns = nullptr;
};

// the process's: set by the executor's owner, unset before the executor goes
MKN_KUL_FN_SIG_RET FanOutTo& fan_out_to();

// fn(k) for every k < n, then returns: as tasks of fan_out_to()'s group (each a run of
//  consecutive k, at most FanOutTo::tasks of them) when this thread drives its executor and
//  n > 1 (a task's own fan_out: in order), meanwhile() on this thread while they run; else
//  meanwhile() first, then fn(k) in order. fn's exceptions rethrown after the rest
void fan_out(std::size_t n, auto&& fn, auto&& meanwhile);
void fan_out(std::size_t n, auto&& fn);

} // namespace damn::core


namespace damn::core
{
inline FanOutTo& fan_out_to()
{
    static FanOutTo to;
    return to;
}

void fan_out(std::size_t const n, auto&& fn, auto&& meanwhile)
{
    auto const to = fan_out_to();
    if (!to.executor or n < 2 or !to.executor->drives())
    {
        meanwhile();
        for (std::size_t k = 0; k < n; ++k)
            fn(k);
        return;
    }
    auto const tasks = to.tasks ? std::min(n, to.tasks) : n;
    // what the tasks share, in this frame (waited for below): each task captures it and its
    //  number only, 16 bytes, which std::function keeps without allocating
    using Fn = std::remove_reference_t<decltype(fn)>;
    struct Shared
    {
        Fn* op;
        std::size_t n, tasks;
        std::atomic<std::uint64_t>* busy;
    };
    Shared const shared{&fn, n, tasks, to.busy_ns};
    TaskGraph graph;
    graph.reserve(tasks);
    for (std::size_t t = 0; t < tasks; ++t)
        graph.add(
            [s = &shared, t] {
                auto const t0 = s->busy ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
                for (auto k = s->n * t / s->tasks; k < s->n * (t + 1) / s->tasks; ++k)
                    (*s->op)(k);
                if (s->busy)
                    s->busy->fetch_add(static_cast<std::uint64_t>(
                                           std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now() - t0)
                                               .count()),
                                       std::memory_order_relaxed);
            },
            {.group = to.group});
    auto const run           = to.executor->submit(std::move(graph));
    std::exception_ptr error = nullptr;
    try
    {
        meanwhile();
    }
    catch (...)
    {
        error = std::current_exception();
    }
    to.executor->wait(run); // the tasks reference this frame: waited for whatever meanwhile did
    if (error)
        std::rethrow_exception(error);
}

void fan_out(std::size_t const n, auto&& fn)
{
    fan_out(n, fn, [] {});
}

} // namespace damn::core

#endif // DAMN_CORE_EXEC_FAN_OUT_HPP
