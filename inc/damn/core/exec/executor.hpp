#ifndef DAMN_CORE_EXEC_EXECUTOR_HPP
#define DAMN_CORE_EXEC_EXECUTOR_HPP

// Executor: task graphs run by worker groups (kinds of threads: their own queues, an OS nice each)
// while the calling thread drives them (wait, progress): it runs the tasks only it may (main:
// MPI under Threads::funneled) and polls (a poll re-run until done), and blocks between polls
// instead of spinning. A group without threads runs its tasks on the calling thread, in priority
// order: the synchronous reference. Among tasks of a priority, a group's threads take the most
// costly first, another group's threads (also) the least: back to their own work soon.
// doc/core/exec/executor.md

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <compare>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace damn::core
{
// who runs a task: a worker group, the calling thread, or the calling thread as a poll (re-run
//  until it returns true)
enum class Runs : std::uint8_t { group, main, poll };

struct TaskSpec
{
    int priority      = 0; // lower first
    std::size_t group = 0; // Runs::group: the Executor's group
    Runs runs         = Runs::group;
    // estimated, any unit (one a graph): among a priority's tasks its group's threads take the
    //  most costly first (the tail short), another group's threads the least (WorkerGroup::also)
    double cost = 0;
};

class TaskGraph
{
public:
    using Id = std::size_t;

    Id add(std::function<void()> fn, TaskSpec spec = {});
    void reserve(std::size_t const n) { tasks_.reserve(n); }
    // on the calling thread, until poll() returns true
    Id add_poll(std::function<bool()> poll, int priority = 0);
    // task once dep is done
    void after(Id task, Id dep);

    MKN_KUL_FN_SIG_RET std::size_t size() const { return tasks_.size(); }

private:
    friend class Executor;

    struct Task
    {
        std::function<void()> fn{};
        std::function<bool()> poll{};
        TaskSpec spec{};
        std::size_t deps = 0;
        std::vector<Id> next{};
    };
    std::vector<Task> tasks_{};
};

struct WorkerGroup
{
    std::size_t threads = 1; // 0: its tasks on the calling thread
    int nice            = 0; // added to its threads' OS niceness (Linux): above 0 yields the cores
    // other groups whose tasks its threads take when its own queue is empty, in this order: the
    //  least costly of their most urgent priority, if at most also_cost
    std::vector<std::size_t> also{};
    double also_cost = std::numeric_limits<double>::infinity();
};

class Executor
{
    struct RunState;

public:
    // a submitted graph's run
    class Run
    {
    public:
        MKN_KUL_FN_SIG_RET bool done(TaskGraph::Id task) const;
        MKN_KUL_FN_SIG_RET bool finished() const;

    private:
        friend class Executor;
        std::shared_ptr<RunState> state_{};
    };

    explicit Executor(std::vector<WorkerGroup> groups);
    Executor(Executor const&)            = delete;
    Executor& operator=(Executor const&) = delete;
    // the tasks running end, the rest dropped
    ~Executor();

    // its tasks queued as their dependencies are done (the graph's are)
    MKN_KUL_FN_SIG_RET Run submit(TaskGraph graph);
    // the calling thread drives the runs until these tasks of run are done (the others go on);
    //  rethrows a task's exception once the run's running tasks ended
    void wait(Run const& run, std::span<TaskGraph::Id const> tasks);
    void wait(Run const& run); // all of it
    // the calling thread drives the runs once: the pending polls once each, then the main tasks
    //  ready, no waiting
    void progress();

    // whether this thread is the one driving it (wait, progress: the constructing thread)
    MKN_KUL_FN_SIG_RET bool drives() const { return std::this_thread::get_id() == caller_; }

    // between polls with nothing else to do, the calling thread blocks up to this
    std::chrono::microseconds poll_interval{100};

private:
    struct Item
    {
        int priority;
        double cost;
        std::uint64_t seq; // ties: submission order
        std::shared_ptr<RunState> run;
        TaskGraph::Id task;
    };
    // the first: the lowest priority, the most costly of it, the first submitted
    struct ItemOrder
    {
        bool operator()(Item const& a, Item const& b) const
        {
            return std::tuple{a.priority, -a.cost, a.seq} < std::tuple{b.priority, -b.cost, b.seq};
        }
    };
    using Queue = std::set<Item, ItemOrder>;
    // under m_: q's first item into item, removed; false if none
    static bool take_first_(Queue& q, Item& item);
    // under m_: the least costly item of q's most urgent priority into item, removed, if at most
    //  max_cost; false if none
    static bool take_cheapest_(Queue& q, double max_cost, Item& item);

    struct Group
    {
        WorkerGroup spec;
        Queue queue{};
        std::condition_variable cv{};
        // under m_: threads asleep on cv, and those of them told to wake: a task readied wakes one
        //  only if one sleeps untold (a notify a task, else every worker's futex a task)
        std::size_t idle = 0, waking = 0;
    };

    void work_(std::size_t g);
    // under m_: the next item of group g's threads (its queue, then those it also takes)
    bool take_(std::size_t g, Item& item);
    using RunPtr = std::shared_ptr<RunState>;
    // under m_: task's dependencies met: queued where it runs, a worker woken unless !wake (the
    //  caller wakes them, wake_ by count); true if the calling thread's (a main task or a poll)
    bool ready_(RunPtr const& run, TaskGraph::Id task, bool wake = true);
    // under m_: up to n of group g's sleeping threads told to wake, those not told yet: all at
    //  once (one futex call) when n covers them
    void wake_(Group& g, std::size_t n = 1);
    // task ran (or failed; ran: counted running): its successors nearer, the calling thread told
    //  if it waits for it, has work, or the run failed
    void finish_(RunPtr const& run, TaskGraph::Id task, std::exception_ptr error, bool ran = true);
    // one round of the calling thread's work: true if anything ran or completed
    bool drive_(std::unique_lock<std::mutex>& lock);
    // every pending poll once, by priority: true if any completed
    bool poll_round_(std::unique_lock<std::mutex>& lock);
    // the first main (or inline) task: true if one ran
    bool run_main_(std::unique_lock<std::mutex>& lock);
    // the workers told to stop and joined
    void stop_();
    // skip: its run failed when it was taken (it starts nothing more)
    void run_task_(RunPtr const& run, TaskGraph::Id task, bool skip);

    std::mutex m_{};
    std::condition_variable main_cv_{}; // a completion or a main task ready
    std::vector<std::unique_ptr<Group>> groups_{};
    Queue main_{};              // main tasks and inline groups' tasks
    std::vector<Item> polls_{}; // polls not done yet
    std::vector<std::thread> threads_{};
    std::uint64_t seq_ = 0;
    bool stopping_     = false;
    // under m_: per wait in progress (nested: innermost last), its tasks not done; a task's
    //  RunState::wanted names the wait it counts in
    std::vector<std::size_t> waits_{};
    std::thread::id caller_{};
};

struct Executor::RunState
{
    TaskGraph graph;
    std::vector<std::size_t> waiting{}; // per task, its dependencies not done
    // written under the executor's lock, read by Run's queries without it: a task seen done has
    //  its writes visible
    std::vector<std::atomic<std::uint8_t>> done{};
    std::atomic<std::size_t> n_done = 0;
    std::size_t running             = 0;
    // under m_: of those, the ones the calling thread is inside (a main task or a poll), suspended
    //  while a nested wait drives: a failed run's wait ends without them
    std::size_t on_caller = 0;
    // under m_: per task, the wait counting it (its depth in Executor::waits_, 0: none)
    std::vector<std::uint8_t> wanted{};
    std::exception_ptr error{};
};

} // namespace damn::core

namespace damn::core
{



inline TaskGraph::Id TaskGraph::add(std::function<void()> fn, TaskSpec const spec)
{
    if (spec.runs == Runs::poll)
        throw std::invalid_argument("damn::core::TaskGraph::add: a poll by add_poll");
    if (!(spec.cost >= 0) or spec.cost == std::numeric_limits<double>::infinity())
        throw std::invalid_argument("damn::core::TaskGraph::add: cost finite, 0 or above");
    tasks_.push_back({.fn = std::move(fn), .spec = spec});
    return tasks_.size() - 1;
}

inline TaskGraph::Id TaskGraph::add_poll(std::function<bool()> poll, int const priority)
{
    tasks_.push_back({.poll = std::move(poll), .spec = {.priority = priority, .runs = Runs::poll}});
    return tasks_.size() - 1;
}

inline void TaskGraph::after(Id const task, Id const dep)
{
    if (task >= tasks_.size() or dep >= tasks_.size() or task == dep)
        throw std::invalid_argument("damn::core::TaskGraph::after: no such tasks");
    tasks_[dep].next.push_back(task);
    ++tasks_[task].deps;
}

inline bool Executor::Run::done(TaskGraph::Id const task) const
{
    return state_->done.at(task).load(std::memory_order_acquire) != 0;
}

inline bool Executor::Run::finished() const
{
    return state_->n_done.load(std::memory_order_acquire) == state_->graph.size();
}

inline Executor::Executor(std::vector<WorkerGroup> groups)
    : caller_{std::this_thread::get_id()}
{
    for (auto& spec : groups)
        groups_.emplace_back(std::make_unique<Group>())->spec = std::move(spec);
    for (std::size_t g = 0; g < groups_.size(); ++g)
        for (auto const o : groups_[g]->spec.also)
            if (o >= groups_.size())
                throw std::invalid_argument("damn::core::Executor: no group " + std::to_string(o));
    try
    {
        for (std::size_t g = 0; g < groups_.size(); ++g)
            for (std::size_t t = 0; t < groups_[g]->spec.threads; ++t)
                threads_.emplace_back([this, g] { work_(g); });
    }
    catch (...) // a thread not made: those made joined (no destructor runs)
    {
        stop_();
        throw;
    }
}

inline Executor::~Executor()
{
    stop_();
}

inline void Executor::stop_()
{
    {
        std::scoped_lock lock{m_};
        stopping_ = true;
    }
    for (auto& g : groups_)
        g->cv.notify_all();
    for (auto& t : threads_)
        t.join();
}

inline auto Executor::submit(TaskGraph graph) -> Run
{
    for (auto const& task : graph.tasks_)
        if (task.spec.runs == Runs::group and task.spec.group >= groups_.size())
            throw std::invalid_argument("damn::core::Executor::submit: no group "
                                        + std::to_string(task.spec.group));
    Run run;
    run.state_        = std::make_shared<RunState>();
    auto& state       = *run.state_;
    state.graph       = std::move(graph);
    auto const& tasks = state.graph.tasks_;
    state.waiting.resize(tasks.size());
    state.done = std::vector<std::atomic<std::uint8_t>>(tasks.size());
    state.wanted.assign(tasks.size(), 0);
    for (std::size_t i = 0; i < tasks.size(); ++i)
        state.waiting[i] = tasks[i].deps;
    std::scoped_lock lock{m_};
    std::vector<std::size_t> queued(groups_.size(), 0); // per group, the tasks it may take
    for (std::size_t i = 0; i < tasks.size(); ++i)
        if (state.waiting[i] == 0 and !ready_(run.state_, i, /*wake=*/false)
            and tasks[i].spec.runs == Runs::group)
        {
            ++queued[tasks[i].spec.group];
            for (std::size_t g = 0; g < groups_.size(); ++g)
                if (std::ranges::find(groups_[g]->spec.also, tasks[i].spec.group)
                    != groups_[g]->spec.also.end())
                    ++queued[g];
        }
    for (std::size_t g = 0; g < groups_.size(); ++g)
        if (queued[g] > 0)
            wake_(*groups_[g], queued[g]);
    return run;
}

inline void Executor::wait(Run const& run, std::span<TaskGraph::Id const> const tasks)
{
    if (std::this_thread::get_id() != caller_)
        throw std::logic_error("damn::core::Executor::wait: on the thread that made it");
    auto& state = *run.state_;
    std::unique_lock lock{m_};
    if (waits_.size() >= 255)
        throw std::logic_error("damn::core::Executor::wait: nested too deep");
    waits_.push_back(0);
    auto const depth = static_cast<std::uint8_t>(waits_.size());
    for (auto const t : tasks)
        if (!state.done.at(t).load(std::memory_order_relaxed)) // under m_
        {
            // an outer wait's too: this one counts it, done before the outer one goes on
            if (auto& w = state.wanted[t]; w != depth)
            {
                if (w != 0)
                    --waits_[w - 1];
                w = depth;
                ++waits_.back();
            }
        }
    auto const done
        = [&] { return state.error ? state.running == state.on_caller : waits_.back() == 0; };
    while (!done())
        if (!drive_(lock))
        {
            if (!polls_.empty())
                main_cv_.wait_for(lock, poll_interval);
            else
                main_cv_.wait(lock);
        }
    if (state.error) // its tasks not done (skipped later) count in no later wait
        for (auto const t : tasks)
            if (state.wanted[t] == depth)
                state.wanted[t] = 0;
    waits_.pop_back();
    if (state.error)
        std::rethrow_exception(state.error);
}

inline void Executor::wait(Run const& run)
{
    std::vector<TaskGraph::Id> all(run.state_->graph.size());
    for (std::size_t i = 0; i < all.size(); ++i)
        all[i] = i;
    wait(run, all);
}

inline void Executor::progress()
{
    if (std::this_thread::get_id() != caller_)
        throw std::logic_error("damn::core::Executor::progress: on the thread that made it");
    std::unique_lock lock{m_};
    poll_round_(lock);
    while (run_main_(lock))
    {
    }
}

inline bool Executor::drive_(std::unique_lock<std::mutex>& lock)
{
    bool const polled = poll_round_(lock);
    return run_main_(lock) or polled;
}

inline bool Executor::poll_round_(std::unique_lock<std::mutex>& lock)
{
    bool any = false;
    if (!polls_.empty()) // every poll once, outside the lock, by priority then submission
    {
        auto order = polls_;
        std::ranges::sort(order, [](Item const& a, Item const& b) {
            return std::tie(a.priority, a.seq) < std::tie(b.priority, b.seq);
        });
        for (auto const& p : order)
        {
            // out of polls_ only while it runs: a nested wait in it drives the others, not it
            auto const it = std::ranges::find(polls_, p.seq, &Item::seq);
            if (it == polls_.end()) // done in a nested round
                continue;
            polls_.erase(it);
            if (p.run->error) // a failed run polls nothing more
            {
                --p.run->running;
                any = true;
                continue;
            }
            ++p.run->on_caller;
            lock.unlock();
            bool ok                = false;
            std::exception_ptr err = nullptr;
            try
            {
                ok = p.run->graph.tasks_[p.task].poll();
            }
            catch (...)
            {
                err = std::current_exception();
            }
            lock.lock();
            --p.run->on_caller;
            if (ok or err)
            {
                lock.unlock();
                finish_(p.run, p.task, err);
                lock.lock();
                any = true;
            }
            else
                polls_.push_back(p);
        }
    }
    return any;
}

inline bool Executor::run_main_(std::unique_lock<std::mutex>& lock)
{
    Item item{};
    if (!take_first_(main_, item))
        return false;
    ++item.run->running;
    ++item.run->on_caller;
    bool const skip = static_cast<bool>(item.run->error);
    lock.unlock();
    run_task_(item.run, item.task, skip);
    lock.lock();
    --item.run->on_caller;
    return true;
}

inline void Executor::run_task_(RunPtr const& run, TaskGraph::Id const task, bool const skip)
{
    std::exception_ptr err = nullptr;
    if (!skip)
        try
        {
            run->graph.tasks_[task].fn();
        }
        catch (...)
        {
            err = std::current_exception();
        }
    finish_(run, task, err);
}

inline void Executor::finish_(RunPtr const& run, TaskGraph::Id const task, std::exception_ptr error,
                              bool const ran)
{
    bool tell = false;
    {
        std::scoped_lock lock{m_};
        if (ran)
            --run->running;
        if (error and !run->error)
            run->error = error;
        run->done[task].store(1, std::memory_order_release);
        run->n_done.fetch_add(1, std::memory_order_release);
        if (auto& w = run->wanted[task]; w != 0)
        {
            tell = --waits_[w - 1] == 0;
            w    = 0;
        }
        for (auto const n : run->graph.tasks_[task].next)
            if (--run->waiting[n] == 0)
                tell = ready_(run, n) or tell;
        tell = tell or static_cast<bool>(run->error);
    }
    if (tell)
        main_cv_.notify_all();
}

inline bool Executor::ready_(RunPtr const& run, TaskGraph::Id const task, bool const wake)
{
    auto const& spec = run->graph.tasks_[task].spec;
    Item const item{spec.priority, spec.cost, seq_++, run, task};
    if (spec.runs == Runs::poll)
    {
        ++run->running; // until it returns true
        polls_.push_back(item);
        return true;
    }
    if (spec.runs == Runs::main or groups_[spec.group]->spec.threads == 0)
    {
        main_.insert(item);
        return true;
    }
    groups_[spec.group]->queue.insert(item);
    if (wake)
    {
        wake_(*groups_[spec.group]);
        for (auto const& g : groups_) // idle threads of groups that also take it
            for (auto const o : g->spec.also)
                if (o == spec.group)
                    wake_(*g);
    }
    return false;
}

inline void Executor::wake_(Group& g, std::size_t const n)
{
    auto const untold = g.idle > g.waking ? g.idle - g.waking : 0;
    if (untold == 0 or n == 0)
        return;
    if (n >= untold)
    {
        g.waking = g.idle;
        g.cv.notify_all();
        return;
    }
    g.waking += n;
    for (std::size_t i = 0; i < n; ++i)
        g.cv.notify_one();
}

inline bool Executor::take_first_(Queue& q, Item& item)
{
    if (q.empty())
        return false;
    item = q.extract(q.begin()).value();
    return true;
}

inline bool Executor::take_cheapest_(Queue& q, double const max_cost, Item& item)
{
    if (q.empty())
        return false;
    auto const p = q.begin()->priority;
    // past the most urgent priority's last (least costly) item
    auto const end  = p == std::numeric_limits<int>::max()
                          ? q.end()
                          : q.lower_bound(Item{.priority = p + 1,
                                               .cost     = std::numeric_limits<double>::infinity(),
                                               .seq      = 0,
                                               .run      = nullptr,
                                               .task     = 0});
    auto const last = std::prev(end);
    if (last->cost > max_cost)
        return false;
    // of that cost, the first submitted
    auto const it = q.lower_bound(
        Item{.priority = p, .cost = last->cost, .seq = 0, .run = nullptr, .task = 0});
    item = q.extract(it).value();
    return true;
}

inline bool Executor::take_(std::size_t const g, Item& item)
{
    if (take_first_(groups_[g]->queue, item))
        return true;
    for (auto const o : groups_[g]->spec.also)
        if (take_cheapest_(groups_[o]->queue, groups_[g]->spec.also_cost, item))
            return true;
    return false;
}

inline void Executor::work_(std::size_t const g)
{
#if defined(__linux__)
    if (auto const nice = groups_[g]->spec.nice; nice != 0) // this thread only (Linux: a task)
    {
        auto const tid = static_cast<id_t>(syscall(SYS_gettid));
        errno          = 0; // getpriority's -1 is a value too
        if (int const now = getpriority(PRIO_PROCESS, tid); errno == 0)
            setpriority(PRIO_PROCESS, tid, now + nice);
    }
#endif
    auto& group = *groups_[g];
    std::unique_lock lock{m_};
    while (true)
    {
        Item item{};
        while (!stopping_ and !take_(g, item))
        {
            ++group.idle;
            group.cv.wait(lock);
            --group.idle;
            if (group.waking > 0) // told, or woken anyway: one fewer to tell
                --group.waking;
        }
        if (!item.run) // stopped, nothing taken
            return;
        ++item.run->running;
        bool const skip = static_cast<bool>(item.run->error);
        lock.unlock();
        run_task_(item.run, item.task, skip);
        lock.lock();
    }
}

} // namespace damn::core

#endif // DAMN_CORE_EXEC_EXECUTOR_HPP
