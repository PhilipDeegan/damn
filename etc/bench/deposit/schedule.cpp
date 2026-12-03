// scheduling a deposit on threads, no physics: a cell's particles each add 1 to the stencil's
//  nodes around their cell (interp 1: +-1, interp 2 and 3: +-2), particle by particle, cell by
//  cell, the whole deposit repeated for steps; a separate load and store each (relaxed atomics: a
//  race loses adds instead of being undefined), so the nodes end exact (steps x particles a cell x
//  the cells covering them) only if no two threads wrote one node at once. Patches are rows of
//  cells, each its own nodes (a patch's slice, its ghosts in it); nodes 8 B, as doubles. One patch:
//  - phases: items in 2 colours, a colour at a time, a barrier between
//  - graph: items (each at least lo + hi cells) with a remainder of lo + hi cells between
//    neighbours; a remainder runs when its two items are done, on the thread finishing the second;
//    a thread with nothing to run takes the next item. No barrier
//  - graph, line safe remainders (8 + lo + hi - 1 cells: no cache line shared, any alignment)
//  Particles a cell: its neighbour's +-5 %, drifting along a patch (a patch starts at the mean
//  +-25 %), within half to double the mean; items weighed by their particles.
//  A level of patches, sizes about the same or a few large among many small:
//  - a thread a patch, the largest first
//  - the same, patches larger than a thread's share split as the graph above
//  - pools x threads a pool (as damn's ThreadPool): a pool a patch at a time, most particles first,
//    the patch split over the pool's threads as the graph above
//  - a patch at a time, each split in phases over every thread
//  Threads are pinned, worker t to physical core t (no SMT siblings: heavy compute); the calling
//  thread is worker 0, n - 1 threads spawned.
//  Handover: per patch work on one group of threads then the level's shared graph on the same
//  group or a second, idle threads spinning or descheduled (atomic wait, condition variable)
//  build: g++ -std=c++20 -O3 -march=native schedule.cpp -o schedule
//    with phlop scopes, from damn's root (tpp/phlop cloned by mkn), the same line with
//    -Itpp/phlop/inc and tpp/phlop/src/phlop/timing/scope_timer.cpp added
//    SCHEDULE_SCOPES=dir ./schedule --case ...; python3 -m phlop.timing.scope_timer times
//    dir/<case>.txt
//  run:   ./schedule.py [--runs, default 10] [--match text] [schedule's arguments]: each case
//         alone in its own process (a warm up, then one timed run), runs times, the mean, spread
//         and speed up over its context's serial case
//         ./schedule [steps, default 100] [particles a cell, default 100] [threads, default the
//         physical cores]
//                    [a cell's particles against its neighbour's, default .05: +-5 %]
//                    [--list: the cases] [--case "context: case": that one only, else all]
//                    [--test: the graph exact, a race caught: the check works]
//         prints a line a case: context, case, value, unit, exact or RACE (tab separated)
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

// phlop scopes (damn's dependency, cloned to tpp/phlop): build with the timer to record, per case,
//  each thread's items, remainders, and time idle or at barriers
#if __has_include("phlop/timing/para_scope_timer.hpp")
#include "phlop/timing/para_scope_timer.hpp"
#define SCHEDULE_SCOPE(key) PHLOP_SCOPE_TIMER(key)
inline constexpr bool have_phlop = true;
#else
#define SCHEDULE_SCOPE(key)
inline constexpr bool have_phlop = false;
#endif

// SCHEDULE_SCOPES=<directory>: a scope timer file a case there, see Printer
inline char const* const scopes_dir = std::getenv("SCHEDULE_SCOPES");
inline bool const scoped            = have_phlop and scopes_dir;

// drop what the timer holds and start again: a case's file holds its own runs only
void scopes_restart()
{
#if __has_include("phlop/timing/para_scope_timer.hpp")
    if (!scoped)
        return;
    auto& timer = phlop::para::scope_timer();
    if (timer.active)
        timer.shutdown(false);
    timer.init();
#endif
}

// write the case's scopes to dir/name (no spaces) .txt
void scopes_write([[maybe_unused]] std::string name)
{
#if __has_include("phlop/timing/para_scope_timer.hpp")
    if (!scoped)
        return;
    std::string file; // runs of anything else one _, "+-" pm
    for (std::size_t i = 0; i < name.size(); ++i)
        if (name.compare(i, 2, "+-") == 0)
            file += "pm", ++i;
        else if (std::isalnum(static_cast<unsigned char>(name[i])))
            file += name[i];
        else if (!file.empty() and file.back() != '_')
            file += '_';
    while (!file.empty() and file.back() == '_')
        file.pop_back();
    name = file;
    phlop::para::scope_timer().file_name(std::string{scopes_dir} + "/" + name + ".txt").shutdown();
#endif
}

struct Stencil
{
    int order, lo, hi;
    int width() const { return lo + hi + 1; }
    int reach() const { return lo + hi; }
};
inline constexpr Stencil stencils[] = {{1, 1, 1}, {2, 2, 2}}; // interp 1: +-1, 2 and 3: +-2

// values a cache line: the nodes are 8 B, as doubles
inline constexpr int line_values = 64 / sizeof(std::int64_t);
// cells between concurrent items for their writes to share no cache line, any alignment
int line_safe(Stencil const& s)
{
    return line_values + s.reach() - 1;
}

std::string name_of(Stencil const& s)
{
    return s.order == 1 ? "interp 1 (+-1)" : "interp 2, 3 (+-2)";
}

// a deposit: steps times over the cells, each cell's particles adding their stencil one after
//  another
struct Work
{
    int steps;
};

// a patch's particles a cell
using Load_t = std::vector<int>;

struct Row // n cells, node j of cell i at i + j (j < width), cell i's particles ppc[i]
{
    int n;
    Stencil s;
    Load_t const* ppc;
    std::vector<std::int64_t> nodes = std::vector<std::int64_t>(n + s.width(), 0);

    // particle by particle, cell by cell, steps times: a cell i particle adds 1 to nodes i - lo ..
    //  i + hi (stored from i)
    // one copy for every caller: inlined, its loop compiles differently per call site and the
    //  cases compare code generation, not scheduling
    [[gnu::noinline]] void cells(int const first, int const count, Work const w)
    {
        for (int step = 0; step < w.steps; ++step)
            for (int i = first; i < first + count; ++i)
                for (int p = 0; p < (*ppc)[i]; ++p)
                    for (int j = 0; j < s.width(); ++j)
                    {
                        std::atomic_ref<std::int64_t> node{nodes[i + j]};
                        node.store(node.load(std::memory_order_relaxed) + 1,
                                   std::memory_order_relaxed);
                    }
    }
    bool exact(Work const w) const
    {
        for (int v = 0; v < int(nodes.size()); ++v)
        {
            std::int64_t covering = 0; // particles whose stencil covers node v
            for (int i = std::max(0, v - s.width() + 1); i <= std::min(n - 1, v); ++i)
                covering += (*ppc)[i];
            if (nodes[v] != w.steps * covering)
                return false;
        }
        return true;
    }
};

// a logical CPU a physical core (the first of its SMT siblings this process may run on), in
//  core order: heavy compute uses physical cores only
std::vector<int> const& physical_cpus()
{
    static std::vector<int> const cpus = [] {
        std::vector<int> v;
#if defined(__linux__)
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        bool const masked = sched_getaffinity(0, sizeof allowed, &allowed) == 0;
        std::set<std::string> cores;
        for (int c = 0; c < CPU_SETSIZE; ++c)
        {
            std::ifstream f{"/sys/devices/system/cpu/cpu" + std::to_string(c)
                            + "/topology/thread_siblings_list"};
            if (!f)
                break;
            std::string siblings;
            std::getline(f, siblings);
            if ((!masked or CPU_ISSET(c, &allowed)) and cores.insert(siblings).second)
                v.push_back(c);
        }
#endif
        if (v.empty()) // no topology: every CPU
            for (unsigned c = 0; c < std::max(1u, std::thread::hardware_concurrency()); ++c)
                v.push_back(int(c));
        return v;
    }();
    return cpus;
}

// the calling thread onto physical core t (modulo the cores)
void pin([[maybe_unused]] int const t)
{
#if defined(__linux__)
    int const cpu = physical_cpus()[t % physical_cpus().size()];
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (int const e = pthread_setaffinity_np(pthread_self(), sizeof set, &set); e != 0)
        std::fprintf(stderr, "worker %d not pinned to CPU %d: %s\n", t, cpu, std::strerror(e));
#endif
}

// the workers: the calling thread (worker 0) and a thread a further physical core, started once at
//  static initialization, pinned, waiting at a condition variable between runs: no case starts
//  threads
struct Workers
{
    std::mutex m;
    std::condition_variable cv, cv_done;
    std::uint64_t gen = 0;
    int active = 0, remaining = 0;
    bool stop                           = false;
    std::function<void(int)> const* job = nullptr;
    std::vector<std::thread> ts;

    explicit Workers(int const n)
    {
        pin(0);
        for (int t = 1; t < n; ++t)
            ts.emplace_back([this, t] {
                pin(t);
                std::uint64_t seen = 0;
                while (true)
                {
                    std::function<void(int)> const* j = nullptr;
                    {
                        std::unique_lock<std::mutex> lock{m};
                        cv.wait(lock, [&] { return stop or gen != seen; });
                        if (stop)
                            return;
                        seen = gen;
                        if (t >= active)
                            continue;
                        j = job;
                    }
                    (*j)(t);
                    std::lock_guard<std::mutex> lock{m};
                    if (--remaining == 0)
                        cv_done.notify_one();
                }
            });
    }
    ~Workers()
    {
        {
            std::lock_guard<std::mutex> lock{m};
            stop = true;
        }
        cv.notify_all();
        for (auto& t : ts)
            t.join();
    }
    int size() const { return int(ts.size()) + 1; }

    // work(t) on workers 0 .. threads - 1, the calling thread work(0), returns once all have
    void operator()(int const threads, std::function<void(int)> const& work)
    {
        {
            std::lock_guard<std::mutex> lock{m};
            job       = &work;
            active    = threads;
            remaining = threads - 1;
            ++gen;
        }
        cv.notify_all();
        work(0);
        std::unique_lock<std::mutex> lock{m};
        cv_done.wait(lock, [&] { return remaining == 0; });
    }
};
inline Workers workers{int(physical_cpus().size())};

// threads workers released together: the time from their release (taken by whichever completes
//  the barrier) to the last one's end
double run_threads(int const threads, std::function<void(int)> const& work)
{
    using Clock_t = std::chrono::steady_clock;
    Clock_t::time_point start_time;
    std::barrier start{threads, [&]() noexcept { start_time = Clock_t::now(); }};
    std::vector<Clock_t::time_point> ends(threads);
    {
        // the calling thread's root: phlop's para timer keeps a stack a thread, so the other
        //  workers' scopes are their own roots
        SCHEDULE_SCOPE("run");
        workers(threads, [&](int const t) {
            start.arrive_and_wait();
            work(t);
            ends[t] = Clock_t::now();
        });
    }
    return std::chrono::duration<double>(*std::max_element(ends.begin(), ends.end()) - start_time)
        .count();
}
double run_threads(int const threads, std::function<void()> const& work)
{
    return run_threads(threads, [&](int) { work(); });
}

struct Range
{
    int patch, first, count;
};

// a patch's cells in k items of near equal particles (each cut where the particles before the
//  middle of its gap reach the item's share), gap cells between neighbours: false if an item would
//  be shorter than min_item
bool split(int const patch, Load_t const& load, int const k, int const gap, int const min_item,
           std::vector<Range>& items, std::vector<Range>& gaps)
{
    int const n = int(load.size()), shortest = std::max(1, min_item);
    if (k < 1 or n - (k - 1) * gap < k * shortest)
        return false;
    std::vector<long> before(n + 1, 0);
    for (int i = 0; i < n; ++i) // in long: a patch's particles may pass int
        before[i + 1] = before[i] + load[i];
    int at = 0;
    for (int i = 0; i < k; ++i)
    {
        int end = n;
        if (i + 1 < k)
        {
            long const share = before[n] * (i + 1) / k;
            int const cut
                = int(std::lower_bound(before.begin(), before.end(), share) - before.begin());
            end = std::min(std::max(cut - gap / 2, at + shortest),
                           n - (k - 1 - i) * (gap + shortest));
        }
        if (end - at < shortest)
            return false;
        items.push_back({patch, at, end - at}), at = end;
        if (i + 1 < k)
            gaps.push_back({patch, at, gap}), at += gap;
    }
    return true;
}

// tasks: items, each with the remainders (gaps) beside it, gaps waiting on their two items. A
//  thread finishing an item runs a remainder it released, else takes the next ready task
struct Graph
{
    std::vector<Range> items, gaps;
    std::vector<int> left_gap, right_gap; // per item, -1: none
    std::vector<long> weight;             // per item: its particles

    double operator()(std::vector<Row>& rows, int const threads, Work const w) const;

    // patch p's cells in k items, gap cells between them, or whole if it does not split
    void add(int const p, Load_t const& load, int const k, int const gap, int const min_item)
    {
        int const n   = int(load.size());
        auto const i0 = int(items.size()), g0 = int(gaps.size());
        if (k < 2 or !split(p, load, k, gap, min_item, items, gaps))
        {
            items.resize(i0), gaps.resize(g0);
            items.push_back({p, 0, n});
            left_gap.push_back(-1), right_gap.push_back(-1);
        }
        else
            for (int i = i0; i < int(items.size()); ++i)
            {
                left_gap.push_back(i > i0 ? g0 + (i - i0) - 1 : -1);
                right_gap.push_back(i + 1 < int(items.size()) ? g0 + (i - i0) : -1);
            }
        for (int i = i0; i < int(items.size()); ++i)
            weight.push_back(std::accumulate(load.begin() + items[i].first,
                                             load.begin() + items[i].first + items[i].count, 0L));
    }
};

// a graph's run: its threads each call worker() until every item and remainder is done. A thread
//  finishing an item runs a remainder it released, else takes the next ready task
struct GraphExec
{
    static constexpr int gap_id = 1 << 24;

    Graph const& g;
    std::vector<Row>& rows;
    Work const w;
    std::vector<std::atomic<int>> waiting = std::vector<std::atomic<int>>(g.gaps.size());
    std::vector<int> ready; // the largest items last: taken first
    std::mutex m;
    std::atomic<int> left = int(g.items.size() + g.gaps.size());

    GraphExec(Graph const& g_, std::vector<Row>& rows_, Work const w_)
        : g{g_}
        , rows{rows_}
        , w{w_}
        , ready(g.items.size())
    {
        for (auto& d : waiting)
            d = 2;
        std::iota(ready.begin(), ready.end(), 0);
        std::sort(ready.begin(), ready.end(),
                  [&](int a, int b) { return g.weight[a] < g.weight[b]; });
    }

    void run(Range const& r)
    {
        rows[r.patch].cells(r.first, r.count, w);
        left.fetch_sub(1, std::memory_order_acq_rel);
    }
    int take()
    {
        std::lock_guard<std::mutex> lock{m};
        if (ready.empty())
            return -1;
        int const task = ready.back();
        ready.pop_back();
        return task;
    }

    void worker()
    {
        while (true)
        {
            int task = take();
            if (task < 0)
            {
                SCHEDULE_SCOPE("idle");
                while (left.load(std::memory_order_acquire) > 0 and (task = take()) < 0)
                    std::this_thread::yield();
            }
            if (task < 0)
                return;
            if (task >= gap_id)
            {
                SCHEDULE_SCOPE("remainder_taken");
                run(g.gaps[task - gap_id]);
                continue;
            }
            {
                SCHEDULE_SCOPE("item");
                run(g.items[task]);
            }
            int here = -1;
            for (int const gap : {g.left_gap[task], g.right_gap[task]})
                if (gap >= 0 and waiting[gap].fetch_sub(1, std::memory_order_acq_rel) == 1)
                {
                    if (here < 0)
                        here = gap;
                    else
                    {
                        std::lock_guard<std::mutex> lock{m};
                        ready.push_back(gap_id + gap);
                    }
                }
            if (here >= 0)
            {
                SCHEDULE_SCOPE("remainder_last_finisher");
                run(g.gaps[here]);
            }
        }
    }
};

double Graph::operator()(std::vector<Row>& rows, int const threads, Work const w) const
{
    GraphExec exec{*this, rows, w};
    return run_threads(threads, [&] {
        SCHEDULE_SCOPE("thread");
        exec.worker();
    });
}

// n_pools pools of per_pool threads, as damn's ThreadPool: a pool's root thread takes the next
//  patch (most particles first), splits it in items of near equal particles, one a thread, with
//  remainders between, and works it with its threads, a barrier a patch (a pool works one patch
//  at a time)
double pools(std::vector<Row>& rows, std::vector<Load_t> const& loads, Stencil const& s,
             Work const w, int const n_pools, int const per_pool)
{
    std::vector<long> weight;
    for (auto const& l : loads)
        weight.push_back(std::accumulate(l.begin(), l.end(), 0L));
    std::vector<int> order(loads.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return weight[a] > weight[b]; });
    std::atomic<int> next{0};
    struct Pool
    {
        std::barrier<> start, end;
        std::optional<Graph> g;
        std::optional<GraphExec> exec;
        bool done = false;
        explicit Pool(int const t)
            : start{t}
            , end{t}
        {
        }
    };
    std::vector<std::unique_ptr<Pool>> ps;
    for (int p = 0; p < n_pools; ++p)
        ps.push_back(std::make_unique<Pool>(per_pool));
    return run_threads(n_pools * per_pool, [&](int const t) {
        auto& pool = *ps[t / per_pool];
        if (t % per_pool == 0) // the pool's root
        {
            SCHEDULE_SCOPE("pool");
            while (true)
            {
                int const i = next.fetch_add(1);
                if (i >= int(order.size()))
                {
                    pool.done = true;
                    pool.start.arrive_and_wait();
                    return;
                }
                int const p = order[i];
                pool.exec.reset(), pool.g.emplace();
                pool.g->add(p, loads[p], per_pool, s.reach(), s.reach());
                pool.exec.emplace(*pool.g, rows, w);
                pool.start.arrive_and_wait();
                {
                    SCHEDULE_SCOPE("patch");
                    pool.exec->worker();
                }
                pool.end.arrive_and_wait();
            }
        }
        SCHEDULE_SCOPE("pool_thread");
        while (true)
        {
            {
                SCHEDULE_SCOPE("waiting_for_patch");
                pool.start.arrive_and_wait();
            }
            if (pool.done)
                return;
            pool.exec->worker();
            pool.end.arrive_and_wait();
        }
    });
}

double phases(Row& row, int const threads, int const items_n, Work const w)
{
    // equal items, the first one the remainder too, the others after it
    int const len = row.n / items_n, rem = row.n % items_n;
    std::vector<std::vector<Range>> colour(2);
    for (int i = 0; i < items_n; ++i)
        colour[i % 2].push_back({0, i == 0 ? 0 : i * len + rem, i == 0 ? len + rem : len});
    std::barrier between{threads};
    std::atomic<int> next[2]{0, 0};
    return run_threads(threads, [&] {
        SCHEDULE_SCOPE("thread");
        for (int c = 0; c < 2; ++c)
        {
            for (int i; (i = next[c].fetch_add(1)) < int(colour[c].size());)
            {
                SCHEDULE_SCOPE("item");
                row.cells(colour[c][i].first, colour[c][i].count, w);
            }
            SCHEDULE_SCOPE("barrier");
            between.arrive_and_wait();
        }
    });
}

// a case's measurement: a value (ms, us), and whether every node ended exact
struct Metric
{
    std::string name; // empty: the case itself
    double value;
    char const* unit;
    bool exact = true;
};

// a named case, run alone in its own process by the driver (schedule.py): "context: case"
struct Case
{
    std::string context, name;
    std::function<std::vector<Metric>()> run;
    std::string full() const { return context + ": " + name; }
};

// fresh patches of these loads, run once untimed (the warm up, which must end exact), then once
//  timed: its time and whether every node ended exact
template<typename Run>
std::pair<double, bool> measure(std::vector<Load_t> const& loads, Stencil const& s, Work const w,
                                Run&& run)
{
    auto const fresh = [&] {
        std::vector<Row> rows;
        rows.reserve(loads.size());
        for (auto const& load : loads)
            rows.push_back(Row{int(load.size()), s, &load});
        return rows;
    };
    { // the warm up is the case's test: off the timed path, it must end exact or nothing is timed
        auto rows = fresh();
        run(rows);
        for (auto const& row : rows)
            if (!row.exact(w))
            {
                std::fprintf(stderr, "the warm up did not end exact: nothing timed\n");
                std::exit(1);
            }
    }
    scopes_restart();
    auto rows      = fresh();
    double const t = run(rows);
    bool exact     = true;
    for (auto const& row : rows)
        exact = exact and row.exact(w);
    return {t, exact};
}

double serial_time(std::vector<Row>& rows, Work const w)
{
    auto const t0 = std::chrono::steady_clock::now();
    for (auto& r : rows)
        r.cells(0, r.n, w);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// a timed case of these loads: its time in ms
template<typename Run>
void add(std::vector<Case>& cases, std::string const& context, std::string const& name,
         std::vector<Load_t> const* loads, Stencil const s, Work const w, Run run)
{
    cases.push_back({context, name, [=] {
                         auto const [t, exact] = measure(*loads, s, w, run);
                         return std::vector<Metric>{{"", t * 1e3, "ms", exact}};
                     }});
}

// one patch of each of these loads, split over 2 .. max_threads threads
void one_patch(std::vector<Case>& cases, Stencil const& s, Work const w, int const max_threads,
               std::vector<std::vector<Load_t>> const& patches)
{
    for (auto const& sizes : patches)
    {
        int const n        = int(sizes[0].size());
        auto const context = name_of(s) + ", one patch of " + std::to_string(n) + " cells";
        add(cases, context, "serial", &sizes, s, w,
            [w](std::vector<Row>& rows) { return serial_time(rows, w); });
        auto const graph = [&](std::string const& name, int const threads, int const items,
                               int const gap, int const min_item) {
            Graph g;
            g.add(0, sizes[0], items, gap, min_item);
            if (g.items.size() > 1)
                add(cases, context, name, &sizes, s, w,
                    [g, threads, w](std::vector<Row>& rows) { return g(rows, threads, w); });
        };
        for (int threads = 2; threads <= max_threads; threads *= 2)
        {
            auto const tag = std::to_string(threads) + " threads";
            if (n / (2 * threads) >= s.reach())
                add(cases, context, "phases, " + std::to_string(2 * threads) + " items, " + tag,
                    &sizes, s, w, [threads, w](std::vector<Row>& rows) {
                        return phases(rows[0], threads, 2 * threads, w);
                    });
            graph("graph, " + tag, threads, threads, s.reach(), s.reach());
            // items as long as the remainders: remainders running at once share no line either
            graph("graph, line safe remainders, " + tag, threads, threads, line_safe(s),
                  line_safe(s));
        }
    }
}

// a level of patches of these loads on threads
void level(std::vector<Case>& cases, Stencil const& s, Work const w, int const threads,
           std::string const& name, std::vector<Load_t> const* sizes)
{
    std::vector<long> loads;
    for (auto const& l : *sizes)
        loads.push_back(std::accumulate(l.begin(), l.end(), 0L));
    long const all     = std::accumulate(loads.begin(), loads.end(), 0L);
    long const share   = (all + threads - 1) / threads; // a thread's particles
    auto const context = name_of(s) + ", " + name;
    add(cases, context, "serial", sizes, s, w,
        [w](std::vector<Row>& rows) { return serial_time(rows, w); });
    auto const graph = [&](std::string const& case_name, bool const split_large, int const gap,
                           int const min_item) {
        Graph g;
        for (int p = 0; p < int(sizes->size()); ++p)
            g.add(p, (*sizes)[p],
                  split_large and loads[p] > share ? int(2 * ((loads[p] + share - 1) / share)) : 1,
                  gap, min_item);
        add(cases, context, case_name, sizes, s, w,
            [g, threads, w](std::vector<Row>& rows) { return g(rows, threads, w); });
    };
    graph("a thread a patch", false, 0, s.reach());
    graph("a thread a patch, large ones split", true, s.reach(), s.reach());
    graph("the same, line safe remainders", true, line_safe(s), line_safe(s));
    for (int per_pool = 1; per_pool <= threads; per_pool *= 2)
        add(cases, context,
            "pools, " + std::to_string(threads / per_pool) + " x " + std::to_string(per_pool)
                + " threads",
            sizes, s, w, [=](std::vector<Row>& rows) {
                return pools(rows, *sizes, s, w, threads / per_pool, per_pool);
            });
    add(cases, context, "a patch at a time, phases", sizes, s, w,
        [threads, w, s](std::vector<Row>& rows) {
            double t = 0;
            for (auto& r : rows)
                t += r.n / (2 * threads) >= std::max(1, s.reach())
                         ? phases(r, threads, 2 * threads, w)
                         : run_threads(1, [&] { r.cells(0, r.n, w); });
            return t;
        });
}

// how a group's idle threads wait for the next job: spinning (yield), std::atomic::wait, or a
//  condition variable; the last two are futex waits, the thread descheduled
enum class Wake { spin, atomic_wait, condvar };
char const* name_of(Wake const w)
{
    return w == Wake::spin ? "spin" : w == Wake::atomic_wait ? "atomic wait" : "condition variable";
}

// a group of n workers, the calling thread worker 0 and n - 1 persistent threads, running one job
//  at a time, the threads waiting (wake) between jobs
struct Group
{
    Wake const wake;
    int const n;
    std::function<void(int)> job;
    std::atomic<std::uint32_t> gen{0}, done_gen{0};
    std::atomic<int> finished{0};
    bool stop = false;
    std::mutex m;
    std::condition_variable cv, cv_done;
    std::vector<std::thread> ts;

    Group(int const n_, Wake const w)
        : wake{w}
        , n{n_}
    {
        pin(0);                     // the calling thread is worker 0
        for (int t = 1; t < n; ++t) // n - 1 threads of its own
            ts.emplace_back([this, t] {
                pin(t); // a second group's thread t on the same core as the first's
                std::uint32_t seen = 0;
                while (true)
                {
                    wait_change(gen, seen, cv);
                    seen = gen.load(std::memory_order_acquire);
                    if (stop)
                        return;
                    job(t);
                    if (finished.fetch_add(1, std::memory_order_acq_rel) == n - 2)
                        finished.store(0), bump(done_gen, cv_done);
                }
            });
    }
    ~Group()
    {
        stop = true;
        bump(gen, cv);
        for (auto& t : ts)
            t.join();
    }

    void wait_change(std::atomic<std::uint32_t>& a, std::uint32_t const old,
                     std::condition_variable& c)
    {
        if (wake == Wake::spin)
            while (a.load(std::memory_order_acquire) == old)
                std::this_thread::yield();
        else if (wake == Wake::atomic_wait)
            while (a.load(std::memory_order_acquire) == old)
                a.wait(old, std::memory_order_acquire);
        else
        {
            std::unique_lock<std::mutex> lock{m};
            c.wait(lock, [&] { return a.load(std::memory_order_acquire) != old; });
        }
    }
    void bump(std::atomic<std::uint32_t>& a, std::condition_variable& c)
    {
        if (wake == Wake::condvar)
        {
            {
                std::lock_guard<std::mutex> lock{m};
                a.fetch_add(1, std::memory_order_acq_rel);
            }
            c.notify_all();
            return;
        }
        a.fetch_add(1, std::memory_order_acq_rel);
        if (wake == Wake::atomic_wait)
            a.notify_all();
    }

    // job(t) on every worker, the calling thread job(0), returns once all have
    void operator()(std::function<void(int)> j)
    {
        job          = std::move(j);
        auto const d = done_gen.load(std::memory_order_acquire);
        if (n > 1)
            bump(gen, cv);
        job(0);
        if (n > 1)
            wait_change(done_gen, d, cv_done);
    }
};

// a step: per patch work on one group (a thread a patch, most particles first: the move), then
//  the level's deposit as one shared graph, on the same group or on a second one of as many
//  threads, every group waiting between jobs as wake says. Per step time, and per job round trip
//  with empty jobs (the wake up alone)
void handover(std::vector<Case>& cases, Stencil const& s, Work const w, int const threads,
              std::string const& name, std::vector<Load_t> const* sizes)
{
    auto const context = name_of(s) + ", " + name + ", handover";
    for (auto const wake : {Wake::spin, Wake::atomic_wait, Wake::condvar})
        for (int const groups : {1, 2})
            cases.push_back(
                {context,
                 std::string{name_of(wake)} + ", " + std::to_string(groups) + " group"
                     + (groups > 1 ? "s" : ""),
                 [=] {
                     int const steps = 50;
                     std::vector<long> loads;
                     for (auto const& l : *sizes)
                         loads.push_back(std::accumulate(l.begin(), l.end(), 0L));
                     long const all = std::accumulate(loads.begin(), loads.end(), 0L);
                     std::vector<int> order(sizes->size());
                     std::iota(order.begin(), order.end(), 0);
                     std::sort(order.begin(), order.end(),
                               [&](int a, int b) { return loads[a] > loads[b]; });
                     long const share = (all + threads - 1) / threads;
                     Graph g;
                     for (int p = 0; p < int(sizes->size()); ++p)
                         g.add(p, (*sizes)[p],
                               loads[p] > share ? int(2 * ((loads[p] + share - 1) / share)) : 1,
                               s.reach(), s.reach());
                     auto const make = [&] {
                         std::vector<Row> rows;
                         for (auto const& l : *sizes)
                             rows.push_back(Row{int(l.size()), s, &l});
                         return rows;
                     };
                     auto moved = make(), deposited = make();
                     Group a{threads, wake};
                     std::optional<Group> b;
                     if (groups == 2)
                         b.emplace(threads, wake);
                     Group& level    = b ? *b : a;
                     auto const step = [&] {
                         std::atomic<int> next{0};
                         a([&](int) {
                             for (int i; (i = next.fetch_add(1)) < int(order.size());)
                                 moved[order[i]].cells(0, moved[order[i]].n, w);
                         });
                         GraphExec exec{g, deposited, w};
                         level([&](int) { exec.worker(); });
                     };
                     step(); // warm up
                     scopes_restart();
                     auto const t0 = std::chrono::steady_clock::now();
                     for (int i = 0; i < steps; ++i)
                         step();
                     double const t
                         = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                               .count()
                           / steps;
                     bool exact = true;
                     for (auto const& r : deposited)
                         exact = exact and r.exact(Work{w.steps * (steps + 1)});
                     int const rounds = 2000;
                     auto const e0    = std::chrono::steady_clock::now();
                     for (int i = 0; i < rounds; ++i)
                         a([](int) {}), level([](int) {});
                     double const empty
                         = std::chrono::duration<double>(std::chrono::steady_clock::now() - e0)
                               .count()
                           / rounds;
                     return std::vector<Metric>{{"a step", t * 1e3, "ms", exact},
                                                {"empty jobs, a step", empty * 1e6, "us", true}};
                 }});
}

// the check of the check, a test rather than a benchmark: on one patch of 1024 cells, the graph
//  ends exact, and with remainders a cell short (lo + hi - 1) the counts catch the race. A lost
//  update is likely, not forced (two workers must hit a shared node at once): at least 100 steps
//  (at 1 an item ends before its neighbour reaches their node), up to 20 tries
int test(Work const w, int const threads, Load_t const& load)
{
    std::vector<Load_t> const sizes{load};
    bool ok = true;
    for (auto const& s : stencils)
    {
        auto const run = [&](int const gap, int const min_item) {
            Graph g;
            g.add(0, load, threads, gap, min_item);
            return measure(sizes, s, w, [&](std::vector<Row>& rows) { return g(rows, threads, w); })
                .second;
        };
        bool const exact = run(s.reach(), s.reach());
        int tries        = 0;
        while (tries < 20 and run(s.reach() - 1, 1))
            ++tries;
        bool const caught = tries < 20;
        std::printf("%s: graph exact %s, remainders a cell short caught %s (after %d exact runs)\n",
                    name_of(s).c_str(), exact ? "yes" : "NO", caught ? "yes" : "NO", tries);
        ok = ok and exact and caught;
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// a case's lines: context, case (and metric), value, unit, exact or RACE, tab separated
void report(Case const& c, std::vector<Metric> const& metrics)
{
    for (auto const& m : metrics)
        std::printf("%s\t%s%s%s\t%.6g\t%s\t%s\n", c.context.c_str(), c.name.c_str(),
                    m.name.empty() ? "" : ", ", m.name.c_str(), m.value, m.unit,
                    m.exact ? "exact" : "RACE");
    std::fflush(stdout);
}

int main(int argc, char** argv)
{
    std::vector<std::string> args;
    bool list = false, testing = false;
    std::string only; // --case "context: case"
    for (int i = 1; i < argc; ++i)
        if (std::string{argv[i]} == "--list")
            list = true;
        else if (std::string{argv[i]} == "--test")
            testing = true;
        else if (std::string{argv[i]} == "--case" and i + 1 < argc)
            only = argv[++i];
        else
            args.emplace_back(argv[i]);
    // whole numbers in [1, 1e6], the spread a finite number in [0, 1): else nothing runs
    bool bad         = args.size() > 4;
    auto const count = [&](std::size_t const i, int const fallback) {
        if (i >= args.size())
            return fallback;
        char* end    = nullptr;
        errno        = 0;
        long const v = std::strtol(args[i].c_str(), &end, 10);
        bad = bad or errno != 0 or end == args[i].c_str() or *end != '\0' or v < 1 or v > 1000000;
        return int(std::clamp(v, 1L, 1000000L));
    };
    Work const w{count(0, 100)};
    int const ppc     = count(1, 100);
    int const threads = count(2, int(physical_cpus().size()));
    double spread     = .05;
    if (args.size() > 3)
    {
        char* end = nullptr;
        spread    = std::strtod(args[3].c_str(), &end);
        bad = bad or end == args[3].c_str() or *end != '\0' or !std::isfinite(spread) or spread < 0
              or spread >= 1;
    }
    if (bad)
    {
        std::fprintf(stderr,
                     "usage: schedule [steps] [particles a cell] [threads] [spread] "
                     "[--list] [--case \"context: case\"] [--test]: steps, particles and threads "
                     "whole numbers from 1 to 1e6, the spread in [0, 1)\n");
        return 1;
    }
    if (threads > workers.size())
    {
        std::fprintf(stderr, "%d threads, %d physical cores: at most a thread a core\n", threads,
                     workers.size());
        return 1;
    }
    std::mt19937 rng{3};
    auto const about = [&](int const n, double const spread) {
        return std::max(
            1, int(std::lround(
                   n * std::uniform_real_distribution<double>{1 - spread, 1 + spread}(rng))));
    };
    // particles a cell: each its neighbour's +-spread (the same physics nearby), drifting along a
    //  patch within half to double the mean
    auto const make_load = [&](int const n) {
        Load_t l(n);
        double c = ppc * std::uniform_real_distribution<double>{.75, 1.25}(rng);
        for (auto& v : l)
        {
            c *= std::uniform_real_distribution<double>{1 - spread, 1 + spread}(rng);
            c = std::clamp(c, ppc / 2., 2. * ppc);
            v = std::max(1, int(std::lround(c)));
        }
        return l;
    };
    // the loads, made in the same order every run: the same particles in every process
    std::vector<std::vector<Load_t>> one; // the same particles for every stencil
    for (int const n : {16, 64, 1024})
        one.push_back({make_load(n)});
    std::vector<Load_t> even, mixed;
    for (int i = 0; i < 4 * threads; ++i)
        even.push_back(make_load(about(256, .25)));
    for (int i = 0; i < 6 * threads; ++i)
        mixed.push_back(make_load(about(64, .25)));
    for (int i = 0; i < 2; ++i)
        mixed.push_back(make_load(4096));

    if (testing)
        return test(Work{std::max(w.steps, 100)}, threads, one.back()[0]);

    std::vector<Case> cases;
    for (auto const& s : stencils)
        one_patch(cases, s, w, threads, one);
    for (auto const& s : stencils)
    {
        level(cases, s, w, threads, "sizes about the same", &even);
        level(cases, s, w, threads, "two large among many small", &mixed);
    }
    for (auto const& [name, sizes] : {std::pair{"sizes about the same", &even},
                                      std::pair{"two large among many small", &mixed}})
    {
        handover(cases, stencils[0], w, threads, name, sizes);
        handover(cases, stencils[0], Work{1}, threads, std::string{name} + ", 1 step deposits",
                 sizes);
    }

    if (list)
    {
        for (auto const& c : cases)
            std::printf("%s\n", c.full().c_str());
        return 0;
    }
    bool found = false;
    for (auto const& c : cases)
        if (only.empty() or c.full() == only)
        {
            found = true;
            report(c, c.run());
            scopes_write(c.full());
        }
    if (!found)
    {
        std::fprintf(stderr, "no case \"%s\", see --list\n", only.c_str());
        return 1;
    }
}
