// scheduling a deposit on threads, no physics: a cell's particles each add 1 to the stencil's
//  nodes around their cell (interp 1: +-1, interp 2 and 3: +-2), particle by particle, cell by cell,
//  the whole deposit repeated for steps; a separate load and store each (relaxed atomics: a race
//  loses adds instead of being undefined), so the nodes end exact (steps x particles a cell x the
//  cells covering them) only if no two threads wrote one node at once. Patches are rows of cells,
//  each its own nodes (a patch's slice, its ghosts in it); nodes 8 B, as doubles.
//  One patch:
//  - phases: items in 2 colours, a colour at a time, a barrier between
//  - graph: items (each at least lo + hi cells) with a remainder of lo + hi cells between
//    neighbours; a remainder runs when its two items are done, on the thread finishing the second;
//    a thread with nothing to run takes the next item. No barrier
//  - graph, line safe remainders (8 + lo + hi - 1 cells: no cache line shared, any alignment)
//  - graph, remainder too short (lo + hi - 1): the check must find the race
//  A level of patches, sizes about the same or a few large among many small:
//  - a thread a patch, the largest first
//  - the same, patches larger than a thread's share split as the graph above
//  - a patch at a time, each split in phases over every thread
//  build: g++ -std=c++20 -O3 -march=native schedule.cpp -o schedule
//  run:   ./schedule [steps, default 100] [particles a cell, default 100] [threads, default 8]
#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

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
    int steps, ppc;
};

struct Row // n cells, node j of cell i at i + j (j < width)
{
    int n;
    Stencil s;
    std::vector<std::int64_t> nodes = std::vector<std::int64_t>(n + s.width(), 0);

    // particle by particle, cell by cell, steps times: a cell i particle adds 1 to nodes i - lo ..
    //  i + hi (stored from i)
    void cells(int const first, int const count, Work const w)
    {
        for (int step = 0; step < w.steps; ++step)
            for (int i = first; i < first + count; ++i)
                for (int p = 0; p < w.ppc; ++p)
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
            int const covering
                = std::max(0, std::min(n - 1, v) - std::max(0, v - s.width() + 1) + 1);
            if (nodes[v] != std::int64_t{w.steps} * w.ppc * covering)
                return false;
        }
        return true;
    }
};

// threads started together: the time from their start to the last one's end
double run_threads(int const threads, std::function<void()> const& work)
{
    std::barrier start{threads + 1};
    std::vector<std::thread> ts;
    ts.reserve(threads);
    for (int t = 0; t < threads; ++t)
        ts.emplace_back([&] { start.arrive_and_wait(), work(); });
    start.arrive_and_wait();
    auto const t0 = std::chrono::steady_clock::now();
    for (auto& t : ts)
        t.join();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct Range
{
    int patch, first, count;
};

// a patch's n cells in k items of near equal length, gap cells between neighbours: false if an
//  item would be shorter than min_item
bool split(int const patch, int const n, int const k, int const gap, int const min_item,
           std::vector<Range>& items, std::vector<Range>& gaps)
{
    int const in_items = n - (k - 1) * gap;
    if (k < 1 or in_items / k < std::max(1, min_item))
        return false;
    int at = 0;
    for (int i = 0; i < k; ++i)
    {
        int const len = in_items / k + (i < in_items % k ? 1 : 0);
        items.push_back({patch, at, len}), at += len;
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

    double operator()(std::vector<Row>& rows, int const threads, Work const w)
    {
        std::vector<std::atomic<int>> waiting(gaps.size());
        for (auto& d : waiting)
            d = 2;
        std::vector<int> ready(items.size()); // the largest items last: taken first
        std::iota(ready.begin(), ready.end(), 0);
        std::sort(ready.begin(), ready.end(),
                  [&](int a, int b) { return items[a].count < items[b].count; });
        std::mutex m;
        std::atomic<int> left = int(items.size() + gaps.size());
        int const gap_id      = 1 << 24;
        auto const run        = [&](Range const& r) {
            rows[r.patch].cells(r.first, r.count, w);
            left.fetch_sub(1, std::memory_order_acq_rel);
        };
        return run_threads(threads, [&] {
            while (left.load(std::memory_order_acquire) > 0)
            {
                int task = -1;
                {
                    std::lock_guard<std::mutex> lock{m};
                    if (!ready.empty())
                        task = ready.back(), ready.pop_back();
                }
                if (task < 0)
                {
                    std::this_thread::yield();
                    continue;
                }
                if (task >= gap_id)
                {
                    run(gaps[task - gap_id]);
                    continue;
                }
                run(items[task]);
                int here = -1;
                for (int const g : {left_gap[task], right_gap[task]})
                    if (g >= 0 and waiting[g].fetch_sub(1, std::memory_order_acq_rel) == 1)
                    {
                        if (here < 0)
                            here = g;
                        else
                        {
                            std::lock_guard<std::mutex> lock{m};
                            ready.push_back(gap_id + g);
                        }
                    }
                if (here >= 0)
                    run(gaps[here]);
            }
        });
    }

    // patch p's cells in k items, gap cells between them, or whole if it does not split
    void add(int const p, int const n, int const k, int const gap, int const min_item)
    {
        auto const i0 = int(items.size()), g0 = int(gaps.size());
        if (k < 2 or !split(p, n, k, gap, min_item, items, gaps))
        {
            items.resize(i0), gaps.resize(g0);
            items.push_back({p, 0, n});
            left_gap.push_back(-1), right_gap.push_back(-1);
            return;
        }
        for (int i = i0; i < int(items.size()); ++i)
        {
            left_gap.push_back(i > i0 ? g0 + (i - i0) - 1 : -1);
            right_gap.push_back(i + 1 < int(items.size()) ? g0 + (i - i0) : -1);
        }
    }
};

double phases(Row& row, int const threads, int const items_n, Work const w)
{
    int const len = row.n / items_n;
    std::vector<std::vector<Range>> colour(2);
    for (int i = 0; i < items_n; ++i)
        colour[i % 2].push_back({0, i * len, i + 1 == items_n ? row.n - i * len : len});
    std::barrier between{threads};
    std::atomic<int> next[2]{0, 0};
    return run_threads(threads, [&] {
        for (int c = 0; c < 2; ++c)
        {
            for (int i; (i = next[c].fetch_add(1)) < int(colour[c].size());)
                row.cells(colour[c][i].first, colour[c][i].count, w);
            between.arrive_and_wait();
        }
    });
}

inline constexpr int repeats = 5;

// the fastest of repeats runs, each on fresh patches of these sizes; exact only if every run is
template<typename Run>
std::pair<double, bool> best(std::vector<int> const& sizes, Stencil const& s, Work const w,
                             Run&& run)
{
    double t   = 1e30;
    bool exact = true;
    for (int r = 0; r < repeats; ++r)
    {
        std::vector<Row> rows;
        rows.reserve(sizes.size());
        for (int const n : sizes)
            rows.push_back(Row{n, s});
        t = std::min(t, run(rows));
        for (auto const& row : rows)
            exact = exact and row.exact(w);
    }
    return {t, exact};
}

double serial_time(std::vector<Row>& rows, Work const w)
{
    auto const t0 = std::chrono::steady_clock::now();
    for (auto& r : rows)
        r.cells(0, r.n, w);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct Printer
{
    double serial;
    void operator()(std::string const& name, std::pair<double, bool> const& r) const
    {
        std::printf("  %-40s %9.3f ms %6.2fx %s\n", name.c_str(), r.first * 1e3, serial / r.first,
                    r.second ? "" : "RACE");
    }
};

void one_patch(Stencil const& s, Work const w, int const max_threads)
{
    for (int const n : {16, 64, 1024})
    {
        std::vector<int> const sizes{n};
        double const serial
            = best(sizes, s, w, [&](auto& rows) { return serial_time(rows, w); }).first;
        std::printf("\n%s, one patch of %d cells: serial %.3f ms\n", name_of(s).c_str(), n,
                    serial * 1e3);
        Printer const print{serial};
        auto const graph = [&](int const threads, int const items, int const gap,
                               int const min_item) {
            Graph g;
            g.add(0, n, items, gap, min_item);
            return std::pair{g.items.size() > 1,
                             best(sizes, s, w, [&](auto& rows) { return g(rows, threads, w); })};
        };
        for (int threads = 2; threads <= max_threads; threads *= 2)
        {
            auto const tag = std::to_string(threads) + " threads";
            if (n / (2 * threads) >= s.reach())
                print("phases, " + std::to_string(2 * threads) + " items, " + tag,
                      best(sizes, s, w,
                           [&](auto& rows) { return phases(rows[0], threads, 2 * threads, w); }));
            if (auto const [split, r] = graph(threads, threads, s.reach(), s.reach()); split)
                print("graph, " + tag, r);
            if (auto const [split, r] = graph(threads, threads, line_safe(s), s.reach()); split)
                print("graph, line safe remainders, " + tag, r);
        }
        if (s.reach() > 0 and n >= 64)
            print("graph, remainder too short (check: RACE)",
                  graph(max_threads, max_threads, s.reach() - 1, 1).second);
    }
}

void level(Stencil const& s, Work const w, int const threads, std::string const& name,
           std::vector<int> const& sizes)
{
    int const total     = std::accumulate(sizes.begin(), sizes.end(), 0);
    double const serial = best(sizes, s, w, [&](auto& rows) { return serial_time(rows, w); }).first;
    std::printf("\n%s, %s: %zu patches, %d cells, largest %d, %d threads: serial %.3f ms\n",
                name_of(s).c_str(), name.c_str(), sizes.size(), total,
                *std::max_element(sizes.begin(), sizes.end()), threads, serial * 1e3);
    Printer const print{serial};
    int const share  = (total + threads - 1) / threads;
    auto const graph = [&](bool const split_large, int const gap) {
        Graph g;
        for (int p = 0; p < int(sizes.size()); ++p)
            g.add(p, sizes[p],
                  split_large and sizes[p] > share ? 2 * ((sizes[p] + share - 1) / share) : 1, gap,
                  s.reach());
        return best(sizes, s, w, [&](auto& rows) { return g(rows, threads, w); });
    };
    print("a thread a patch", graph(false, 0));
    print("a thread a patch, large ones split", graph(true, s.reach()));
    print("the same, line safe remainders", graph(true, line_safe(s)));
    print("a patch at a time, phases", best(sizes, s, w, [&](auto& rows) {
              double t = 0;
              for (auto& r : rows)
                  t += r.n / (2 * threads) >= std::max(1, s.reach())
                           ? phases(r, threads, 2 * threads, w)
                           : run_threads(1, [&] { r.cells(0, r.n, w); });
              return t;
          }));
}

int main(int argc, char** argv)
{
    Work const w{argc > 1 ? std::atoi(argv[1]) : 100, argc > 2 ? std::atoi(argv[2]) : 100};
    int const threads = argc > 3 ? std::atoi(argv[3]) : 8;
    std::printf("%d steps, %d particles a cell; RACE: the nodes not exact\n", w.steps, w.ppc);
    for (auto const& s : stencils)
        one_patch(s, w, threads);
    std::mt19937 rng{3};
    auto const about = [&](int const count, int const n, double const spread) {
        std::uniform_real_distribution<double> u{1 - spread, 1 + spread};
        std::vector<int> v;
        for (int i = 0; i < count; ++i)
            v.push_back(std::max(1, int(n * u(rng))));
        return v;
    };
    auto even  = about(4 * threads, 256, .25);
    auto mixed = about(6 * threads, 64, .25);
    for (int i = 0; i < 2; ++i)
        mixed.push_back(4096);
    for (auto const& s : stencils)
    {
        level(s, w, threads, "sizes about the same", even);
        level(s, w, threads, "two large among many small", mixed);
    }
}
