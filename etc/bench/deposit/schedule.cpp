// scheduling a deposit on threads, no physics: each cell adds 1 to its stencil's nodes (lo + hi + 1
//  of them: 2, 3, 4 for orders 1, 2, 3), w rounds over an item's cells, a separate load and store
//  each (relaxed atomics: a race loses adds instead of being undefined), so the nodes end exact (w
//  times the cells covering them) only if no two threads wrote one node at once. Patches are rows
//  of cells, each its own nodes (a patch's slice, its ghosts in it).
//  One patch:
//  - phases: items in 2 colours, a colour at a time, a barrier between
//  - graph: items (each at least lo + hi cells) with a remainder of lo + hi cells between
//    neighbours; a remainder runs when its two items are done, on the thread finishing the second;
//    a thread with nothing to run takes the next item. No barrier
//  - graph, remainder too short (lo + hi - 1): the check must find the race
//  A level of patches, sizes about the same or a few large among many small:
//  - a thread a patch, the largest first
//  - the same, patches larger than a thread's share split as the graph above
//  - a patch at a time, each split in phases over every thread
//  build: g++ -std=c++20 -O3 -march=native schedule.cpp -o schedule
//  run:   ./schedule [w, default 1000] [threads, default 8]
#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

struct Stencil
{
    int order, lo, hi;
    int width() const { return lo + hi + 1; }
    int reach() const { return lo + hi; }
};
inline constexpr Stencil stencils[] = {{1, 0, 1}, {2, 1, 1}, {3, 1, 2}};

struct Row // n cells, node j of cell i at i + j (j < width)
{
    int n;
    Stencil s;
    std::vector<int> nodes = std::vector<int>(n + s.width(), 0);

    // w rounds over the cells: every node of the range written throughout
    void cells(int const first, int const count, int const w)
    {
        for (int r = 0; r < w; ++r)
            for (int i = first; i < first + count; ++i)
                for (int j = 0; j < s.width(); ++j)
                {
                    std::atomic_ref<int> node{nodes[i + j]};
                    node.store(node.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
                }
    }
    bool exact(int const w) const
    {
        for (int v = 0; v < int(nodes.size()); ++v)
        {
            int const covering
                = std::max(0, std::min(n - 1, v) - std::max(0, v - s.width() + 1) + 1);
            if (nodes[v] != w * covering)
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

    double operator()(std::vector<Row>& rows, int const threads, int const w)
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

double phases(Row& row, int const threads, int const items_n, int const w)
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

void one_patch(Stencil const& s, int const w, int const max_threads)
{
    for (int const n : {16, 64, 1024})
    {
        Row serial_row{n, s};
        auto const t0 = std::chrono::steady_clock::now();
        serial_row.cells(0, n, w);
        double const serial
            = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("\norder %d, one patch of %d cells: serial %.3f ms\n", s.order, n,
                    serial * 1e3);
        auto const print
            = [&](std::string const& name, std::vector<Row> const& rows, double const t) {
                  bool exact = true;
                  for (auto const& r : rows)
                      exact = exact and r.exact(w);
                  std::printf("  %-40s %9.3f ms %6.2fx %s\n", name.c_str(), t * 1e3, serial / t,
                              exact ? "" : "RACE");
              };
        for (int threads = 2; threads <= max_threads; threads *= 2)
        {
            if (n / (2 * threads) >= s.reach())
            {
                std::vector<Row> rows{Row{n, s}};
                auto const t = phases(rows[0], threads, 2 * threads, w);
                print("phases, " + std::to_string(2 * threads) + " items, "
                          + std::to_string(threads) + " threads",
                      rows, t);
            }
            Graph g;
            g.add(0, n, threads, s.reach(), s.reach());
            if (g.items.size() < 2)
                continue;
            std::vector<Row> rows{Row{n, s}};
            auto const t = g(rows, threads, w);
            print("graph, " + std::to_string(g.items.size()) + " items, " + std::to_string(threads)
                      + " threads",
                  rows, t);
        }
        if (s.reach() > 0 and n >= 64)
        {
            Graph g;
            g.add(0, n, max_threads, s.reach() - 1, 1);
            std::vector<Row> rows{Row{n, s}};
            auto const t = g(rows, max_threads, w);
            print("graph, remainder too short (check: RACE)", rows, t);
        }
    }
}

void level(Stencil const& s, int const w, int const threads, std::string const& name,
           std::vector<int> const& sizes)
{
    int const total = std::accumulate(sizes.begin(), sizes.end(), 0);
    std::vector<Row> rows;
    for (int const n : sizes)
        rows.push_back(Row{n, s});
    auto const t0 = std::chrono::steady_clock::now();
    for (auto& r : rows)
        r.cells(0, r.n, w);
    double const serial
        = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\norder %d, %s: %zu patches, %d cells, largest %d, %d threads: serial %.3f ms\n",
                s.order, name.c_str(), sizes.size(), total,
                *std::max_element(sizes.begin(), sizes.end()), threads, serial * 1e3);
    auto const print = [&](std::string const& what, std::vector<Row> const& rs, double const t) {
        bool exact = true;
        for (auto const& r : rs)
            exact = exact and r.exact(w);
        std::printf("  %-40s %9.3f ms %6.2fx %s\n", what.c_str(), t * 1e3, serial / t,
                    exact ? "" : "RACE");
    };
    auto const fresh = [&] {
        std::vector<Row> rs;
        for (int const n : sizes)
            rs.push_back(Row{n, s});
        return rs;
    };
    {
        Graph g;
        for (int p = 0; p < int(sizes.size()); ++p)
            g.add(p, sizes[p], 1, 0, 0);
        auto rs = fresh();
        print("a thread a patch", rs, g(rs, threads, w));
    }
    {
        Graph g;
        int const share = (total + threads - 1) / threads;
        for (int p = 0; p < int(sizes.size()); ++p)
            g.add(p, sizes[p], sizes[p] > share ? 2 * ((sizes[p] + share - 1) / share) : 1,
                  s.reach(), s.reach());
        auto rs = fresh();
        print("a thread a patch, large ones split", rs, g(rs, threads, w));
    }
    {
        auto rs  = fresh();
        double t = 0;
        for (auto& r : rs)
            t += r.n / (2 * threads) >= std::max(1, s.reach())
                     ? phases(r, threads, 2 * threads, w)
                     : run_threads(1, [&] { r.cells(0, r.n, w); });
        print("a patch at a time, phases", rs, t);
    }
}

int main(int argc, char** argv)
{
    int const w       = argc > 1 ? std::atoi(argv[1]) : 1000;
    int const threads = argc > 2 ? std::atoi(argv[2]) : 8;
    std::printf("w = %d rounds over an item's cells; RACE: the nodes not exact\n", w);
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
