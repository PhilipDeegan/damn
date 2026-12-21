// a coarse step of a refined hierarchy as one task graph on damn's Executor, no physics: each
//  task busy waits its modelled cost (amr::CostModel, scaled by --scale), to compare schedules of
//  the same work at any size (no particles, no fields: boxes and costs only).
//  Levels: level 0 the domain, level l > 0 a slab centred in y of --fine[l - 1] of the coarser
//  level's extent (the whole of x, z), every level cut into --patch cells a side; a cell's items
//  (particles): --ppc on level 0, times --split / ratio^dim a level finer (split: the particles a
//  coarse one splits into, 0: ratio^dim, the same a cell).
//  A level's step: --stages stages, each its patches' share of their cost (chunks of consecutive
//  patches, --chunks a thread) then a fill: a serial part on the main thread (--fill-main of it)
//  then the rest as pieces on the workers; a fill is --fill of the stages' cost, shared evenly.
//  Level l > 0 steps twice for each step of l - 1 (ratio 2), each after the coarser step it
//  refines (Berger-Oliger): L0, L1, L2, L2, L1, L2, L2.
//  Schedules:
//  - lockstep: every level whole, one group of --threads
//  - groups (plamn's clusters coupling lag): level 0's patches within --band cells of level 1
//    (near) first, the rest (far) alongside the finer levels; groups --groups finer,coarse each
//    taking the other's when idle; level 0's tasks in the coarse group, fill pieces in the finer
//    one, a far fill only after the next finer step's end (spread evenly over the finer steps)
//  - priority0: level 0 split as groups, one group of --threads; the near and finer work first
//    (priority 0), the far work when none is ready (priority 1), a far fill when ready
//  - priority: every level with a finer one split so (--band per level, in its cells: what
//    tagging leaves uncoupled), a far part's priority the more urgent the sooner it is due (a
//    finer level's, by its next step)
//  build (damn's root): g++ -std=c++20 -O2 -pthread -Iinc -I<mkn.kul>/inc -I<mkn.gpu>/inc
//    -Itpp/phlop/inc etc/bench/exec/step.cpp -o step
//  run: ./step [--dim 2] [--cells 400,200] [--levels 3] [--schedule all] ...: per schedule the
//    modelled step (median of --steps), the workers' busy share, the critical path and work bounds
//  doc/etc/bench/step.md

#include "damn/core/exec/executor.hpp"
#include "damn/core/geometry/box.hpp"

#include "damn/amr/cost.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
using Clock = std::chrono::steady_clock;
using Id    = damn::core::TaskGraph::Id;

struct Args
{
    std::size_t dim = 2;
    std::vector<int> cells{400, 200};
    int levels = 3;
    std::vector<double> fine{0.25, 0.5};
    int patch           = 10;
    double ppc          = 100;
    double split        = 0;
    std::size_t threads = 16;
    std::vector<std::size_t> groups{12, 4};
    std::string schedule = "all";
    double scale         = 0.05;
    std::vector<double> stages{0.12, 0.35, 0.12, 0.41};
    double fill      = 0.35;
    double fill_main = 0.1;
    std::vector<int> band{8}; // per level (the last for the rest), its cells
    std::size_t chunks = 4;
    int steps          = 3;
};

std::vector<double> doubles(std::string const& s)
{
    std::vector<double> out;
    for (std::size_t at = 0; at <= s.size();)
    {
        auto const end = std::min(s.find(',', at), s.size());
        out.push_back(std::stod(s.substr(at, end - at)));
        at = end + 1;
    }
    return out;
}

Args parse(int const argc, char** const argv)
{
    Args a;
    std::map<std::string, std::function<void(std::string const&)>> const set{
        {"--dim", [&](auto const& v) { a.dim = std::stoul(v); }},
        {"--cells",
         [&](auto const& v) {
             a.cells.clear();
             for (auto const x : doubles(v))
                 a.cells.push_back(static_cast<int>(x));
         }},
        {"--levels", [&](auto const& v) { a.levels = std::stoi(v); }},
        {"--fine", [&](auto const& v) { a.fine = doubles(v); }},
        {"--patch", [&](auto const& v) { a.patch = std::stoi(v); }},
        {"--ppc", [&](auto const& v) { a.ppc = std::stod(v); }},
        {"--split", [&](auto const& v) { a.split = std::stod(v); }},
        {"--threads", [&](auto const& v) { a.threads = std::stoul(v); }},
        {"--groups",
         [&](auto const& v) {
             a.groups.clear();
             for (auto const x : doubles(v))
                 a.groups.push_back(static_cast<std::size_t>(x));
         }},
        {"--schedule", [&](auto const& v) { a.schedule = v; }},
        {"--scale", [&](auto const& v) { a.scale = std::stod(v); }},
        {"--stages", [&](auto const& v) { a.stages = doubles(v); }},
        {"--fill", [&](auto const& v) { a.fill = std::stod(v); }},
        {"--fill-main", [&](auto const& v) { a.fill_main = std::stod(v); }},
        {"--band",
         [&](auto const& v) {
             a.band.clear();
             for (auto const x : doubles(v))
                 a.band.push_back(static_cast<int>(x));
         }},
        {"--chunks", [&](auto const& v) { a.chunks = std::stoul(v); }},
        {"--steps", [&](auto const& v) { a.steps = std::stoi(v); }},
    };
    for (int i = 1; i < argc; i += 2)
    {
        auto const it = set.find(argv[i]);
        if (it == set.end() or i + 1 >= argc)
            throw std::invalid_argument(std::string{"step: unknown or valueless "} + argv[i]);
        it->second(argv[i + 1]);
    }
    if (a.cells.size() != a.dim)
        throw std::invalid_argument("step: --cells needs --dim values");
    if (a.fine.size() + 1 < static_cast<std::size_t>(a.levels))
        throw std::invalid_argument("step: --fine needs --levels - 1 values");
    if (a.levels < 1 or a.patch < 1 or a.steps < 1)
        throw std::invalid_argument("step: --levels, --patch and --steps need at least 1");
    if (a.groups.size() != 2)
        throw std::invalid_argument("step: --groups needs 2 values");
    if (a.stages.empty())
        throw std::invalid_argument("step: --stages needs a value");
    return a;
}

void spin(double const seconds)
{
    auto const end
        = Clock::now()
          + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
    while (Clock::now() < end)
    {
    }
}

// a level's patches: their y range in level 0 cells (near / far), and their cost a step
struct Patches
{
    std::vector<double> cost{};
    std::vector<std::pair<double, double>> y{}; // level 0 cells
};

template<std::size_t dim>
std::vector<Patches> hierarchy(Args const& a)
{
    using Box_t      = damn::core::Box<int, dim>;
    auto const model = damn::amr::measured_hybrid();
    auto const split = a.split > 0 ? a.split : static_cast<double>(1 << dim);
    std::vector<Patches> levels;
    double y0 = 0, y1 = a.cells[1]; // the level's y extent, level 0 cells
    double ppc = a.ppc;
    for (int l = 0; l < a.levels; ++l)
    {
        if (l > 0)
        {
            auto const half = (y1 - y0) * a.fine[static_cast<std::size_t>(l - 1)] / 2;
            auto const mid  = (y0 + y1) / 2;
            y0              = mid - half;
            y1              = mid + half;
            ppc *= split / static_cast<double>(1 << dim);
        }
        auto const r = 1 << l;             // level l cells a level 0 cell, a direction
        std::array<int, dim> cells{}, n{}; // the level's cells, its patches (the last clipped)
        for (std::size_t d = 0; d < dim; ++d)
        {
            auto const extent = d == 1 ? (y1 - y0) * r : a.cells[d] * r;
            cells[d]          = std::max(1, static_cast<int>(extent));
            n[d]              = cells[d] / a.patch + (cells[d] % a.patch != 0);
        }
        Patches level;
        std::array<int, dim> at{};
        for (bool more = true; more;)
        {
            Box_t box{};
            for (std::size_t d = 0; d < dim; ++d)
            {
                box.lower[d] = at[d] * a.patch;
                box.upper[d] = std::min(box.lower[d] + a.patch, cells[d]) - 1;
            }
            level.cost.push_back(model(box, ppc * static_cast<double>(box.size())));
            level.y.emplace_back(y0 + static_cast<double>(box.lower[1]) / r,
                                 y0 + static_cast<double>(box.upper[1] + 1) / r);
            more = false;
            for (std::size_t d = 0; d < dim; ++d)
                if (++at[d] < n[d])
                {
                    more = true;
                    break;
                }
                else
                    at[d] = 0;
        }
        levels.push_back(std::move(level));
    }
    return levels;
}

enum class Schedule { lockstep, groups, priority0, priority };

// a coarse step's graph: its tasks' costs and earliest finishes (the critical path), the work
struct Builder
{
    Args const& a;
    Schedule schedule;
    damn::core::TaskGraph graph{};
    std::vector<double> finish{};
    double work = 0, serial = 0; // seconds: all tasks, the main thread's

    Id add(double const cost, damn::core::TaskSpec spec, std::vector<Id> const& deps)
    {
        spec.cost     = cost;
        auto const s  = a.scale;
        auto const id = graph.add(cost > 0 ? std::function<void()>{[cost, s] { spin(cost * s); }}
                                           : std::function<void()>{[] {}},
                                  spec);
        double start  = 0;
        for (auto const d : deps)
        {
            graph.after(id, d);
            start = std::max(start, finish[d]);
        }
        finish.push_back(start + cost);
        work += cost;
        if (spec.runs == damn::core::Runs::main)
            serial += cost;
        return id;
    }

    // the costs as chunks of consecutive patches (at most threads x chunks), then a join
    Id parallel(std::vector<double> const& costs, damn::core::TaskSpec const spec,
                std::vector<Id> const& deps)
    {
        auto const n = std::min(costs.size(), a.threads * a.chunks);
        std::vector<Id> parts;
        for (std::size_t t = 0; t < n; ++t)
        {
            double c = 0;
            for (auto k = costs.size() * t / n; k < costs.size() * (t + 1) / n; ++k)
                c += costs[k];
            parts.push_back(add(c, spec, deps));
        }
        return add(0, spec, parts.empty() ? deps : parts);
    }

    // a level's (or part's) step: stages, each then its fill; fill_after: a fill also after these
    //  (per stage, absent: none)
    Id step(std::vector<double> const& costs, damn::core::TaskSpec const work_spec,
            damn::core::TaskSpec const fill_spec, damn::core::TaskSpec const main_spec,
            Id const dep, bool const has_dep, std::vector<Id> const* const fill_after = nullptr)
    {
        double total = 0;
        for (auto const c : costs)
            total += c;
        auto const fill = a.fill * total / static_cast<double>(a.stages.size());
        std::vector<Id> deps;
        if (has_dep)
            deps.push_back(dep);
        Id last = 0;
        for (std::size_t s = 0; s < a.stages.size(); ++s)
        {
            std::vector<double> share(costs.size());
            for (std::size_t k = 0; k < costs.size(); ++k)
                share[k] = costs[k] * a.stages[s];
            auto const done = parallel(share, work_spec, deps);
            std::vector<Id> before{done};
            if (fill_after and s < fill_after->size())
                before.push_back((*fill_after)[s]);
            auto const main = add(fill * a.fill_main, main_spec, before);
            auto const pieces
                = std::max<std::size_t>(1, std::min(costs.size(), a.threads * a.chunks));
            std::vector<double> piece(pieces, fill * (1 - a.fill_main) / pieces);
            last = parallel(piece, fill_spec, {main});
            deps = {last};
        }
        return last;
    }
};

template<std::size_t dim>
void run(Args const& a)
{
    auto const levels = hierarchy<dim>(a);
    double all        = 0;
    for (std::size_t l = 0; l < levels.size(); ++l)
    {
        double sum = 0;
        for (auto const c : levels[l].cost)
            sum += c;
        auto const steps = static_cast<double>(1 << l);
        all += sum * steps;
        std::printf("L%zu: %zu patches, %.3f s a step, %g steps\n", l, levels[l].cost.size(), sum,
                    steps);
    }
    std::printf("compute %.3f s a coarse step (fills %.0f%% on top)\n", all, a.fill * 100);

    // per level with a finer one: its patches within band (its cells) of the finer level's y
    //  extent (near) or not (far: the finer steps do not read them)
    std::vector<std::vector<double>> near(levels.size()), far(levels.size());
    for (std::size_t l = 0; l < levels.size(); ++l)
    {
        if (l + 1 == levels.size())
        {
            near[l] = levels[l].cost;
            continue;
        }
        auto const& y = levels[l + 1].y;
        double lo = y.front().first, hi = y.front().second;
        for (auto const& [y0, y1] : y)
        {
            lo = std::min(lo, y0);
            hi = std::max(hi, y1);
        }
        auto const band = a.band[std::min(l, a.band.size() - 1)] / static_cast<double>(1 << l);
        for (std::size_t k = 0; k < levels[l].cost.size(); ++k)
            (levels[l].y[k].second > lo - band and levels[l].y[k].first < hi + band ? near[l]
                                                                                    : far[l])
                .push_back(levels[l].cost[k]);
        std::printf("L%zu: %zu near L%zu, %zu far\n", l, near[l].size(), l + 1, far[l].size());
    }

    std::vector<std::pair<std::string, Schedule>> const schedules{
        {"lockstep", Schedule::lockstep},
        {"groups", Schedule::groups},
        {"priority0", Schedule::priority0},
        {"priority", Schedule::priority}};
    for (auto const& [name, schedule] : schedules)
    {
        if (a.schedule != "all" and a.schedule != name)
            continue;
        using damn::core::Runs;
        using damn::core::TaskSpec;
        bool const two = schedule == Schedule::groups;
        std::vector<damn::core::WorkerGroup> groups;
        if (two)
            groups = {{.threads = a.groups[0], .also = {1}}, {.threads = a.groups[1], .also = {0}}};
        else
            groups = {{.threads = a.threads}};
        damn::core::Executor executor{std::move(groups)};
        // which levels run their far patches alongside their finer levels' steps
        auto const splits = [&](std::size_t const l) {
            return l + 1 < levels.size() and !far[l].empty()
                   and (schedule == Schedule::priority
                        or (l == 0 and schedule != Schedule::lockstep));
        };
        // a far part's priority: the sooner due (a finer level's), the more urgent
        auto const far_priority = [&](std::size_t const l) {
            if (schedule == Schedule::groups)
                return 0;
            return 1 + static_cast<int>(levels.size() - 2 - l);
        };

        std::vector<double> seconds;
        double bound = 0, work = 0, serial = 0;
        std::size_t tasks = 0;
        for (int step = 0; step < a.steps; ++step)
        {
            Builder b{a, schedule};
            TaskSpec const fine{};
            TaskSpec const main{.runs = Runs::main};
            std::vector<Id> boundaries; // every step of a level > 0 (groups' far fills)
            // level l's step after d (none: the coarse step's start), then its finer levels' two,
            //  its far part (splits) alongside them
            std::function<Id(std::size_t, Id, bool)> level_step
                = [&](std::size_t const l, Id const d, bool const has_dep) {
                      bool const split = splits(l);
                      TaskSpec const work_spec{.group = two and l == 0 ? std::size_t{1} : 0};
                      auto e = b.step(split ? near[l] : levels[l].cost, work_spec, fine, main, d,
                                      has_dep);
                      if (l > 0)
                          boundaries.push_back(e);
                      if (l + 1 < levels.size())
                          for (int j = 0; j < 2; ++j)
                              e = level_step(l + 1, e, true);
                      if (!split)
                          return e;
                      auto const p = far_priority(l);
                      TaskSpec const far_work{.priority = p, .group = work_spec.group};
                      TaskSpec const far_fill{.priority = p};
                      TaskSpec const far_main{.priority = p, .runs = Runs::main};
                      std::vector<Id> after; // groups: a far fill after the next finer step's end
                      if (two and !boundaries.empty())
                          for (std::size_t s = 0; s < a.stages.size(); ++s) // its share, rounded up
                              after.push_back(
                                  boundaries[((s + 1) * boundaries.size() + a.stages.size() - 1)
                                                 / a.stages.size()
                                             - 1]);
                      auto const f = b.step(far[l], far_work, far_fill, far_main, d, has_dep,
                                            after.empty() ? nullptr : &after);
                      return b.add(0, fine, {e, f});
                  };
            auto const end = b.add(0, main, {level_step(0, 0, false)});
            bound          = b.finish[end];
            work           = b.work;
            serial         = b.serial;
            tasks          = b.graph.size();
            auto const t0  = Clock::now();
            auto const r   = executor.submit(std::move(b.graph));
            executor.wait(r);
            seconds.push_back(std::chrono::duration<double>(Clock::now() - t0).count() / a.scale);
        }
        std::ranges::sort(seconds);
        // handing out a task takes microseconds under the executor's lock: shorter tasks time it,
        //  not the schedule
        if (auto const mean = work * a.scale / static_cast<double>(tasks); mean < 1e-4)
            std::fprintf(stderr, "%s: tasks %.1f us on average, raise --scale\n", name.c_str(),
                         mean * 1e6);
        auto const t       = seconds[seconds.size() / 2];
        auto const workers = static_cast<double>(two ? a.groups[0] + a.groups[1] : a.threads);
        std::printf("%-9s step %8.3f s  busy %5.1f%%  critical path %8.3f s  work/threads %8.3f "
                    "s  main %7.3f s\n",
                    name.c_str(), t, 100 * (work - serial) / (t * workers), bound,
                    (work - serial) / workers, serial);
    }
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        auto const a = parse(argc, argv);
        if (a.dim == 2)
            run<2>(a);
        else if (a.dim == 3)
            run<3>(a);
        else
            throw std::invalid_argument("step: --dim 2 or 3");
    }
    catch (std::exception const& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
