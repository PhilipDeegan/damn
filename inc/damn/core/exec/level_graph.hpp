#ifndef DAMN_CORE_EXEC_LEVEL_GRAPH_HPP
#define DAMN_CORE_EXEC_LEVEL_GRAPH_HPP

// LevelGraph: work over a level's patches (a weight a cell, each patch its own storage) as one
// task graph on the graph workers. Patches heavier than a worker's share are cut into items with
// remainders between them; a piece runs once every earlier piece it could write over with is done,
// on the thread finishing the last of them, so no barrier. doc/core/exec/level_graph.md

#include "damn/core/geometry/box.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <type_traits>
#include <vector>

namespace damn::core
{
// what work on a cell writes beyond it, along every axis: nothing (point), or a stencil of lo cells
//  before it and hi after
struct Extent
{
    int lo = 0, hi = 0;

    static constexpr Extent point() { return {}; }
    static constexpr Extent stencil(int const lo, int const hi) { return {lo, hi}; }
    MKN_KUL_FN_SIG_RET constexpr int reach() const { return lo + hi; }
};

// what pieces running at once must not share: a node, or a cache line along the contiguous (last)
//  axis. Rows along other axes are assumed padded to whole lines
enum class Separation : std::uint8_t { node, line };

struct CacheLine
{
    std::size_t bytes       = 64; // 128 on some machines
    std::size_t value_bytes = 8;

    MKN_KUL_FN_SIG_RET constexpr int values() const
    {
        return static_cast<int>(bytes / value_bytes);
    }
};

// how a heavy patch is cut: slabs across one axis, or blocks across every axis
enum class Cut : std::uint8_t { slabs, blocks };

struct LevelGraphSetup
{
    Extent extent{};
    Separation separation = Separation::node;
    CacheLine line{};
    Cut cut              = Cut::slabs;
    std::size_t axis     = 0; // slabs: the axis cut
    double items_a_share = 2; // a patch over a worker's share of the weight: items a share
};

// the workers graphs run on: the calling thread (worker 0) and threads started once, waiting at a
//  condition variable between runs. init_graph(n) starts n threads; without it graphs run on the
//  calling thread alone
struct GraphWorkers
{
    using Job_t = void (*)(void* context, std::size_t worker);

    static GraphWorkers& INSTANCE()
    {
        static GraphWorkers workers;
        return workers;
    }

    GraphWorkers()                               = default;
    GraphWorkers(GraphWorkers const&)            = delete;
    GraphWorkers& operator=(GraphWorkers const&) = delete;
    ~GraphWorkers() { stop(); }

    void start(std::size_t threads); // only while no run is in flight
    MKN_KUL_FN_SIG_RET std::size_t size() const { return threads_.size() + 1; }

    // job(context, w) for every worker w, the calling thread w = 0; returns once all have
    void operator()(Job_t job, void* context);

private:
    void stop();

    std::mutex mutex_;
    std::condition_variable work_, done_;
    std::uint64_t generation_ = 0;
    std::size_t remaining_    = 0;
    bool stopping_            = false;
    Job_t job_                = nullptr;
    void* context_            = nullptr;
    std::vector<std::thread> threads_;
};

inline void init_graph(std::size_t const threads)
{
    GraphWorkers::INSTANCE().start(threads);
}

template<std::size_t dim>
struct LevelGraph
{
    using Box_t = Box<int, dim>;

    struct Piece
    {
        std::size_t patch = 0;
        Box_t cells{};
        double weight     = 0;
        std::uint8_t gaps = 0; // axes on which it is a remainder: 0 an item
    };

    // pieces of every patch, and what each waits for: weights[p] is a weight a cell of boxes[p],
    //  C order (the last axis contiguous)
    void build(std::span<Box_t const> boxes, std::span<std::span<double const> const> weights,
               LevelGraphSetup const& setup, std::size_t workers = GraphWorkers::INSTANCE().size());

    // fn(patch, cells) for every piece, on the graph workers; rethrows the first exception after
    //  every piece has been taken
    void run(auto&& fn);

    std::vector<Piece> pieces;
    std::vector<std::uint32_t> waits;      // a piece's earlier pieces
    std::vector<std::uint32_t> after_from; // a piece's later pieces: after[after_from[i] ..
    std::vector<std::uint32_t> after;      //  after_from[i + 1])
    std::vector<std::uint32_t> first;      // the pieces waiting for nothing, the heaviest last

private:
    struct Segment
    {
        int first = 0, count = 0;
        bool gap = false;
    };

    void cut_patch(std::size_t patch, Box_t const& box, std::span<double const> weights,
                   std::size_t items, LevelGraphSetup const& setup);
    void order(std::size_t from, LevelGraphSetup const& setup);

    // reused from build to build
    std::array<std::vector<Segment>, dim> segments_{};
    std::vector<double> marginal_;
    std::vector<std::vector<std::uint32_t>> later_;
    std::unique_ptr<std::atomic<std::uint32_t>[]> counters_;
    std::size_t counters_size_ = 0;
    std::vector<std::uint32_t> ready_;
};

// cells between two pieces running at once, along an axis: their windows (cells and reach) apart,
//  and along the contiguous axis for line separation a line apart at any alignment
inline int gap_cells(LevelGraphSetup const& setup, bool const contiguous)
{
    int const reach = setup.extent.reach();
    if (setup.separation == Separation::line and contiguous)
        return setup.line.values() + reach - 1;
    return reach;
}

// the cells [0, marginal.size()) cut in items of near equal weight, a gap between neighbours, every
//  item at least min_item long: false if they do not fit
inline bool cut_axis(std::span<double const> const marginal, std::size_t const items, int const gap,
                     int const min_item, std::vector<double>& before, auto& out)
{
    int const n = static_cast<int>(marginal.size()), k = static_cast<int>(items);
    int const shortest = std::max(1, min_item);
    out.clear();
    if (k < 2 or n - (k - 1) * gap < k * shortest)
        return false;
    before.assign(n + 1, 0);
    for (int i = 0; i < n; ++i)
        before[i + 1] = before[i] + marginal[i];
    int at = 0;
    for (int i = 0; i < k; ++i)
    {
        int end = n;
        if (i + 1 < k) // where the weight before the gap's middle reaches the item's share
        {
            double const share = before[n] * (i + 1) / k;
            int const cut = static_cast<int>(std::lower_bound(before.begin(), before.end(), share)
                                             - before.begin());
            end           = std::min(std::max(cut - gap / 2, at + shortest),
                                     n - (k - 1 - i) * (gap + shortest));
        }
        if (end - at < shortest)
            return false;
        out.push_back({at, end - at, false});
        at = end;
        if (i + 1 < k and gap > 0) // a point extent: items touch, no remainder
            out.push_back({at, gap, true}), at += gap;
    }
    return true;
}

} // namespace damn::core


namespace damn::core
{
inline void GraphWorkers::start(std::size_t const threads)
{
    stop();
    stopping_ = false;
    threads_.reserve(threads);
    for (std::size_t t = 1; t <= threads; ++t)
        threads_.emplace_back([this, t] {
            std::uint64_t seen = 0;
            while (true)
            {
                Job_t job     = nullptr;
                void* context = nullptr;
                {
                    std::unique_lock<std::mutex> lock{mutex_};
                    work_.wait(lock, [&] { return stopping_ or generation_ != seen; });
                    if (stopping_)
                        return;
                    seen = generation_, job = job_, context = context_;
                }
                job(context, t);
                std::lock_guard<std::mutex> lock{mutex_};
                if (--remaining_ == 0)
                    done_.notify_one();
            }
        });
}

inline void GraphWorkers::stop()
{
    {
        std::lock_guard<std::mutex> lock{mutex_};
        stopping_ = true;
    }
    work_.notify_all();
    for (auto& t : threads_)
        t.join();
    threads_.clear();
}

inline void GraphWorkers::operator()(Job_t const job, void* const context)
{
    if (!threads_.empty())
    {
        {
            std::lock_guard<std::mutex> lock{mutex_};
            job_ = job, context_ = context, remaining_ = threads_.size();
            ++generation_;
        }
        work_.notify_all();
    }
    job(context, 0);
    std::unique_lock<std::mutex> lock{mutex_};
    done_.wait(lock, [&] { return remaining_ == 0; });
}


template<std::size_t dim>
void LevelGraph<dim>::build(std::span<Box_t const> const boxes,
                            std::span<std::span<double const> const> const weights,
                            LevelGraphSetup const& setup, std::size_t const workers)
{
    assert(boxes.size() == weights.size());
    pieces.clear(), first.clear();
    double total = 0;
    for (auto const& w : weights)
        for (double const v : w)
            total += v;
    double const share = total / static_cast<double>(std::max<std::size_t>(1, workers));
    for (std::size_t p = 0; p < boxes.size(); ++p)
    {
        assert(weights[p].size() == boxes[p].size());
        double w = 0;
        for (double const v : weights[p])
            w += v;
        std::size_t const items
            = workers > 1 and w > share
                  ? static_cast<std::size_t>(std::ceil(setup.items_a_share * w / share))
                  : 1;
        std::size_t const from = pieces.size();
        cut_patch(p, boxes[p], weights[p], items, setup);
        order(from, setup);
    }

    // later_ to after (CSR), waits counted
    waits.assign(pieces.size(), 0);
    after_from.assign(pieces.size() + 1, 0);
    after.clear();
    for (std::size_t i = 0; i < pieces.size(); ++i)
    {
        for (auto const j : later_[i])
            after.push_back(j), ++waits[j];
        after_from[i + 1] = static_cast<std::uint32_t>(after.size());
    }
    for (std::uint32_t i = 0; i < pieces.size(); ++i)
        if (waits[i] == 0)
            first.push_back(i);
    std::sort(first.begin(), first.end(),
              [&](auto const a, auto const b) { return pieces[a].weight < pieces[b].weight; });
    if (counters_size_ < pieces.size())
        counters_      = std::make_unique<std::atomic<std::uint32_t>[]>(pieces.size()),
        counters_size_ = pieces.size();
    ready_.reserve(pieces.size());
}

template<std::size_t dim>
void LevelGraph<dim>::cut_patch(std::size_t const patch, Box_t const& box,
                                std::span<double const> const weights, std::size_t const items,
                                LevelGraphSetup const& setup)
{
    auto const shape = box.shape();
    std::array<std::size_t, dim> stride{};
    stride[dim - 1] = 1;
    for (std::size_t a = dim - 1; a > 0; --a)
        stride[a - 1] = stride[a] * static_cast<std::size_t>(shape[a]);

    // items an axis: slabs cut one axis; blocks add a cut to the axis with the longest items
    //  until there are enough
    std::array<std::size_t, dim> cuts{};
    cuts.fill(1);
    auto const fits = [&](std::size_t const a, std::size_t const k) {
        int const gap = gap_cells(setup, a == dim - 1);
        return static_cast<int>(k) * std::max(1, gap) + static_cast<int>(k - 1) * gap <= shape[a];
    };
    if (items > 1 and setup.cut == Cut::slabs)
    {
        std::size_t const a = std::min(setup.axis, dim - 1);
        cuts[a]             = items;
        while (cuts[a] > 1 and !fits(a, cuts[a]))
            --cuts[a];
    }
    else if (items > 1)
        while (true)
        {
            std::size_t product = 1;
            for (auto const c : cuts)
                product *= c;
            if (product >= items)
                break;
            std::size_t best = dim;
            for (std::size_t a = 0; a < dim; ++a)
                if (fits(a, cuts[a] + 1)
                    and (best == dim
                         or shape[a] * static_cast<int>(cuts[best])
                                > shape[best] * static_cast<int>(cuts[a])))
                    best = a;
            if (best == dim)
                break;
            ++cuts[best];
        }

    // each axis' segments from the weight along it (the other axes summed)
    std::vector<double> before;
    for (std::size_t a = 0; a < dim; ++a)
    {
        auto& segs = segments_[a];
        if (cuts[a] > 1)
        {
            marginal_.assign(static_cast<std::size_t>(shape[a]), 0);
            for (std::size_t c = 0; c < weights.size(); ++c)
                marginal_[c / stride[a] % static_cast<std::size_t>(shape[a])] += weights[c];
            int const gap = gap_cells(setup, a == dim - 1);
            if (cut_axis(marginal_, cuts[a], gap, gap, before, segs))
                continue;
        }
        segs.assign(1, Segment{0, shape[a], false});
    }

    // the pieces: every combination of one segment an axis, C order of the segments
    std::array<std::size_t, dim> index{};
    std::size_t const from = pieces.size();
    while (true)
    {
        Piece piece{patch, box, 0, 0};
        for (std::size_t a = 0; a < dim; ++a)
        {
            auto const& s        = segments_[a][index[a]];
            piece.cells.lower[a] = box.lower[a] + s.first;
            piece.cells.upper[a] = box.lower[a] + s.first + s.count - 1;
            piece.gaps += s.gap;
        }
        pieces.push_back(piece);
        std::size_t a = dim;
        while (a > 0 and ++index[a - 1] == segments_[a - 1].size())
            index[--a] = 0;
        if (a == 0)
            break;
    }

    // their weights, one pass over the cells
    std::array<std::vector<std::size_t>, dim> segment_of{};
    for (std::size_t a = 0; a < dim; ++a)
    {
        segment_of[a].resize(static_cast<std::size_t>(shape[a]));
        for (std::size_t s = 0; s < segments_[a].size(); ++s)
            for (int i = 0; i < segments_[a][s].count; ++i)
                segment_of[a][static_cast<std::size_t>(segments_[a][s].first + i)] = s;
    }
    for (std::size_t c = 0; c < weights.size(); ++c)
    {
        std::size_t piece = 0;
        for (std::size_t a = 0; a < dim; ++a)
            piece = piece * segments_[a].size()
                    + segment_of[a][c / stride[a] % static_cast<std::size_t>(shape[a])];
        pieces[from + piece].weight += weights[c];
    }
}

// within a patch, every two pieces whose windows meet (sharing a node, or a line for line
//  separation) are ordered: fewer remainder axes first, then the earlier piece. Items never meet
//  when cut right, so they wait for nothing; any geometry stays safe, a wrong one only serialises
template<std::size_t dim>
void LevelGraph<dim>::order(std::size_t const from, LevelGraphSetup const& setup)
{
    later_.resize(pieces.size());
    for (std::size_t i = from; i < pieces.size(); ++i)
        later_[i].clear();
    int const lo = setup.extent.lo, hi = setup.extent.hi;
    int const line_extra = setup.separation == Separation::line ? setup.line.values() - 1 : 0;
    auto const meet      = [&](Box_t const& a, Box_t const& b) {
        for (std::size_t d = 0; d < dim; ++d)
        {
            int const extra = d == dim - 1 ? line_extra : 0; // any alignment: a line apart
            if (a.upper[d] + hi + extra < b.lower[d] - lo
                or b.upper[d] + hi + extra < a.lower[d] - lo)
                return false;
        }
        return true;
    };
    for (std::size_t i = from; i < pieces.size(); ++i)
        for (std::size_t j = i + 1; j < pieces.size(); ++j)
            if (meet(pieces[i].cells, pieces[j].cells))
            {
                bool const i_first = pieces[i].gaps <= pieces[j].gaps;
                later_[i_first ? i : j].push_back(static_cast<std::uint32_t>(i_first ? j : i));
            }
}

template<std::size_t dim>
void LevelGraph<dim>::run(auto&& fn)
{
    using Fn_t                   = std::remove_reference_t<decltype(fn)>;
    std::uint32_t constexpr none = std::numeric_limits<std::uint32_t>::max();
    for (std::size_t i = 0; i < pieces.size(); ++i)
        counters_[i].store(waits[i], std::memory_order_relaxed);
    ready_.assign(first.begin(), first.end());

    struct Run
    {
        LevelGraph& graph;
        Fn_t& fn;
        std::mutex mutex{};
        std::atomic<std::size_t> remaining{0};
        std::exception_ptr error{};

        std::uint32_t take()
        {
            std::lock_guard<std::mutex> lock{mutex};
            if (graph.ready_.empty())
                return none;
            auto const task = graph.ready_.back();
            graph.ready_.pop_back();
            return task;
        }
        void work()
        {
            while (true)
            {
                auto task = take();
                while (task == none and remaining.load(std::memory_order_acquire) > 0)
                    std::this_thread::yield(), task = take();
                if (task == none)
                    return;
                while (task != none) // a piece, then what it released, on this thread
                {
                    auto const& piece = graph.pieces[task];
                    try
                    {
                        fn(piece.patch, piece.cells);
                    }
                    catch (...)
                    {
                        std::lock_guard<std::mutex> lock{mutex};
                        if (!error)
                            error = std::current_exception();
                    }
                    auto next = none;
                    for (auto k = graph.after_from[task]; k < graph.after_from[task + 1]; ++k)
                        if (auto const j = graph.after[k];
                            graph.counters_[j].fetch_sub(1, std::memory_order_acq_rel) == 1)
                        {
                            if (next == none)
                                next = j;
                            else
                            {
                                std::lock_guard<std::mutex> lock{mutex};
                                graph.ready_.push_back(j);
                            }
                        }
                    remaining.fetch_sub(1, std::memory_order_acq_rel);
                    task = next;
                }
            }
        }
    } state{*this, fn};
    state.remaining.store(pieces.size(), std::memory_order_relaxed);
    GraphWorkers::INSTANCE()([](void* context, std::size_t) { static_cast<Run*>(context)->work(); },
                             &state);
    if (state.error)
        std::rethrow_exception(state.error);
}

} // namespace damn::core

#endif /* DAMN_CORE_EXEC_LEVEL_GRAPH_HPP */
