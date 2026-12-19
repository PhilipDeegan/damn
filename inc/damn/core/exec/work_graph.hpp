#ifndef DAMN_CORE_EXEC_WORK_GRAPH_HPP
#define DAMN_CORE_EXEC_WORK_GRAPH_HPP

// WorkGraph: uneven work over boxes of cells (a weight a cell, each box its own storage) as one
// task graph on the graph workers. Boxes heavier than a worker's share are cut into items with
// remainders between them; a piece runs once every earlier piece it could write over with is done,
// on the thread finishing the last of them, so no barrier. doc/core/exec/work_graph.md

#include "damn/core/geometry/box.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/limits.hpp"
#include "mkn/kul/span.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <queue>
#include <span>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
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

// how a heavy box is cut: slabs across one axis, or blocks across every axis
enum class Cut : std::uint8_t { slabs, blocks };

struct WorkGraphSetup
{
    Extent extent{};
    Separation separation = Separation::node;
    CacheLine line{};
    Cut cut              = Cut::slabs;
    std::size_t axis     = 0; // slabs: the axis cut
    double items_a_share = 2; // a box over a worker's share of the weight: items a share
};

// graph threads [first, first + count), numbered from 1 (0: a run's calling thread): the ones a
//  run takes beside its caller. Clipped to the threads started
struct WorkerRange
{
    std::size_t first = 1;
    std::size_t count = mkn::kul::max_v<std::size_t>;
};

// the workers graphs run on: the calling thread (worker 0) and threads started once, each waiting
//  at a condition variable between runs. init_graph(n) starts n threads; without it graphs run on
//  the calling thread alone. A run takes the calling thread's range (WorkersScope; all by
//  default): runs from different threads over disjoint ranges go at once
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

    void start(std::size_t threads); // throws std::logic_error while a run is in flight
    // the threads started and the calling thread
    MKN_KUL_FN_SIG_RET std::size_t all() const { return threads_.size() + 1; }
    // a run's workers from this thread: its range's threads and itself
    MKN_KUL_FN_SIG_RET std::size_t size() const { return clipped_(range()).count + 1; }

    // the calling thread's range (WorkersScope)
    static WorkerRange& range()
    {
        static thread_local WorkerRange current{};
        return current;
    }

    // job(context, w) for every worker w of the calling thread's range, the calling thread w = 0;
    //  returns once all have. A run over a thread another run holds, or from inside a job, throws
    //  std::logic_error instead of corrupting the one in flight
    void operator()(Job_t job, void* context);

private:
    struct Batch // a run's: its threads count down
    {
        std::size_t remaining = 0;
    };
    struct Slot // a thread's
    {
        std::uint64_t generation = 0;
        Job_t job                = nullptr;
        void* context            = nullptr;
        Batch* batch             = nullptr;
        std::size_t worker       = 0; // its index in the run
        bool busy                = false;
    };

    void stop();
    WorkerRange clipped_(WorkerRange const r) const
    {
        auto const n     = threads_.size();
        auto const first = mkn::kul::max_of(r.first, std::size_t{1});
        if (first > n)
            return {first, 0};
        return {first, mkn::kul::min_of(r.count, n - first + 1)};
    }
    static bool& in_run_() // the calling thread runs a job (a worker's, or a run's caller)
    {
        static thread_local bool running = false;
        return running;
    }

    std::mutex mutex_;
    std::condition_variable work_, done_;
    bool stopping_    = false;
    std::size_t runs_ = 0;    // in flight
    std::vector<Slot> slots_; // slots_[t - 1]: thread t's
    std::vector<std::thread> threads_;
};

// the graph threads runs from this thread take while it lives (the previous range after)
struct WorkersScope
{
    explicit WorkersScope(WorkerRange const r)
        : was{GraphWorkers::range()}
    {
        GraphWorkers::range() = r;
    }
    ~WorkersScope() { GraphWorkers::range() = was; }
    WorkersScope(WorkersScope const&)            = delete;
    WorkersScope& operator=(WorkersScope const&) = delete;

    WorkerRange was;
};

inline void init_graph(std::size_t const threads)
{
    GraphWorkers::INSTANCE().start(threads);
}

// Allocator_t: where its buffers come from (rebound to each buffer's values)
template<std::size_t dim, typename Allocator_t = std::allocator<std::byte>>
struct WorkGraph
{
    template<typename T>
    using Vector_t
        = std::vector<T, typename std::allocator_traits<Allocator_t>::template rebind_alloc<T>>;

    using Box_t = Box<int, dim>;

    struct Piece
    {
        std::size_t box = 0;
        Box_t cells{};
        double weight     = 0;
        std::uint8_t gaps = 0; // axes on which it is a remainder: 0 an item
    };

    // pieces of every box, and what each waits for: weights[p] is a weight a cell of boxes[p],
    //  C order (the last axis contiguous). Each box its own storage: pieces of different boxes
    //  never wait for each other
    void build(std::span<Box_t const> boxes, std::span<std::span<double const> const> weights,
               WorkGraphSetup const& setup, std::size_t workers = GraphWorkers::INSTANCE().size());

    // the same over boxes in groups sharing storage (a patch's tiles over its fields): weights'
    //  level 0 the groups, level 1 a leaf a box (boxes in leaf order), its weights a cell. Pieces
    //  of a group's boxes are ordered where they meet, as one box's are
    template<typename Size_t>
    void build(std::span<Box_t const> boxes,
               mkn::kul::NestedSpanSet<double const, 2, Size_t> const& weights,
               WorkGraphSetup const& setup, std::size_t workers = GraphWorkers::INSTANCE().size());

    // fn(box, cells) for every piece, on the graph workers; rethrows the first exception after
    //  every piece has been taken
    void run(auto&& fn);

    Vector_t<Piece> pieces;
    Vector_t<std::uint32_t> waits;      // a piece's earlier pieces
    Vector_t<std::uint32_t> after_from; // a piece's later pieces: after[after_from[i] ..
    Vector_t<std::uint32_t> after;      //  after_from[i + 1])
    Vector_t<std::uint32_t> first;      // the pieces waiting for nothing, a heap

private:
    struct Segment
    {
        int first = 0, count = 0;
        bool gap = false;
    };

    // box b's pieces: weight its cells' sum, items how many it is cut in (1: one piece)
    void cut_box(std::size_t b, Box_t const& box, std::span<double const> weights, double weight,
                 std::size_t items, WorkGraphSetup const& setup);
    void order(std::size_t from, WorkGraphSetup const& setup);
    // group(g): group g's boxes [first, last); weight(b): box b's weights a cell
    void build_(std::span<Box_t const> boxes, std::size_t groups, auto const& group,
                auto const& weight, WorkGraphSetup const& setup, std::size_t workers);

    // reused from build to build
    std::array<Vector_t<Segment>, dim> segments_{};
    Vector_t<double> marginal_, before_;
    std::array<Vector_t<std::size_t>, dim> segment_of_{};
    Vector_t<std::array<std::uint32_t, 2>> edges_; // {earlier, later}: one list, so only their
                                                   //  total sizes it, not which piece has them
    Vector_t<std::uint32_t> counters_;             // a run's, atomic_ref'd: never shrunk
    static_assert(std::atomic_ref<std::uint32_t>::required_alignment <= alignof(std::uint32_t));
    Vector_t<std::uint32_t> ready_; // a heap, the heaviest on top

    auto lighter() const
    {
        return [this](auto const a, auto const b) { return pieces[a].weight < pieces[b].weight; };
    }
};

// cells between two pieces running at once, along an axis: their windows (cells and reach) apart,
//  and along the contiguous axis for line separation a line apart at any alignment
inline int gap_cells(WorkGraphSetup const& setup, bool const contiguous)
{
    int const reach = setup.extent.reach();
    if (setup.separation == Separation::line and contiguous)
        return setup.line.values() + reach - 1;
    return reach;
}

// the cells [0, marginal.size()) cut in items of near equal weight, a gap between neighbours, every
//  item at least min_item long: false if they do not fit
inline bool cut_axis(std::span<double const> const marginal, std::size_t const items, int const gap,
                     int const min_item, auto& before, auto& out)
{
    int const n = static_cast<int>(marginal.size()), k = static_cast<int>(items);
    int const shortest = mkn::kul::max_of(1, min_item);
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
            end                = mkn::kul::min_of(mkn::kul::max_of(cut - gap / 2, at + shortest),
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
    {
        std::lock_guard<std::mutex> lock{mutex_};
        if (runs_ > 0)
            throw std::logic_error{"GraphWorkers: start during a run"};
    }
    stop();
    stopping_ = false;
    slots_.assign(threads, Slot{});
    threads_.reserve(threads);
    for (std::size_t t = 1; t <= threads; ++t)
        threads_.emplace_back([this, t] {
            in_run_()          = true; // a job's own runs would wait on threads held: they throw
            std::uint64_t seen = 0;
            while (true)
            {
                Slot slot;
                {
                    std::unique_lock<std::mutex> lock{mutex_};
                    work_.wait(lock, [&] { return stopping_ or slots_[t - 1].generation != seen; });
                    if (stopping_)
                        return;
                    slot = slots_[t - 1];
                    seen = slot.generation;
                }
                slot.job(slot.context, slot.worker);
                std::lock_guard<std::mutex> lock{mutex_}; // its slot the run's until it ends
                if (--slot.batch->remaining == 0)
                    done_.notify_all();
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
    if (in_run_())
        throw std::logic_error{"GraphWorkers: a run from inside a job, runs do not nest"};
    auto const r = clipped_(range());
    Batch batch{r.count};
    {
        std::lock_guard<std::mutex> lock{mutex_};
        for (std::size_t t = r.first; t < r.first + r.count; ++t)
            if (slots_[t - 1].busy)
                throw std::logic_error{"GraphWorkers: a thread of this run is another's, runs "
                                       "from different threads take disjoint ranges"};
        for (std::size_t t = r.first, w = 1; t < r.first + r.count; ++t, ++w)
        {
            auto& slot = slots_[t - 1];
            slot       = {slot.generation + 1, job, context, &batch, w, true};
        }
        ++runs_;
    }
    work_.notify_all();
    in_run_() = true;
    // on any exit: the caller's flag back, every thread's countdown waited for, then the run's
    //  threads free together (a range overlapping a run throws until that run ends)
    struct Done
    {
        GraphWorkers& self;
        Batch& batch;
        WorkerRange r;
        ~Done()
        {
            in_run_() = false;
            std::unique_lock<std::mutex> lock{self.mutex_};
            self.done_.wait(lock, [&] { return batch.remaining == 0; });
            for (std::size_t t = r.first; t < r.first + r.count; ++t)
                self.slots_[t - 1].busy = false;
            --self.runs_;
        }
    } done{*this, batch, r};
    job(context, 0);
}


template<std::size_t dim, typename Allocator_t>
void WorkGraph<dim, Allocator_t>::build(std::span<Box_t const> const boxes,
                                        std::span<std::span<double const> const> const weights,
                                        WorkGraphSetup const& setup, std::size_t const workers)
{
    assert(boxes.size() == weights.size());
    build_(
        boxes, boxes.size(),
        [](std::size_t const g) { return std::pair<std::size_t, std::size_t>{g, g + 1}; },
        [&](std::size_t const b) { return weights[b]; }, setup, workers);
}

template<std::size_t dim, typename Allocator_t>
template<typename Size_t>
void WorkGraph<dim, Allocator_t>::build(
    std::span<Box_t const> const boxes,
    mkn::kul::NestedSpanSet<double const, 2, Size_t> const& weights, WorkGraphSetup const& setup,
    std::size_t const workers)
{
    auto const& layout = weights.layout();
    assert(boxes.size() == layout.nodes(1));
    build_(
        boxes, layout.nodes(0), [&](std::size_t const g) { return layout.children(0, g); },
        [&](std::size_t const b) {
            auto const leaf = weights.span(1, b);
            return std::span<double const>{leaf.data(), static_cast<std::size_t>(leaf.size())};
        },
        setup, workers);
}

template<std::size_t dim, typename Allocator_t>
void WorkGraph<dim, Allocator_t>::build_(std::span<Box_t const> const boxes,
                                         std::size_t const groups, auto const& group,
                                         auto const& weight, WorkGraphSetup const& setup,
                                         std::size_t const workers)
{
    pieces.clear(), first.clear(), edges_.clear();
    double total = 0;
    for (std::size_t b = 0; b < boxes.size(); ++b)
        for (double const v : weight(b))
            total += v;
    double const share = total / static_cast<double>(mkn::kul::max_of<std::size_t>(1, workers));
    for (std::size_t g = 0; g < groups; ++g)
    {
        auto const [lo, hi]    = group(g);
        std::size_t const from = pieces.size(); // the group's pieces, ordered together
        for (std::size_t b = lo; b < hi; ++b)
        {
            auto const w_b = weight(b);
            assert(w_b.size() == boxes[b].size());
            double w = 0;
            for (double const v : w_b)
                w += v;
            std::size_t const items
                = workers > 1 and w > share
                      ? static_cast<std::size_t>(std::ceil(setup.items_a_share * w / share))
                      : 1;
            cut_box(b, boxes[b], w_b, w, items, setup);
        }
        order(from, setup);
    }

    // edges_ to after (CSR) by counting, each piece's in the order found; waits counted
    waits.assign(pieces.size(), 0);
    after_from.assign(pieces.size() + 1, 0);
    for (auto const& [i, j] : edges_)
        ++after_from[i + 1], ++waits[j];
    for (std::size_t i = 0; i < pieces.size(); ++i)
        after_from[i + 1] += after_from[i];
    after.resize(edges_.size());
    for (auto const& [i, j] : edges_)
        after[after_from[i]++] = j; // after_from[i]: piece i's end, then shifted back
    for (std::size_t i = pieces.size(); i > 0; --i)
        after_from[i] = after_from[i - 1];
    after_from[0] = 0;
    for (std::uint32_t i = 0; i < pieces.size(); ++i)
        if (waits[i] == 0)
            first.push_back(i);
    std::make_heap(first.begin(), first.end(), lighter());
    if (counters_.size() < pieces.size())
        counters_.resize(pieces.size());
    ready_.reserve(pieces.size());
}

template<std::size_t dim, typename Allocator_t>
void WorkGraph<dim, Allocator_t>::cut_box(std::size_t const b, Box_t const& box,
                                          std::span<double const> const weights,
                                          double const weight, std::size_t const items,
                                          WorkGraphSetup const& setup)
{
    auto const shape = box.shape();
    // fn(c, index) for every cell c, C order: its index on each axis counted, not divided out
    auto const each_cell = [&](auto&& fn) {
        std::array<std::size_t, dim> index{};
        for (std::size_t c = 0; c < weights.size(); ++c)
        {
            fn(c, index);
            for (std::size_t a = dim; a-- > 0;)
            {
                if (++index[a] < static_cast<std::size_t>(shape[a]))
                    break;
                index[a] = 0;
            }
        }
    };

    // items an axis: slabs cut one axis; blocks add a cut to the axis with the longest items
    //  until there are enough
    std::array<std::size_t, dim> cuts{};
    cuts.fill(1);
    auto const fits = [&](std::size_t const a, std::size_t const k) {
        int const gap = gap_cells(setup, a == dim - 1);
        return static_cast<int>(k) * mkn::kul::max_of(1, gap) + static_cast<int>(k - 1) * gap
               <= shape[a];
    };
    if (items > 1 and setup.cut == Cut::slabs)
    {
        std::size_t const a = mkn::kul::min_of(setup.axis, dim - 1);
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

    if (std::ranges::all_of(cuts, [](auto const c) { return c == 1; }))
    { // one piece, its weight the box's: no pass over its cells
        pieces.push_back(Piece{b, box, weight, 0});
        return;
    }

    // each axis' segments from the weight along it (the other axes summed)
    for (std::size_t a = 0; a < dim; ++a)
    {
        auto& segs = segments_[a];
        if (cuts[a] > 1)
        {
            marginal_.assign(static_cast<std::size_t>(shape[a]), 0);
            each_cell(
                [&](std::size_t const c, auto const& index) { marginal_[index[a]] += weights[c]; });
            int const gap = gap_cells(setup, a == dim - 1);
            if (cut_axis(marginal_, cuts[a], gap, gap, before_, segs))
                continue;
        }
        segs.assign(1, Segment{0, shape[a], false});
    }

    // the pieces: every combination of one segment an axis, C order of the segments
    std::array<std::size_t, dim> index{};
    std::size_t const from = pieces.size();
    while (true)
    {
        Piece piece{b, box, 0, 0};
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
    for (std::size_t a = 0; a < dim; ++a)
    {
        segment_of_[a].resize(static_cast<std::size_t>(shape[a]));
        for (std::size_t s = 0; s < segments_[a].size(); ++s)
            for (int i = 0; i < segments_[a][s].count; ++i)
                segment_of_[a][static_cast<std::size_t>(segments_[a][s].first + i)] = s;
    }
    each_cell([&](std::size_t const c, auto const& index) {
        std::size_t piece = 0;
        for (std::size_t a = 0; a < dim; ++a)
            piece = piece * segments_[a].size() + segment_of_[a][index[a]];
        pieces[from + piece].weight += weights[c];
    });
}

// within a box, every two pieces whose windows meet (sharing a node, or a line for line
//  separation) are ordered: fewer remainder axes first, then the earlier piece. Items never meet
//  when cut right, so they wait for nothing; any geometry stays safe, a wrong one only serialises
template<std::size_t dim, typename Allocator_t>
void WorkGraph<dim, Allocator_t>::order(std::size_t const from, WorkGraphSetup const& setup)
{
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
                auto const a = static_cast<std::uint32_t>(i), b = static_cast<std::uint32_t>(j);
                edges_.push_back(i_first ? std::array{a, b} : std::array{b, a});
            }
}

template<std::size_t dim, typename Allocator_t>
void WorkGraph<dim, Allocator_t>::run(auto&& fn)
{
    using Fn_t                   = std::remove_reference_t<decltype(fn)>;
    std::uint32_t constexpr none = mkn::kul::max_v<std::uint32_t>;
    for (std::size_t i = 0; i < pieces.size(); ++i)
        counters_[i] = waits[i];               // before the workers are released
    ready_.assign(first.begin(), first.end()); // a heap already

    struct Run
    {
        WorkGraph& graph;
        Fn_t& fn;
        std::mutex mutex{};
        std::atomic<std::size_t> remaining{0};
        std::exception_ptr error{};

        std::uint32_t take()
        {
            std::lock_guard<std::mutex> lock{mutex};
            if (graph.ready_.empty())
                return none;
            std::pop_heap(graph.ready_.begin(), graph.ready_.end(), graph.lighter());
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
                        fn(piece.box, piece.cells);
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
                            std::atomic_ref{graph.counters_[j]}.fetch_sub(1,
                                                                          std::memory_order_acq_rel)
                            == 1)
                        {
                            if (next == none)
                                next = j;
                            else
                            {
                                std::lock_guard<std::mutex> lock{mutex};
                                graph.ready_.push_back(j);
                                std::push_heap(graph.ready_.begin(), graph.ready_.end(),
                                               graph.lighter());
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

#endif /* DAMN_CORE_EXEC_WORK_GRAPH_HPP */
