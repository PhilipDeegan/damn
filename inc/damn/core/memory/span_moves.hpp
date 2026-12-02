#ifndef DAMN_CORE_MEMORY_SPAN_MOVES_HPP
#define DAMN_CORE_MEMORY_SPAN_MOVES_HPP

// spans of values moved (a level's memory on regrid): staging for values in flight, in swap space
//  when given (memory nothing reads meanwhile), else a block of its own; span moves ordered so no
//  value is overwritten before it moved: doc/core/memory/span_moves.md

#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/vector.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/span.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace damn::core::mem
{
// from's values end in to: the same size
template<typename T>
struct SpanMove
{
    mkn::kul::Span<T> from, to;
};

// spans taken in turn from swap's spans (first fit: memory nothing reads meanwhile, apart from
//  the values moved), else from blocks of their own: one per take that fits nowhere, or one for all
//  of a take_all's that do not. Each span starts align bytes aligned (default_align: the memory's),
//  a staged span the patch slice it stands for. Raw values: trivially copyable, copied as bytes on
//  the device too
template<typename T, AllocationSpec spec = {}>
class SwapSpace
{
    static_assert(std::is_trivially_copyable_v<T>, "SwapSpace: values copied as bytes");

public:
    explicit SwapSpace(mkn::kul::SpanSet<T> const& swap = {},
                       std::size_t const align          = default_align(spec))
        : align_{(std::max)(align, sizeof(T))} // at least the values' own
    {
        if (align_ % sizeof(T))
            throw std::invalid_argument("SwapSpace: align not a whole number of values");
        for (auto const& span : swap)
            free_.push_back(span);
    }

    SwapSpace(SwapSpace const&)            = delete; // spans into its own blocks
    SwapSpace& operator=(SwapSpace const&) = delete;
    SwapSpace(SwapSpace&&)                 = default; // a list's nodes stay where they are
    SwapSpace& operator=(SwapSpace&&)      = default;

    MKN_KUL_FN_SIG_RET mkn::kul::Span<T> take(std::size_t const n)
    {
        if (auto const span = from_swap_(n))
            return *span;
        return {block_(n), n};
    }

    // spans of sizes, those fitting nowhere in the swap in one block
    MKN_KUL_FN_SIG_RET std::vector<mkn::kul::Span<T>>
    take_all(std::vector<std::size_t> const& sizes)
    {
        std::vector<mkn::kul::Span<T>> out(sizes.size());
        std::vector<std::size_t> missed;
        std::size_t total = 0;
        for (std::size_t i = 0; i < sizes.size(); ++i)
            if (auto const span = from_swap_(sizes[i]))
                out[i] = *span;
            else
                missed.push_back(i), total += aligned_(sizes[i]);
        if (!missed.empty())
        {
            auto* at = block_(total);
            for (auto const i : missed)
                out[i] = {at, sizes[i]}, at += aligned_(sizes[i]);
        }
        return out;
    }

    // whether a take allocated: the swap was too small, or there was none
    MKN_KUL_FN_SIG_RET bool allocated() const { return !owned_.empty(); }

private:
    // n values and what is left to the next align boundary after them
    std::size_t aligned_(std::size_t const n) const
    {
        auto const values = align_ / sizeof(T);
        return (n + values - 1) / values * values;
    }

    // values from p to its next align boundary: none when not a whole number of values
    std::optional<std::size_t> skip_(T const* const p) const
    {
        auto const bytes = (align_ - reinterpret_cast<std::uintptr_t>(p) % align_) % align_;
        if (bytes % sizeof(T))
            return std::nullopt;
        return bytes / sizeof(T);
    }

    // first fit from a swap span's first aligned value
    std::optional<mkn::kul::Span<T>> from_swap_(std::size_t const n)
    {
        for (auto& span : free_)
        {
            auto const skip = skip_(span.data());
            if (!skip or span.size() < *skip or span.size() - *skip < n)
                continue;
            mkn::kul::Span<T> const taken{span.data() + *skip, n};
            auto const used = (std::min)(span.size(), *skip + aligned_(n));
            span            = mkn::kul::Span<T>{span.data() + used, span.size() - used};
            return taken;
        }
        return std::nullopt;
    }
    // a block of its own: over by align, its first aligned value returned (whatever the allocator
    //  aligns to)
    T* block_(std::size_t const n)
    {
        auto& block = owned_.emplace_back();
        block.resize(n + align_ / sizeof(T), /*copy=*/false);
        auto const skip = skip_(block.data());
        if (!skip)
            throw std::runtime_error("SwapSpace: a block not aligned to its values");
        return block.data() + *skip;
    }

    std::size_t align_;

    std::vector<mkn::kul::Span<T>> free_;
    std::list<damn::Vector<T, spec>> owned_; // a list: blocks stay where they are
};

// spans of sizes for values in flight, from swap (SwapSpace::take_all: at most one block); moved,
//  not copied (its spans may be into its own block)
template<typename T, AllocationSpec spec = {}>
class Staging
{
public:
    Staging(std::vector<std::size_t> const& sizes, mkn::kul::SpanSet<T> const& swap = {},
            std::size_t const align = default_align(spec))
        : space_{swap, align}
        , spans_{space_.take_all(sizes)}
    {
    }

    MKN_KUL_FN_SIG_RET mkn::kul::Span<T> operator[](std::size_t const i) const { return spans_[i]; }
    MKN_KUL_FN_SIG_RET std::size_t size() const { return spans_.size(); }
    MKN_KUL_FN_SIG_RET bool allocated() const { return space_.allocated(); }

private:
    SwapSpace<T, spec> space_;
    std::vector<mkn::kul::Span<T>> spans_;
};

namespace detail
{
    template<typename T>
    bool overlap(mkn::kul::Span<T> const& a, mkn::kul::Span<T> const& b)
    {
        auto const a0 = reinterpret_cast<std::uintptr_t>(a.data());
        auto const b0 = reinterpret_cast<std::uintptr_t>(b.data());
        return a.size() and b.size() and a0 < b0 + b.size() * sizeof(T)
               and b0 < a0 + a.size() * sizeof(T);
    }
} // namespace detail

namespace detail
{
    // a wave's moves, none in another's way, on the host: non overlapping moves cut into chunks
    //  (destination edges on cache lines: no line written by two threads), a move overlapping
    //  itself one memmove, the chunks spread over every thread of the pools (serial with one, or
    //  a wave too small to pay for it)
    template<typename T>
    void host_wave(std::vector<SpanMove<T>> const& wave)
    {
        static constexpr std::size_t line = 64, min_chunk = std::size_t{64} << 10; // bytes
        struct Chunk
        {
            std::byte* to;
            std::byte const* from;
            std::size_t bytes;
            bool overlapping;
        };
        static thread_local std::vector<Chunk> chunks_; // the calling thread's
        auto& chunks = chunks_;                         // the pool's threads read this one
        chunks.clear();
        std::size_t total = 0;
        for (auto const& m : wave)
            total += m.to.size() * sizeof(T);
        auto const workers = ThreadPool::n_pools * ThreadPool::threads_per_pool;
        auto const target
            = (std::max)(min_chunk, (total / (std::max)(workers, std::size_t{1})) / line * line);
        for (auto const& m : wave)
        {
            auto* to         = reinterpret_cast<std::byte*>(m.to.data());
            auto const* from = reinterpret_cast<std::byte const*>(m.from.data());
            auto const bytes = m.to.size() * sizeof(T);
            if (overlap(m.from, m.to))
            {
                chunks.push_back({to, from, bytes, true});
                continue;
            }
            std::size_t at = 0;
            while (at < bytes)
            {
                // to the next cache line edge of the destination past target
                auto end = (std::min)(bytes, at + target);
                if (end < bytes)
                {
                    auto const addr = reinterpret_cast<std::uintptr_t>(to + end);
                    end             = (std::min)(bytes, end + (line - addr % line) % line);
                }
                chunks.push_back({to + at, from + at, end - at, false});
                at = end;
            }
        }
        auto const run = [](Chunk const& c) {
            if (c.overlapping)
                std::memmove(c.to, c.from, c.bytes);
            else
                std::memcpy(c.to, c.from, c.bytes);
        };
        if (workers < 2 or total < min_chunk * 2 or chunks.size() < 2)
        {
            for (auto const& c : chunks)
                run(c);
            return;
        }
        ThreadPool::INSTANCE().tile_exec(
            ThreadPool::n_pools, [](std::size_t const p) { return p; },
            [](auto) { return ThreadPool::threads_per_pool; },
            [&chunks, &run, workers](std::size_t const pool, std::size_t const t) {
                for (auto c = pool * ThreadPool::threads_per_pool + t; c < chunks.size();
                     c += workers)
                    run(chunks[c]);
            });
    }
} // namespace detail

// every move's values to its to, within one block or across blocks, no value overwritten before
//  it moved: a move waits while its to overlaps another waiting move's from; moves waiting on
//  each other (a cycle): the from of one a move waits on copied into swap (SwapSpace, apart from
//  every move's spans), which frees that move. Moves in waves, those waiting on nothing at once:
//  host memory on every thread of the pools (detail::host_wave; not from a pool task: pools do
//  not nest), device memory queued on the default stream (copy_async: ready for later work there,
//  the host after a sync); a move overlapping itself a memmove on the host, through swap on the
//  device
template<typename T, AllocationSpec spec = {}>
void move_spans(std::vector<SpanMove<T>> moves, mkn::kul::SpanSet<T> const& swap = {})
{
    static constexpr bool host = VectorOps<spec.type>::host;
    SwapSpace<T, spec> space{swap, sizeof(T)}; // temporaries, copied back: packed
    std::erase_if(moves, [](auto const& m) { return m.from.data() == m.to.data(); });

    auto const device_move = [&](SpanMove<T> const& m) {
        if (!detail::overlap(m.from, m.to))
            return copy_async<spec>(m.to.data(), m.from.data(), m.to.size());
        auto const tmp = space.take(m.to.size());
        copy_async<spec>(tmp.data(), m.from.data(), tmp.size());
        copy_async<spec>(m.to.data(), tmp.data(), tmp.size());
    };

    std::vector<SpanMove<T>> wave;
    while (!moves.empty())
    {
        wave.clear();
        for (std::size_t i = 0; i < moves.size();)
        {
            bool waits = false;
            for (std::size_t k = 0; k < moves.size() and !waits; ++k)
                waits = k != i and detail::overlap(moves[i].to, moves[k].from);
            if (waits)
                ++i;
            else
            {
                wave.push_back(moves[i]);
                moves.erase(moves.begin() + static_cast<std::ptrdiff_t>(i));
            }
        }
        if (!wave.empty())
        {
            if constexpr (host)
                detail::host_wave(wave);
            else
                for (auto const& m : wave)
                    device_move(m);
            continue;
        }
        // every move waits: a from some move waits on out of its way (in swap, no to overlaps it
        //  again), so each staging frees a move
        for (auto& m : moves)
            if (std::ranges::any_of(moves, [&](auto const& k) {
                    return &k != &m and detail::overlap(k.to, m.from);
                }))
            {
                auto const tmp = space.take(m.from.size());
                copy_async<spec>(tmp.data(), m.from.data(), tmp.size());
                m.from = tmp;
                break;
            }
    }
    if constexpr (!host) // queued copies may read blocks of space's own: done before freed
    {
        if (space.allocated())
        {
            DAMN_WITH_MKN_GPU(mkn::gpu::sync());
        }
    }
}

} // namespace damn::core::mem

#endif // DAMN_CORE_MEMORY_SPAN_MOVES_HPP
