#ifndef DAMN_CORE_MEMORY_SPAN_MOVES_HPP
#define DAMN_CORE_MEMORY_SPAN_MOVES_HPP

// spans of values moved (a level's memory on regrid): staging for values in flight, in swap space
//  when given (memory nothing reads meanwhile), else a block of its own; span moves ordered so no
//  value is overwritten before it moved: doc/core/memory/span_moves.md

#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/vector.hpp"

#include "mkn/gpu.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/limits.hpp"
#include "mkn/kul/span.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::core::mem
{
// from's values end in to: the same size; from only read
template<typename T>
struct SpanMove
{
    mkn::kul::Span<T const> from;
    mkn::kul::Span<T> to;
};

} // namespace damn::core::mem

namespace damn::core::mem::detail
{
// spans taken in turn from swap's spans (first fit: memory nothing reads meanwhile, apart from
//  the values moved), else from blocks of their own: one per take that fits nowhere, or one for
//  all of a take_all's that do not. Each span starts align bytes aligned (default_align: the
//  memory's; at least the values' own alignment), a staged span the patch slice it stands for:
//  from the swap at its first value so aligned (a span with none is skipped), from a block of its
//  own always (bytes, the values created in them). Raw values: trivially copyable, copied as
//  bytes on the device too. Sizes padded past std::size_t: std::length_error
template<typename T, AllocationSpec spec = {}>
class SwapSpace
{
    static_assert(std::is_trivially_copyable_v<T>, "SwapSpace: values copied as bytes");

public:
    // nothing taken until operator()
    explicit SwapSpace(mkn::kul::SpanSet<T> swap = {},
                       std::size_t const align   = default_align(spec))
        : swap_{std::move(swap)}
        , align_{mkn::kul::max_of(align, alignof(T))} // at least the values' own
    {
        if (align_ % alignof(T))
            throw std::invalid_argument("SwapSpace: align not a multiple of the values'");
    }

    // the swap's spans free for takes, none taken
    SwapSpace& operator()()
    {
        free_.assign(swap_.begin(), swap_.end());
        return *this;
    }

    // what was queued through it done: a sync on the device, nothing on the host
    SwapSpace& join()
    {
        if constexpr (!VectorOps<spec.type>::host)
        {
            DAMN_WITH_MKN_GPU(mkn::gpu::sync());
        }
        return *this;
    }

    SwapSpace(SwapSpace const&)            = delete; // spans into its own blocks
    SwapSpace& operator=(SwapSpace const&) = delete;
    SwapSpace(SwapSpace&&)                 = default; // a list's nodes stay where they are
    SwapSpace& operator=(SwapSpace&&)      = default;

    MKN_KUL_FN_SIG_RET mkn::kul::Span<T> take(std::size_t const n)
    {
        if (auto const span = from_swap_(n))
            return *span;
        return {reinterpret_cast<T*>(block_(bytes_(n))), n};
    }

    // every one of a take_all's spans assigned before read: unset until then
    using Spans_t = damn::Vector<mkn::kul::Span<T>, AllocationSpec{Allocators::cpu, false}>;

    // spans of sizes, those fitting nowhere in the swap in one block
    MKN_KUL_FN_SIG_RET Spans_t take_all(std::vector<std::size_t> const& sizes)
    {
        Spans_t out;
        out.resize(sizes.size(), /*copy=*/false);
        std::vector<std::size_t> missed;
        std::size_t total = 0; // bytes, each span's start aligned
        for (std::size_t i = 0; i < sizes.size(); ++i)
            if (auto const span = from_swap_(sizes[i]))
                out[i] = *span;
            else
                missed.push_back(i), total = add_(total, padded_(bytes_(sizes[i])));
        if (!missed.empty())
        {
            auto* at = block_(total);
            for (auto const i : missed)
            {
                out[i] = {reinterpret_cast<T*>(at), sizes[i]};
                at += padded_(bytes_(sizes[i]));
            }
        }
        return out;
    }

    // whether a take allocated: the swap was too small, or there was none
    MKN_KUL_FN_SIG_RET bool allocated() const { return !owned_.empty(); }

private:
    // a + b, std::length_error past std::size_t
    static std::size_t add_(std::size_t const a, std::size_t const b)
    {
        if (b > mkn::kul::max_v<std::size_t> - a)
            throw std::length_error("SwapSpace: a size past std::size_t");
        return a + b;
    }
    static std::size_t bytes_(std::size_t const n)
    {
        if (n > mkn::kul::max_v<std::size_t> / sizeof(T))
            throw std::length_error("SwapSpace: a size past std::size_t");
        return n * sizeof(T);
    }
    // bytes up to the next align boundary after them
    std::size_t padded_(std::size_t const bytes) const
    {
        return add_(bytes, (align_ - bytes % align_) % align_);
    }

    // first fit from a swap span's first value aligned (stepping a value at a time: a span whose
    //  values never land on a boundary is skipped)
    std::optional<mkn::kul::Span<T>> from_swap_(std::size_t const n)
    {
        for (auto& span : free_)
        {
            auto const addr = reinterpret_cast<std::uintptr_t>(span.data());
            std::optional<std::size_t> skip;
            for (std::size_t k = 0; k <= align_ / alignof(T) and k < span.size() and !skip; ++k)
                if ((addr + k * sizeof(T)) % align_ == 0)
                    skip = k;
            if (!skip or span.size() - *skip < n)
                continue;
            mkn::kul::Span<T> const taken{span.data() + *skip, n};
            span = mkn::kul::Span<T>{taken.data() + n, span.size() - *skip - n};
            return taken;
        }
        return std::nullopt;
    }
    // a block of its own: bytes, over by align, from its first aligned byte (whatever the
    //  allocator aligns to)
    std::byte* block_(std::size_t const bytes)
    {
        auto& block = owned_.emplace_back();
        block.resize(add_(bytes, align_), /*copy=*/false);
        auto const addr = reinterpret_cast<std::uintptr_t>(block.data());
        return block.data() + (align_ - addr % align_) % align_;
    }

    mkn::kul::SpanSet<T> swap_;
    std::size_t align_;

    std::vector<mkn::kul::Span<T>> free_;
    // a list: blocks stay where they are; bytes, unset (a take writes before it reads)
    std::list<damn::Vector<std::byte, AllocationSpec{spec.type, false}>> owned_;
};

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
    auto const target  = mkn::kul::max_of(
        min_chunk, (total / mkn::kul::max_of(workers, std::size_t{1})) / line * line);
    for (auto const& m : wave)
    {
        auto* to         = reinterpret_cast<std::byte*>(m.to.data());
        auto const* from = reinterpret_cast<std::byte const*>(m.from.data());
        auto const bytes = m.to.size() * sizeof(T);
        if (mkn::kul::overlap(m.from, m.to))
        {
            chunks.push_back({to, from, bytes, true});
            continue;
        }
        std::size_t at = 0;
        while (at < bytes)
        {
            // to the next cache line edge of the destination past target
            auto end = mkn::kul::min_of(bytes, at + target);
            if (end < bytes)
            {
                auto const addr = reinterpret_cast<std::uintptr_t>(to + end);
                end             = mkn::kul::min_of(bytes, end + (line - addr % line) % line);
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
            for (auto c = pool * ThreadPool::threads_per_pool + t; c < chunks.size(); c += workers)
                run(chunks[c]);
        });
}

// wave: the moves waiting on nothing, taken out of moves: none's to overlaps the from of a move
//  left, nor of one already in the wave (its moves run at once, each source read while they do)
template<typename T>
void take_wave(std::vector<SpanMove<T>>& moves, std::vector<SpanMove<T>>& wave)
{
    wave.clear();
    for (std::size_t i = 0; i < moves.size();)
    {
        bool waits = false;
        for (std::size_t k = 0; k < wave.size() and !waits; ++k)
            waits = mkn::kul::overlap(moves[i].to, wave[k].from);
        for (std::size_t k = 0; k < moves.size() and !waits; ++k)
            waits = k != i and mkn::kul::overlap(moves[i].to, moves[k].from);
        if (waits)
            ++i;
        else
        {
            wave.push_back(moves[i]);
            moves.erase(moves.begin() + static_cast<std::ptrdiff_t>(i));
        }
    }
}

} // namespace damn::core::mem::detail

namespace damn::core::mem
{
// spans of sizes for values in flight, from swap (detail::SwapSpace::take_all: at most one
//  block); moved, not copied (its spans may be into its own block)
template<typename T, AllocationSpec spec = {}>
class Staging
{
    using SwapSpace_t = detail::SwapSpace<T, spec>;
    using Spans_t     = SwapSpace_t::Spans_t;

public:
    // nothing taken until operator()
    Staging(std::vector<std::size_t> sizes, mkn::kul::SpanSet<T> swap = {},
            std::size_t const align = default_align(spec))
        : sizes_{std::move(sizes)}
        , space_{std::move(swap), align}
    {
    }

    // the spans taken
    Staging& operator()()
    {
        spans_ = space_().take_all(sizes_);
        return *this;
    }
    Staging& join()
    {
        space_.join();
        return *this;
    }

    MKN_KUL_FN_SIG_RET mkn::kul::Span<T> operator[](std::size_t const i) const { return spans_[i]; }
    MKN_KUL_FN_SIG_RET std::size_t size() const { return spans_.size(); }
    MKN_KUL_FN_SIG_RET bool allocated() const { return space_.allocated(); }

private:
    std::vector<std::size_t> sizes_;
    SwapSpace_t space_;
    Spans_t spans_;
};

// every move's values to its to, within one block or across blocks, no value overwritten before
//  it moved: a move waits while its to overlaps another waiting move's from; moves waiting on
//  each other (a cycle): the from of one a move waits on copied into swap (detail::SwapSpace, apart
//  from every move's spans), which frees that move. Moves in waves, those waiting on nothing at
//  once: host memory on every thread of the pools (detail::host_wave; not from a pool task: pools
//  do not nest), device memory queued on the default stream (copy_async). Nothing done until
//  operator(); join() waits for it on the device (nothing to wait for on the host), as its
//  destruction does when blocks of its own may still be read. A move overlapping itself: a memmove
//  on the host, through swap on the device
template<typename T, AllocationSpec spec = {}>
class SpanMoves
{
    static constexpr bool host = VectorOps<spec.type>::host;
    using SwapSpace_t          = detail::SwapSpace<T, spec>;

public:
    SpanMoves(std::vector<SpanMove<T>> moves, mkn::kul::SpanSet<T> swap = {})
        : moves_{std::move(moves)}
        , space_{std::move(swap), alignof(T)} // temporaries, copied back: packed
    {
    }
    SpanMoves(SpanMoves&&)            = default;
    SpanMoves& operator=(SpanMoves&&) = default;
    ~SpanMoves()
    {
        if constexpr (!host)
        {
            if (space_.allocated())
                join();
        }
    }

    SpanMoves& operator()(); // the moves, in waves

    SpanMoves& join()
    {
        space_.join();
        return *this;
    }

    // whether temporaries needed blocks of its own: the swap was too small, or there was none
    MKN_KUL_FN_SIG_RET bool allocated() const { return space_.allocated(); }

private:
    void device_move_(SpanMove<T> const& m)
    {
        if (!mkn::kul::overlap(m.from, m.to))
            return copy_async<spec>(m.to.data(), m.from.data(), m.to.size());
        auto const tmp = space_.take(m.to.size());
        copy_async<spec>(tmp.data(), m.from.data(), tmp.size());
        copy_async<spec>(m.to.data(), tmp.data(), tmp.size());
    }

    std::vector<SpanMove<T>> moves_;
    SwapSpace_t space_;
};

template<typename T, AllocationSpec spec>
SpanMoves<T, spec>& SpanMoves<T, spec>::operator()()
{
    space_();
    auto& moves = moves_;
    std::erase_if(moves, [](auto const& m) { return m.from.data() == m.to.data(); });

    std::vector<SpanMove<T>> wave;
    while (!moves.empty())
    {
        detail::take_wave(moves, wave);
        if (!wave.empty())
        {
            if constexpr (host)
                detail::host_wave(wave);
            else
                for (auto const& m : wave)
                    device_move_(m);
            continue;
        }
        // every move waits: a from some move waits on out of its way (in swap, no to overlaps
        //  it again), so each staging frees a move
        for (auto& m : moves)
            if (std::ranges::any_of(moves, [&](auto const& k) {
                    return &k != &m and mkn::kul::overlap(k.to, m.from);
                }))
            {
                auto const tmp = space_.take(m.from.size());
                copy_async<spec>(tmp.data(), m.from.data(), tmp.size());
                m.from = tmp;
                break;
            }
    }
    return *this;
}

} // namespace damn::core::mem

#endif // DAMN_CORE_MEMORY_SPAN_MOVES_HPP
