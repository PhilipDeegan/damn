#ifndef DAMN_CORE_MEMORY_SPAN_MOVES_HPP
#define DAMN_CORE_MEMORY_SPAN_MOVES_HPP

// spans of values moved (a level's memory on regrid): staging for values in flight, in swap space
//  when given (memory nothing reads meanwhile), else a block of its own; span moves ordered so no
//  value is overwritten before it moved: doc/core/memory/span_moves.md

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

// every move's values to its to, within one block or across blocks, no value overwritten before
//  it moved: a move waits while its to overlaps another waiting move's from; moves waiting on
//  each other (a cycle): the from of one a move waits on copied into swap (SwapSpace, apart from
//  every move's spans), which frees that move. A move overlapping itself (a shift by less than its
//  size): std::memmove on the host, through swap on the device
template<typename T, AllocationSpec spec = {}>
void move_spans(std::vector<SpanMove<T>> moves, mkn::kul::SpanSet<T> const& swap = {})
{
    SwapSpace<T, spec> space{swap, sizeof(T)}; // temporaries, copied back: packed
    std::erase_if(moves, [](auto const& m) { return m.from.data() == m.to.data(); });

    auto const move = [&](SpanMove<T> const& m) {
        if (!detail::overlap(m.from, m.to))
            return copy<spec>(m.to.data(), m.from.data(), m.to.size());
        if constexpr (VectorOps<spec.type>::host)
            std::memmove(m.to.data(), m.from.data(), m.to.size() * sizeof(T));
        else
        {
            auto const tmp = space.take(m.to.size());
            copy<spec>(tmp.data(), m.from.data(), tmp.size());
            copy<spec>(m.to.data(), tmp.data(), tmp.size());
        }
    };

    while (!moves.empty())
    {
        bool moved = false;
        for (std::size_t i = 0; i < moves.size();)
        {
            bool waits = false;
            for (std::size_t k = 0; k < moves.size() and !waits; ++k)
                waits = k != i and detail::overlap(moves[i].to, moves[k].from);
            if (waits)
            {
                ++i;
                continue;
            }
            move(moves[i]);
            moves.erase(moves.begin() + static_cast<std::ptrdiff_t>(i));
            moved = true;
        }
        if (moved)
            continue;
        // every move waits: a from some move waits on out of its way (in swap, no to overlaps it
        //  again), so each staging frees a move
        for (auto& m : moves)
            if (std::ranges::any_of(moves, [&](auto const& k) {
                    return &k != &m and detail::overlap(k.to, m.from);
                }))
            {
                auto const tmp = space.take(m.from.size());
                copy<spec>(tmp.data(), m.from.data(), tmp.size());
                m.from = tmp;
                break;
            }
    }
}

} // namespace damn::core::mem

#endif // DAMN_CORE_MEMORY_SPAN_MOVES_HPP
