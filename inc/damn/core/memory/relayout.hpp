#ifndef DAMN_CORE_MEMORY_RELAYOUT_HPP
#define DAMN_CORE_MEMORY_RELAYOUT_HPP

// values moved from one layout of a block to another (a level's memory on regrid): staging for
//  values in flight, in swap space when given (memory nothing reads meanwhile), else a block of
//  its own; span moves ordered so no value is overwritten before it moved:
//  doc/core/memory/relayout.md

#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/vector.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/span.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <vector>

namespace damn::core::mem
{
// from's values end in to: the same size
template<typename T>
struct SpanMove
{
    mkn::kul::Span<T> from, to;
};

// spans taken in turn from swap's spans (first fit), and from blocks of their own for those that
//  fit nowhere there: one block each
template<AllocationSpec spec, typename T>
class SwapSpace
{
public:
    explicit SwapSpace(mkn::kul::SpanSet<T> const& swap = {})
    {
        for (auto const& span : swap)
            free_.push_back(span);
    }

    MKN_KUL_FN_SIG_RET mkn::kul::Span<T> take(std::size_t const n)
    {
        for (auto& span : free_)
            if (span.size() >= n)
            {
                mkn::kul::Span<T> const taken{span.data(), n};
                span = mkn::kul::Span<T>{span.data() + n, span.size() - n};
                return taken;
            }
        auto& block = owned_.emplace_back();
        block.resize(n, /*copy=*/false);
        return {block.data(), n};
    }

    // whether a take allocated: the swap was too small, or there was none
    MKN_KUL_FN_SIG_RET bool allocated() const { return !owned_.empty(); }

private:
    std::vector<mkn::kul::Span<T>> free_;
    std::list<damn::Vector<T, spec>> owned_; // a list: blocks stay where they are
};

// spans of sizes for values in flight, from swap (SwapSpace)
template<AllocationSpec spec, typename T>
class Staging
{
public:
    Staging(std::vector<std::size_t> const& sizes, mkn::kul::SpanSet<T> const& swap = {})
        : space_{swap}
    {
        spans_.reserve(sizes.size());
        for (auto const n : sizes)
            spans_.push_back(space_.take(n));
    }

    MKN_KUL_FN_SIG_RET mkn::kul::Span<T> operator[](std::size_t const i) const { return spans_[i]; }
    MKN_KUL_FN_SIG_RET std::size_t size() const { return spans_.size(); }
    MKN_KUL_FN_SIG_RET bool allocated() const { return space_.allocated(); }

private:
    SwapSpace<spec, T> space_;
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
//  each other (a cycle) go through swap (SwapSpace). A move overlapping itself (a shift by less
//  than its size): std::memmove on the host, through swap on the device
template<AllocationSpec spec, typename T>
void move_spans(std::vector<SpanMove<T>> moves, mkn::kul::SpanSet<T> const& swap = {})
{
    SwapSpace<spec, T> space{swap};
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
        if (!moved) // a cycle: the first move's values out of the others' way
        {
            auto const tmp = space.take(moves[0].from.size());
            copy<spec>(tmp.data(), moves[0].from.data(), tmp.size());
            moves[0].from = tmp;
        }
    }
}

} // namespace damn::core::mem

#endif // DAMN_CORE_MEMORY_RELAYOUT_HPP
