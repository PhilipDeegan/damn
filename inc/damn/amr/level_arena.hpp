#ifndef DAMN_AMR_LEVEL_ARENA_HPP
#define DAMN_AMR_LEVEL_ARENA_HPP

// one set's memory on a level: a region per field, each the level's capacity, laid out as every
//  other set's (LevelSets: a patch's start per centering): doc/amr/level_sets.md

#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/operators.hpp"
#include "damn/core/memory/span_moves.hpp"
#include "damn/core/vector.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace damn::amr
{
template<auto alloc_mode>
class LevelArena
{
public:
    // a slice's first value aligned to this many values: the CPU allocator's alignment
    //  (damn::aligned_bytes, as vectorised loops expect; managed memory is aligned more)
    static constexpr std::size_t align = damn::aligned_bytes / sizeof(double);

    // unset when grown (a regrid writes every value it needs); CPU: aligned for vectorised loops
    static constexpr damn::AllocationSpec spec{alloc_mode == damn::AllocatorMode::GPU_UNIFIED
                                                   ? damn::Allocators::device
                                                   : damn::Allocators::aligned,
                                               /*construct=*/false};
    using Memory = damn::Vector<double, spec>;

    struct Slice
    {
        double* data;
        std::size_t size;
    };

    // values to field's region at offset to, from anywhere (this memory, another set's)
    struct Move
    {
        std::size_t field;
        double const* from;
        std::size_t to, size;
    };

    explicit LevelArena(std::size_t const fields)
        : n_fields_{fields}
    {
    }

    // capacity values per region: true if it grew, the old memory then kept (previous()) until
    //  release_previous(), for a caller moving values from it; the new memory unset
    bool reserve(std::size_t const capacity)
    {
        if (capacity <= capacity_)
            return false;
        Memory grown;
        allocate_(grown, capacity);
        previous_          = std::move(memory_);
        previous_capacity_ = capacity_;
        memory_            = std::move(grown);
        capacity_          = capacity;
        return true;
    }

    // the memory a move to capacity values per region needs: none if it fits
    Memory grown(std::size_t const capacity) const
    {
        Memory memory;
        if (capacity > capacity_)
            allocate_(memory, capacity);
        return memory;
    }

    // the values moved (a move set's), into memory of capacity values per region if larger, the
    //  old memory freed after: nothing read meanwhile; grown: grown(capacity)
    void move(std::size_t const capacity, std::vector<Move> const& moves, Memory grown)
    {
        bool const grows         = capacity > capacity_;
        double* const to         = grows ? grown.data() : memory_.data();
        std::size_t const stride = grows ? capacity : capacity_;

        std::vector<damn::core::mem::SpanMove<double>> spans;
        for (auto const& m : moves)
            if (auto* const dst = to + m.field * stride + m.to; m.size and m.from != dst)
                spans.push_back({{m.from, m.size}, {dst, m.size}});
        if (!spans.empty())
            damn::core::mem::SpanMoves<double, spec>{std::move(spans)}().join();
        if (grows)
            memory_ = std::move(grown), capacity_ = capacity;
    }

    // every field's values (padding too) set to 0: one fill, asynchronous on the device
    void zero() { damn::core::mem::fill_async<spec>(memory_.data(), memory_.size(), 0.); }
    // a slice of it to 0
    void zero(Slice const& slice) { damn::core::mem::fill_async<spec>(slice.data, slice.size, 0.); }

    // bytes allocated: the regions (their vector's growth room included) and the previous memory
    //  until released (memory reports)
    MKN_KUL_FN_SIG_RET std::size_t bytes() const
    {
        return (memory_.capacity() + previous_.capacity()) * sizeof(double);
    }

    // field f's region from offset, size values
    MKN_KUL_FN_SIG_RET Slice slice(std::size_t const f, std::size_t const offset,
                                   std::size_t const size)
    {
        return {memory_.data() + f * capacity_ + offset, size};
    }

    MKN_KUL_FN_SIG_RET std::size_t capacity() const { return capacity_; }
    MKN_KUL_FN_SIG_RET std::size_t fields() const { return n_fields_; }

    // the memory before the last growth, until released: field f's region in it
    MKN_KUL_FN_SIG_RET Slice previous(std::size_t const f)
    {
        if (previous_.size() == 0)
            throw std::runtime_error("LevelArena: no previous memory");
        return {previous_.data() + f * previous_capacity_, previous_capacity_};
    }
    void release_previous()
    {
        previous_          = Memory{};
        previous_capacity_ = 0;
    }

private:
    // capacity values per region, exactly: the regions are laid out by capacity_, a vector's
    //  growth room past them would never be used
    void allocate_(Memory& memory, std::size_t const capacity) const
    {
        memory.reserve(capacity * n_fields_, /*copy=*/false);
        memory.resize(capacity * n_fields_, /*copy=*/false);
    }

    Memory memory_, previous_;
    std::size_t capacity_ = 0, previous_capacity_ = 0; // values per field region
    std::size_t n_fields_ = 0;
};

} // namespace damn::amr

#endif // DAMN_AMR_LEVEL_ARENA_HPP
