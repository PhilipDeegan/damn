#ifndef DAMN_CORE_DATA_TILES_TILING_OPTIONS_HPP
#define DAMN_CORE_DATA_TILES_TILING_OPTIONS_HPP

#include "damn/core/one_of.hpp"

#include "mkn/kul/limits.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

namespace damn::core
{
enum class TilingMode : std::uint8_t { greedy, fit, count };
} // namespace damn::core

template<>
struct mkn::kul::dao::names<damn::core::TilingMode>
{
    static constexpr std::string_view of[] = {"greedy", "fit", "count"};
};

namespace damn::core
{

// how a patch box is cut into tiles (doc/core/data/tiles/tiling.md): a mode per DAO below, each
//  giving the tiles' lengths along each axis (tile_lengths), the tiles their product
// (tile_set_mapper.hpp). On a fine level (even box shape) lengths are even.

// greedy: tiles are max_tile_size wherever possible, a smaller remainder is rebalanced with the
//  previous tile when below min_tile_size (min is soft: two tiles can still fall below it, max is
//  not). Only the greedy axes are split, the others keep the patch's length: y alone gives
//  slabs, x and y pencils
struct TilingOptions
{
    using Axes_t = std::array<bool, 3>; // x, y, z

    std::size_t min_tile_size               = 4; // 4 is required for gpu dynamic shared memory
    std::size_t max_tile_size               = 10;
    std::size_t min_patch_size_before_split = 2 * min_tile_size;
    Axes_t greedy_axis                      = {true, true, true};

    // "x,y,z", any of them once, in any order
    static Axes_t axes_of(std::string_view const names)
    {
        Axes_t axes{};
        std::size_t from = 0;
        while (from <= names.size())
        {
            auto const to   = mkn::kul::min_of(names.find(',', from), names.size());
            auto const name = names.substr(from, to - from);
            auto const d    = name == "x" ? 0 : name == "y" ? 1 : name == "z" ? 2 : 3;
            if (d == 3 or axes[d])
                throw std::runtime_error("TilingOptions: greedy_axis x, y or z, each once, not \""
                                         + std::string{names} + "\"");
            axes[d] = true;
            from    = to + 1;
        }
        return axes;
    }

    TilingOptions const& validate() const
    {
        if (min_tile_size == 0)
            throw std::runtime_error("TilingOptions: min_tile_size must be > 0");
        if (max_tile_size < min_tile_size)
            throw std::runtime_error("TilingOptions: max_tile_size < min_tile_size");
        return *this;
    }
};

// count: count tiles along each axis (1: not split), the length spread over them
struct TilingCount
{
    std::array<std::size_t, 3> counts = {1, 1, 1};

    TilingCount const& validate() const
    {
        for (auto const c : counts)
            if (c == 0)
                throw std::runtime_error("TilingCount: counts must be > 0");
        return *this;
    }
};

// fit: the fewest tiles along each axis no longer than its max_tile_size, as count
struct TilingFit
{
    std::array<std::size_t, 3> max_tile_size = {10, 10, 10};

    TilingFit const& validate() const
    {
        for (auto const m : max_tile_size)
            if (m == 0)
                throw std::runtime_error("TilingFit: max_tile_size must be > 0");
        return *this;
    }
};

// a spec per tiling mode (one_of.hpp), in TilingMode's order
using TilingSpec = OneOf<TilingMode, TilingOptions, TilingFit, TilingCount>;

// greedy with TilingOptions' defaults, for callers with no tiling of their own
inline TilingSpec default_tiling()
{
    return TilingSpec::of<TilingMode::greedy>();
}

// the tiling of a layout's tile sets: its tiling (a TilingSpec const*), null: default_tiling()
template<typename Layout_t>
TilingSpec tiling_of(Layout_t const& layout)
{
    return layout.tiling ? *layout.tiling : default_tiling();
}

// the tiles' lengths along an axis of `length` cells, each a multiple of step; count: at most
//  counts[axis] tiles, fewer where the axis has fewer units (cells, or pairs on fine levels)
inline std::vector<std::size_t> tile_lengths(TilingCount const& count, std::size_t const length,
                                             std::size_t const step, std::size_t const axis)
{
    auto const units = length / step;
    auto const n
        = std::clamp<std::size_t>(count.counts[axis], 1, mkn::kul::max_of<std::size_t>(units, 1));
    std::vector<std::size_t> lengths(n, units / n * step);
    for (std::size_t i = 0; i < units % n; ++i)
        lengths[i] += step;
    return lengths;
}

inline std::vector<std::size_t> tile_lengths(TilingFit const& fit, std::size_t const length,
                                             std::size_t const step, std::size_t const axis)
{
    if (fit.max_tile_size[axis] < step) // fine levels: even lengths, a tile at least 2
        throw std::runtime_error("TilingFit: max_tile_size "
                                 + std::to_string(fit.max_tile_size[axis]) + " under the step "
                                 + std::to_string(step));
    auto const units = length / step;
    auto const most  = fit.max_tile_size[axis] / step;
    TilingCount count;
    count.counts[axis] = (units + most - 1) / most;
    return tile_lengths(count, length, step, axis);
}

// greedy: max_tile_size chunks, a remainder below min_tile_size rebalanced with the previous one,
//  so no tile exceeds max size or is empty, even if min/max don't round to step (min=max=15)
inline std::vector<std::size_t> tile_lengths(TilingOptions const& opts, std::size_t const length,
                                             std::size_t const step, std::size_t const axis)
{
    if (!opts.greedy_axis[axis] or length < opts.min_patch_size_before_split)
        return {length};

    auto const round_up        = [&](auto const v) { return (v + step - 1) / step * step; };
    std::size_t const max_size = mkn::kul::max_of(step, opts.max_tile_size / step * step);
    std::size_t const min_size = mkn::kul::min_of(max_size, round_up(opts.min_tile_size));
    std::vector<std::size_t> sizes;
    std::size_t rem = length;
    while (rem > max_size)
    {
        sizes.push_back(max_size);
        rem -= max_size;
    }
    // rem is a multiple of step, in [step, max_size]
    if (rem >= min_size or sizes.empty())
        sizes.push_back(rem);
    else
    {
        auto const total = sizes.back() + rem; // in (max_size, 2 * max_size)
        sizes.back()     = round_up(total / 2);
        sizes.push_back(total - sizes.back());
    }
    return sizes;
}

} // namespace damn::core

#endif /*DAMN_CORE_DATA_TILES_TILING_OPTIONS_HPP*/
