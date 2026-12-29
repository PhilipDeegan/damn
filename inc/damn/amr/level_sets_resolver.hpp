#ifndef DAMN_AMR_LEVEL_SETS_RESOLVER_HPP
#define DAMN_AMR_LEVEL_SETS_RESOLVER_HPP

// what a level's sets lay out, per case (fields tiled or not): the layouts' types, a patch's
//  leaves in one centering and the values they take. LevelSets only uses these names:
//  doc/amr/level_sets.md


#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/memory/allocators.hpp"

#include "damn/amr/level_arena.hpp"
#include "damn/amr/level_tile_set.hpp"

#include "mkn/kul/span.hpp"

#include <array>
#include <cstddef>
#include <format>
#include <memory>
#include <vector>

namespace damn::amr
{
// what a level's sets are laid out for: their patches' dimension, the memory they are in, and
//  whether the fields are tiled (a tile set a field) or not (a view a field)
struct LevelSetsOptions
{
    std::size_t dim                = 1;
    damn::AllocatorMode alloc_mode = damn::AllocatorMode::CPU;
    bool tiled                     = false;

    bool constexpr operator==(LevelSetsOptions const&) const = default;
};

template<LevelSetsOptions opts, bool tiled = opts.tiled>
struct LevelSetsResolver;

template<LevelSetsOptions opts>
using level_sets_resolver_t = LevelSetsResolver<opts>;

// untiled: a patch one span per centering
template<LevelSetsOptions opts>
struct LevelSetsResolver<opts, false>
{
    static constexpr std::size_t align = LevelArena<opts.alloc_mode>::align;

    using Tiles      = LevelTileSet<{.dim = opts.dim, .tiled = false}>;
    using SpanLayout = mkn::kul::NestedSpanLayout<1>;
    using Spans      = mkn::kul::NestedSpanSet<double, 1>;
    using Leaves     = std::size_t; // a patch's values in one centering

    // the patch p's leaves in centering index c
    static Leaves leaves(Tiles const& tiles, std::size_t const c, std::size_t const p);
    // free space of n values, as a node's leaves
    static Leaves free_space(std::size_t const n);
    // the values leaves take from an aligned offset
    static std::size_t packed(Leaves const& leaves);
    // a centering's layout: a node per entry, in memory order
    static std::shared_ptr<SpanLayout const> layout(std::vector<Leaves> const& nodes);
    // a patch's slice from its node's span of n values
    static std::size_t slice_size(std::size_t const n);
    // the patch at node's tile t, of spans (untiled: t 0, the patch)
    static Spans::span_type span(Spans const& spans, std::size_t const node, std::size_t const t);
    // the tile box's layout, of the patch's (untiled: the patch's)
    static auto tile_layout(auto const& patch_layout, auto const& box);
};

// tiled: a patch its tiles' spans, each aligned
template<LevelSetsOptions opts>
struct LevelSetsResolver<opts, true>
{
    static constexpr std::size_t align = LevelArena<opts.alloc_mode>::align;

    using Tiles      = LevelTileSet<{.dim = opts.dim, .tiled = true}>;
    using SpanLayout = mkn::kul::NestedSpanLayout<2>;
    using Spans      = mkn::kul::NestedSpanSet<double, 2>;
    using Leaves     = std::vector<std::size_t>; // a patch's tiles' values in one centering

    static Leaves leaves(Tiles const& tiles, std::size_t const c, std::size_t const p);
    static Leaves free_space(std::size_t const n);
    static std::size_t packed(Leaves const& leaves);
    static std::shared_ptr<SpanLayout const> layout(std::vector<Leaves> const& nodes);
    // a tiled field's slice ends aligned, as its tile set's (GridTileSet::values)
    static std::size_t slice_size(std::size_t const n);
    static Spans::span_type span(Spans const& spans, std::size_t const node, std::size_t const t);
    static auto tile_layout(auto const& patch_layout, auto const& box);
};

} // namespace damn::amr


namespace damn::amr::detail
{
constexpr std::size_t aligned(std::size_t const n, std::size_t const align);
} // namespace damn::amr::detail


namespace damn::amr
{
template<LevelSetsOptions opts>
auto LevelSetsResolver<opts, false>::leaves(Tiles const& tiles, std::size_t const c,
                                            std::size_t const p) -> Leaves
{
    return tiles.shape(Tiles::centering_of(c), p, 0).values();
}
template<LevelSetsOptions opts>
auto LevelSetsResolver<opts, false>::free_space(std::size_t const n) -> Leaves
{
    return n;
}
template<LevelSetsOptions opts>
std::size_t LevelSetsResolver<opts, false>::packed(Leaves const& leaves)
{
    return leaves;
}
template<LevelSetsOptions opts>
auto LevelSetsResolver<opts, false>::layout(std::vector<Leaves> const& nodes)
    -> std::shared_ptr<SpanLayout const>
{
    return std::make_shared<SpanLayout const>(std::array<std::vector<std::size_t>, 0>{}, nodes,
                                              align);
}
template<LevelSetsOptions opts>
std::size_t LevelSetsResolver<opts, false>::slice_size(std::size_t const n)
{
    return n;
}
template<LevelSetsOptions opts>
auto LevelSetsResolver<opts, false>::span(Spans const& spans, std::size_t const node,
                                          std::size_t const) -> Spans::span_type
{
    return spans.at(node);
}
template<LevelSetsOptions opts>
auto LevelSetsResolver<opts, false>::tile_layout(auto const& patch_layout, auto const&)
{
    return patch_layout;
}

template<LevelSetsOptions opts>
auto LevelSetsResolver<opts, true>::leaves(Tiles const& tiles, std::size_t const c,
                                           std::size_t const p) -> Leaves
{
    Leaves out;
    for (std::size_t i = 0; i < tiles.tiles(p).size(); ++i)
        out.push_back(tiles.shape(Tiles::centering_of(c), p, i).values());
    return out;
}
template<LevelSetsOptions opts>
auto LevelSetsResolver<opts, true>::free_space(std::size_t const n) -> Leaves
{
    return {n};
}
template<LevelSetsOptions opts>
std::size_t LevelSetsResolver<opts, true>::packed(Leaves const& leaves)
{
    std::size_t end = 0;
    for (std::size_t i = 0; i < leaves.size(); ++i)
        end = (i ? detail::aligned(end, align) : 0) + leaves[i];
    return end;
}
template<LevelSetsOptions opts>
auto LevelSetsResolver<opts, true>::layout(std::vector<Leaves> const& nodes)
    -> std::shared_ptr<SpanLayout const>
{
    std::array<std::vector<std::size_t>, 1> fanout;
    std::vector<std::size_t> leaves;
    for (auto const& node : nodes)
    {
        fanout[0].push_back(node.size());
        leaves.insert(leaves.end(), node.begin(), node.end());
    }
    return std::make_shared<SpanLayout const>(fanout, leaves, align);
}
template<LevelSetsOptions opts>
std::size_t LevelSetsResolver<opts, true>::slice_size(std::size_t const n)
{
    return detail::aligned(n, align);
}
template<LevelSetsOptions opts>
auto LevelSetsResolver<opts, true>::span(Spans const& spans, std::size_t const node,
                                         std::size_t const t) -> Spans::span_type
{
    return spans.at(node, t);
}
template<LevelSetsOptions opts>
auto LevelSetsResolver<opts, true>::tile_layout(auto const& patch_layout, auto const& box)
{
    return damn::core::sub_layout(patch_layout, box);
}

} // namespace damn::amr


namespace damn::amr::detail
{
constexpr std::size_t aligned(std::size_t const n, std::size_t const align)
{
    return (n + align - 1) / align * align;
}
} // namespace damn::amr::detail

#endif // DAMN_AMR_LEVEL_SETS_RESOLVER_HPP
