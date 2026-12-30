#ifndef DAMN_CORE_DATA_GRID_GRID_TILES_HPP
#define DAMN_CORE_DATA_GRID_GRID_TILES_HPP

#include "damn/core/data/grid/field_tiles.hpp"
#include "damn/core/data/tiles/tile_set.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/vector.hpp"

#include "mkn/kul/math.hpp"
#include "mkn/kul/span.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>

namespace damn::core
{

template<bool hasGhosts = true>
auto static grid_cells(auto&&... args)
{
    auto const& [layout, qty] = std::forward_as_tuple(args...);

    if constexpr (hasGhosts)
        return alloc_shape(layout, qty);
    else
        return *(layout.cells.shape().as_unsigned() - 1);
}

// a tiled field and its memory: the tiles (views, FieldTile) over one buffer, each tile's values at
//  an aligned offset in it, in the tiler's order. The buffer its own, or a slice of a level's sets
//  (values(layout, qty) long): doc/core/data/grid/grid_tiles.md
template<typename Layout_t, typename Grid_t, typename Field_t>
class GridTileSet : public damn::core::TileSet<FieldTile<Layout_t, Field_t>, Grid_t::alloc_mode>,
                    public FieldTileSet<Layout_t, Grid_t, Field_t>

{
public:
    using grid_type              = Grid_t;
    using field_type             = Field_t;
    using Tile_t                 = FieldTile<Layout_t, Field_t>;
    using Super                  = damn::core::TileSet<Tile_t, Grid_t::alloc_mode>;
    using View                   = FieldTileSet<Layout_t, Grid_t, Field_t>;
    using type                   = Grid_t::value_type;
    using physical_quantity_type = Grid_t::physical_quantity_type;
    using value_type             = Tile_t;
    using Super::operator[];
    using View::operator();
    using View::box;

    auto constexpr static alloc_mode = Grid_t::alloc_mode;
    auto constexpr static dimension  = Grid_t::dimension;

    // a tile's values start this many values apart (vectorised loops' alignment)
    static constexpr std::size_t align
        = (std::max)(std::size_t{1}, damn::aligned_bytes / sizeof(type));

    // its own memory
    GridTileSet(std::string const& name, Layout_t const& layout, physical_quantity_type const qty,
                std::optional<type> val = std::nullopt);

    // memory it does not own: at least values(layout, qty) of a level's sets
    //  (damn/amr/level_arena.hpp)
    using Memory = mkn::kul::Span<type, std::size_t>;
    GridTileSet(std::string const& name, Layout_t const& layout, physical_quantity_type const qty,
                Memory const memory);
    // over memory, as the constructor over memory it does not own: one such already
    void rebind(Memory const memory);

    // a copy of an owning tile set owns a copy of the values, of a set's slice views the same
    GridTileSet(GridTileSet const& that);
    GridTileSet(GridTileSet&&) = default;

    GridTileSet& operator=(GridTileSet const&) = delete;
    GridTileSet& operator=(GridTileSet&&)      = delete;

    // the values a tiled field of layout and qty takes: its tiles', each aligned
    MKN_KUL_FN_SIG_RET static std::size_t values(Layout_t const& layout,
                                                 physical_quantity_type const qty);

    template<typename T>
    void fill(T const v)
    {
        for (auto& tile : *this)
            tile().fill(v);
    }

    auto& operator()() { return super()(); }
    auto& operator()() const { return super()(); }

    MKN_KUL_FN_SIG_RET auto at(auto const&... args) { return super().at(args...); }
    MKN_KUL_FN_SIG_RET auto at(auto const&... args) const { return super().at(args...); }

    View& operator*() { return *this; }
    View const& operator*() const { return *this; }

    auto data() { return super().data(); }
    auto data() const { return super().data(); }
    MKN_KUL_FN_SIG_RET auto begin() { return super().begin(); }
    MKN_KUL_FN_SIG_RET auto begin() const { return super().begin(); }
    MKN_KUL_FN_SIG_RET auto end() { return super().end(); }
    MKN_KUL_FN_SIG_RET auto end() const { return super().end(); }
    MKN_KUL_FN_SIG_RET auto size() const DAMN_ALL { return View::size(); }
    auto& layout() const { return layout_; }

    // patch layout and each tile's sub layout from a corrected patch layout (restarts)
    void reset_layout(Layout_t const& layout)
    {
        layout_ = layout;
        for (auto& tile : *this)
            tile.reset_layout(sub_layout(layout, tile.layout().cells));
    }

    Super& super() { return *this; }
    Super const& super() const { return *this; }

    MKN_KUL_FN_SIG_RET auto& name() const { return name_; }
    auto max_tile_size() const { return max_tile_size_; }

private:
    static std::size_t aligned_(std::size_t const n) { return (n + align - 1) / align * align; }

    // every tile's field over memory, at its offset; the links and the view
    void point_at_(type* memory);
    // the values its tiles take, as values(layout, qty) but from its tiles
    std::size_t bound_values_() const;


    // a tile's halo is refreshed from its direct neighbours only (traverse_tile_neighbours), so a
    // tile with a neighbour in a direction must be at least field_ghost_width wide in it, or the
    // halo of the next tile over reaches past it. The default tiling satisfies this, a small
    // ph.tiling may not
    void check_tile_widths_() const
    {
        auto constexpr ghost_width = Layout_t::options.field_ghost_width;
        auto const patch_shape     = layout_.cells.shape();
        for (auto const& tile : super()())
        {
            auto const tile_shape = static_cast<damn::core::Box<int, dimension>>(tile).shape();
            for (std::size_t d = 0; d < dimension; ++d)
                if (tile_shape[d] < patch_shape[d]
                    and static_cast<std::size_t>(tile_shape[d]) < ghost_width)
                    throw std::runtime_error("GridTileSet: tile width "
                                             + std::to_string(tile_shape[d])
                                             + " < field ghost width " + std::to_string(ghost_width)
                                             + ", larger tiles needed (Simulation tiling)");
        }
    }

    auto get_max_tile_size() const
    {
        std::uint32_t size = 0;
        for (auto const& tile : super()())
            if (std::uint32_t tile_size = mkn::kul::math::product(tile.ghost_box().shape());
                tile_size > size)
                size = tile_size;
        return size;
    }

    std::string name_;
    Layout_t layout_;
    std::uint32_t max_tile_size_;
    damn::Vector<type, alloc_mode> owned_; // empty over memory it does not own
};


template<typename Layout_t, typename Grid_t, typename Field_t>
std::size_t GridTileSet<Layout_t, Grid_t, Field_t>::values(Layout_t const& layout,
                                                           physical_quantity_type const qty)
{
    // the tiler's tiles, as the tile set's (same options, same order)
    damn::core::TileSet<damn::core::Box<int, dimension>> const tiles{layout.cells,
                                                                     damn::core::tiling_of(layout)};
    std::size_t n = 0;
    for (auto const& tile : tiles())
        n += aligned_(
            mkn::kul::math::product(alloc_shape(sub_layout(layout, tile), qty), std::size_t{1}));
    return n;
}

template<typename Layout_t, typename Grid_t, typename Field_t>
std::size_t GridTileSet<Layout_t, Grid_t, Field_t>::bound_values_() const
{
    std::size_t n = 0;
    for (auto const& tile : super()())
        n += aligned_(mkn::kul::math::product(alloc_shape(tile.layout(), tile().physicalQuantity()),
                                              std::size_t{1}));
    return n;
}

template<typename Layout_t, typename Grid_t, typename Field_t>
void GridTileSet<Layout_t, Grid_t, Field_t>::point_at_(type* memory)
{
    for (auto& tile : super()())
    {
        auto const qty   = tile().physicalQuantity();
        auto const shape = alloc_shape(tile.layout(), qty);
        tile()           = Field_t{qty, memory, shape};
        memory += aligned_(mkn::kul::math::product(shape, std::size_t{1}));
    }
    Super::build_links(super());
    View::setBuffer(this);
    assert(View::isUsable());
}

template<typename Layout_t, typename Grid_t, typename Field_t>
GridTileSet<Layout_t, Grid_t, Field_t>::GridTileSet(std::string const& name, Layout_t const& layout,
                                                    physical_quantity_type const qty,
                                                    std::optional<type> val)
    : Super{layout.cells, damn::core::tiling_of(layout), layout, qty}
    , View{name, qty}
    , name_{name}
    , layout_{layout}
    , max_tile_size_{get_max_tile_size()}
    , owned_(values(layout, qty))
{
    check_tile_widths_();
    point_at_(owned_.data());
    if (val)
        fill(*val);
}

template<typename Layout_t, typename Grid_t, typename Field_t>
GridTileSet<Layout_t, Grid_t, Field_t>::GridTileSet(std::string const& name, Layout_t const& layout,
                                                    physical_quantity_type const qty,
                                                    Memory const memory)
    : Super{layout.cells, damn::core::tiling_of(layout), layout, qty}
    , View{name, qty}
    , name_{name}
    , layout_{layout}
    , max_tile_size_{get_max_tile_size()}
{
    if (memory.size() < values(layout, qty))
        throw std::runtime_error("GridTileSet: " + name + ": memory smaller than its tiles'");
    check_tile_widths_();
    point_at_(memory.data());
}

template<typename Layout_t, typename Grid_t, typename Field_t>
void GridTileSet<Layout_t, Grid_t, Field_t>::rebind(Memory const memory)
{
    if (owned_.size())
        throw std::runtime_error("GridTileSet: " + name_ + ": rebind of a tile set owning memory");
    if (memory.size() < bound_values_())
        throw std::runtime_error("GridTileSet: " + name_ + ": memory smaller than its tiles'");
    point_at_(memory.data());
}

template<typename Layout_t, typename Grid_t, typename Field_t>
GridTileSet<Layout_t, Grid_t, Field_t>::GridTileSet(GridTileSet const& that)
    : Super{that.super()}
    , View{that}
    , name_{that.name_}
    , layout_{that.layout_}
    , max_tile_size_{that.max_tile_size_}
    , owned_{that.owned_}
{
    // the copied tiles view that's memory: an owning copy its own. On the device the tiles and
    //  the values are copied asynchronously (trivially copyable): done before the host writes
    host_waits_for_device<alloc_mode>();
    point_at_(owned_.size() ? owned_.data() : that.super()[0]().data());
}



template<typename Layout_t, typename Grid_t, typename Field_t>
inline std::ostream& operator<<(std::ostream& out,
                                FieldTileSet<Layout_t, Grid_t, Field_t> const& ts)
{
    for (auto const& tile : ts())
        out << tile();

    return out;
}


template<typename Layout_t, typename Grid_t, typename Field_t>
inline auto sum_field(FieldTileSet<Layout_t, Grid_t, Field_t> const& ts)
{
    return mkn::kul::math::sum_from(ts(), [](auto const& tile) { return sum(tile()); });
}

template<typename Layout_t, typename Grid_t, typename Field_t>
inline auto sum_not_nan(FieldTileSet<Layout_t, Grid_t, Field_t> const& ts)
{
    return mkn::kul::math::sum_from(ts(), [](auto const& tile) {
        typename Grid_t::value_type s = 0;
        for (auto const& v : tile())
            if (!std::isnan(v))
                s += v;
        return s;
    });
}


template<typename Layout_t, typename Grid_t, typename Field_t>
void check_field(basic::FieldTileSet<Layout_t, Grid_t, Field_t> const& f, Layout_t const& layout)
{
#if DAMN_DEBUG
    auto const domainBox = centered_box(layout, f);

    for (auto& tile : f())
        if (auto const overlap = *tile * domainBox)
            damn::core::for_each_point(to_local(tile.layout(), *overlap), [&](auto const& bix) {
                assert(not std::isnan(tile()(bix)));
            });
#endif // DAMN_DEBUG
}

template<typename Layout_t, typename Grid_t, typename Field_t>
void check_field(basic::FieldTileSet<Layout_t, Grid_t, Field_t> const& f)
{
#if DAMN_DEBUG
    for (auto& tile : f())
        check_field(tile());
#endif // DAMN_DEBUG
}


} // namespace damn::core

#endif // DAMN_CORE_DATA_GRID_GRID_TILES_HPP
