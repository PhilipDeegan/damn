#ifndef DAMN_CORE_DATA_TILES_TILE_SET_MAPPER_HPP
#define DAMN_CORE_DATA_TILES_TILE_SET_MAPPER_HPP

#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::core
{

template<typename TileSet_t>
struct ATiler
{
    using Tile_t                    = TileSet_t::value_type;
    using Box_t                     = TileSet_t::Box_t;
    static auto constexpr dimension = TileSet_t::dimension;

    TileSet_t& tile_set;
    Box_t const& box = tile_set.box();
};


// tiles from lengths(length, step, axis): the tiles' lengths along each axis
template<typename TileSet_t>
struct Tiler : public ATiler<TileSet_t>
{
    template<typename Lengths, typename... Args>
    auto map(Lengths const& lengths, Args&&... args);
};


template<typename TileSet_t>
template<typename Lengths, typename... Args>
auto Tiler<TileSet_t>::map(Lengths const& lengths, Args&&... args)
{
    auto constexpr static dim = TileSet_t::dimension;
    using Box_t               = TileSet_t::Box_t;
    auto const& shape         = this->box.shape();
    auto& tiles               = this->tile_set();

    // Even box shape → fine level → even tiles required, so that each tile's outermost ghost
    // cell lands on an even AMR index and is therefore filled by the init refiner;
    // odd shape → level 0 → any tiles.
    bool const all_even_shape = [&] {
        for (std::size_t d = 0; d < dim; ++d)
            if (shape[d] % 2 != 0)
                return false;
        return true;
    }();

    auto const do_split = [&](std::size_t const length, std::size_t const d) {
        auto const step = all_even_shape ? 2 : 1;
        assert(length % step == 0);
        return lengths(length, step, d);
    };

    auto const get_ranges = [](auto const& sizes) {
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        ranges.reserve(sizes.size());
        std::size_t current = 0;
        for (auto const s : sizes)
        {
            ranges.emplace_back(current, current + s);
            current += s;
        }
        return ranges;
    };

    auto const& box = this->box;

    auto const subdivide_1d = [&](auto const size_x) {
        auto const x_ranges = get_ranges(do_split(size_x, 0));
        tiles.reserve(x_ranges.size());
        for (auto const& [xlo, xhi] : x_ranges)
            tiles.emplace_back(Box_t{Point{xlo} + box.lower, Point{xhi} + box.lower - 1}, args...);
    };

    auto const subdivide_2d = [&](auto const size_x, auto const size_y) {
        auto const x_ranges = get_ranges(do_split(size_x, 0));
        auto const y_ranges = get_ranges(do_split(size_y, 1));
        tiles.reserve(x_ranges.size() * y_ranges.size());
        for (auto const& [xlo, xhi] : x_ranges)
            for (auto const& [ylo, yhi] : y_ranges)
                tiles.emplace_back(
                    Box_t{Point{xlo, ylo} + box.lower, Point{xhi, yhi} + box.lower - 1}, args...);
    };

    auto const subdivide_3d = [&](auto const size_x, auto const size_y, auto const size_z) {
        auto const x_ranges = get_ranges(do_split(size_x, 0));
        auto const y_ranges = get_ranges(do_split(size_y, 1));
        auto const z_ranges = get_ranges(do_split(size_z, 2));
        tiles.reserve(x_ranges.size() * y_ranges.size() * z_ranges.size());
        std::size_t count = 0;
        for (auto const& [xlo, xhi] : x_ranges)
            for (auto const& [ylo, yhi] : y_ranges)
                for (auto const& [zlo, zhi] : z_ranges)
                    tiles.emplace_back(Box_t{Point{xlo, ylo, zlo} + box.lower,
                                             Point{xhi, yhi, zhi} + box.lower - 1},
                                       args...),
                        ++count;

        assert(tiles.capacity() == count);
    };

    if constexpr (dim == 1)
        subdivide_1d(shape[0]);
    if constexpr (dim == 2)
        subdivide_2d(shape[0], shape[1]);
    if constexpr (dim == 3)
        subdivide_3d(shape[0], shape[1], shape[2]);

    assert(
        !any_overlaps_in(tiles, [](auto const& tile) { return static_cast<Box<int, dim>>(tile); }));

    assert(tiles.size() > 0);
}

// tiled as a mode's DAO: TilingOptions (greedy), TilingFit, TilingCount
template<typename TileSet_t, typename Dao, typename... Args>
    requires(!std::is_same_v<Dao, TilingSpec>)
void tile_set_make_tiles(TileSet_t& tile_set, Dao const& dao, Args&&... args)
{
    dao.validate();
    Tiler<TileSet_t>{{tile_set}}.map(
        [&](std::size_t const length, std::size_t const step, std::size_t const axis) {
            return tile_lengths(dao, length, step, axis);
        },
        args...);
}

// tiled as the spec's active mode
template<typename TileSet_t, typename... Args>
void tile_set_make_tiles(TileSet_t& tile_set, TilingSpec const& spec, Args&&... args)
{
    spec([&](auto const& dao) { tile_set_make_tiles(tile_set, dao, args...); });
}

} // namespace damn::core


#endif /*DAMN_CORE_DATA_TILES_TILE_SET_MAPPER_HPP*/
