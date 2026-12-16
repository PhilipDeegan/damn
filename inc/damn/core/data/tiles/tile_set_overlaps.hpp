#ifndef DAMN_CORE_DATA_TILES_TILE_SET_OVERLAPS_HPP
#define DAMN_CORE_DATA_TILES_TILE_SET_OVERLAPS_HPP


#include "damn/core/data/ndarray/ndarray_base.hpp"
#include "damn/core/data/ndarray/ndarray_vector.hpp"
#include "damn/core/data/tiles/tile_set.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/memory/span.hpp"

#include "mkn/kul/math.hpp"
#include "mkn/kul/span.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace damn::core
{
template<typename Type, std::size_t dim>
class Point;
} // namespace damn::core


namespace damn::core
{
template<std::size_t dim, typename T>
struct NdSpanSet
{
    NdSpanSet(Box<std::uint32_t, dim> const box, std::size_t const size)
        : box_{box}
        , vec(size, 0)
        , displs(size, 0)

    {
    }

    auto& box() const { return box_; }

    Box<std::uint32_t, dim> box_;
    std::vector<T> vec;
    std::vector<default_span_size_t> displs;
    NdArrayVector<dim, mkn::kul::Span<T, default_span_size_t>> cells{box_.shape()};
};

template<std::size_t dim>
struct TileBoxSpanSet
{
    using Tile_t = Box<int, dim>;

    TileBoxSpanSet(auto const& layout, auto gb, TilingSpec const& tiling,
                   std::size_t const size = 0)
        : box_{layout.AMRBox()}
        , ghost_box_{gb}
        , tiles{box_, tiling}
        , vec(size, 0)
        , displs(size, 0)
    {
    }

    auto& box() const { return ghost_box_; }
    void resize(std::size_t const size)
    {
        vec.resize(size, 0);
        displs.resize(size, 0);
    }

    Box<int, dim> box_;
    Box<std::uint32_t, dim> ghost_box_;
    TileSet<Box<int, dim>> tiles;
    std::vector<Tile_t*> vec;
    std::vector<default_span_size_t> displs;
    NdArrayVector<dim, mkn::kul::Span<Tile_t*, default_span_size_t>> cells{ghost_box_.shape()};
};



// tiling: as the layout's tile sets'
template<typename GridLayout_t>
auto make_nd_span_set_from(GridLayout_t const& layout, auto const ghostboxer,
                           TilingSpec const& tiling)
{
    auto constexpr static dim = GridLayout_t::dimension;

    using NdArrViewer = NdArrayViewer<dim>;

    TileBoxSpanSet<dim> spanset{layout, ghostboxer(layout), tiling};

    auto const patch_ghost_box = ghostboxer(layout);

    NdArrayVector<dim, std::size_t> tiles_per_cell{patch_ghost_box.shape()};

    auto const map = [&](auto const fn) {
        for (auto& tile : spanset.tiles)
            for_each_point(ghostboxer(layout.copy_as(tile)),
                           [&](auto const& bix) { fn(tile, bix); });
    };

    map([&](auto&, auto const& bix) { tiles_per_cell(bix) += 1; });

    spanset.resize(mkn::kul::math::sum(tiles_per_cell));

    std::size_t offset = 0;
    for_each_point(patch_ghost_box, [&](auto const& bix) {
        spanset.cells(bix).set_size(tiles_per_cell(bix));
        auto const idx       = NdArrViewer::idx(patch_ghost_box.shape(), *bix);
        spanset.displs[idx]  = offset;
        offset += spanset.cells(bix).size();
    });

    tiles_per_cell.zero();

    map([&](auto& tile, auto const& bix) {
        auto const idx = NdArrViewer::idx(patch_ghost_box.shape(), *bix);
        spanset.vec[spanset.displs[idx] + tiles_per_cell(bix)] = &tile;
        ++tiles_per_cell(bix);
    });

    for_each_point(patch_ghost_box, [&](auto const& bix) {
        spanset.cells(bix).set_data(
            &spanset.vec[spanset.displs[NdArrViewer::idx(patch_ghost_box.shape(), *bix)]]);
    });

    return spanset;
}



template<typename TileSet_t, typename GridLayout_t>
auto make_nd_span_set_from(TileSet_t& tiles, GridLayout_t const& layout, auto&& ghostboxer)
{
    static_assert(not std::is_const_v<std::remove_reference_t<decltype(tiles)>>);
    auto constexpr static dim      = GridLayout_t::dimension;
    auto constexpr static is_const = std::is_const_v<decltype(tiles)>;
    using value_type               = TileSet_t::value_type;
    using Tile_t      = value_type; // std::conditional_t<is_const, value_type const, value_type>;
    using NdArrViewer = NdArrayViewer<dim>;

    static_assert(not std::is_const_v<Tile_t>);
    assert(tiles.size());

    auto const amr_ghost_box = ghostboxer(layout.AMRBox());

    auto const lcl_box
        = [&](auto const& box) { return as_unsigned(shift(box, amr_ghost_box.lower * -1)); };

    auto const patch_ghost_box = lcl_box(amr_ghost_box);

    NdArrayVector<dim, std::size_t> tiles_per_cell{patch_ghost_box.shape()};

    auto map = [&](auto&& fn) {
        static_assert(not std::is_const_v<decltype(tiles)>);
        for (Tile_t& tile : tiles)
            for_each_point(lcl_box(tile), [&](auto const& bix) { fn(&tile, bix); });
        for (Tile_t& tile : tiles)
            for (auto& box : ghostboxer(tile).remove(tile))
                for_each_point(lcl_box(box), [&](auto const& bix) { fn(&tile, bix); });
    };

    map([&](auto, auto const& bix) { tiles_per_cell(bix) += 1; });

    NdSpanSet<dim, Tile_t*> spanset{patch_ghost_box, mkn::kul::math::sum(tiles_per_cell)};

    std::size_t offset = 0;
    for_each_point(patch_ghost_box, [&](auto const& bix) {
        spanset.cells(bix).set_size(tiles_per_cell(bix));
        auto const idx       = NdArrViewer::idx(patch_ghost_box.shape(), *bix);
        spanset.displs[idx]  = offset;
        offset += spanset.cells(bix).size();
    });

    tiles_per_cell.zero();

    map([&](Tile_t* tile, auto const& bix) {
        auto const idx = NdArrViewer::idx(patch_ghost_box.shape(), *bix);
        spanset.vec[spanset.displs[idx] + tiles_per_cell(bix)] = tile;
        ++tiles_per_cell(bix);
    });

    for_each_point(patch_ghost_box, [&](auto const& bix) {
        spanset.cells(bix).set_data(
            &spanset.vec[spanset.displs[NdArrViewer::idx(patch_ghost_box.shape(), *bix)]]);
    });

    return spanset;
}

template<std::size_t dim, typename T>
auto unique_tiles_for(NdSpanSet<dim, T> const& spanset, Box<std::uint32_t, dim> const& box)
{
    assert(spanset.box() * box);
    std::unordered_set<T> tiles;
    for_each_point(box, [&](auto const& bix) {
        for (auto& tile_ptr : spanset.cells(bix))
            tiles.insert(tile_ptr);
    });

    return tiles;
}


template<std::size_t dim, typename T>
auto unique_tiles_for(NdSpanSet<dim, T> const& spanset, Point<std::uint32_t, dim> const& point)
{
    return unique_tiles_for(spanset, asBox(point));
}



template<std::size_t dim, typename T>
void onBox(NdSpanSet<dim, T> const& spanset, Box<std::uint32_t, dim> const& box, auto&& fn)
{
    for (auto& tp : unique_tiles_for(spanset, box))
        fn(*tp);
}


void check_tile_span_set(auto const& spanset)
{
    for (auto const& span : spanset.cells)
        if (span.size() == 0)
            throw std::runtime_error("bad span");

    for (auto const& span : spanset.cells)
        for (auto const& p : span)
            if (!p)
                throw std::runtime_error("bad pointer");
}


} // namespace damn::core


#endif
