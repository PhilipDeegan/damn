#ifndef DAMN_CORE_DATA_TILES_TILE_PADDING_HPP
#define DAMN_CORE_DATA_TILES_TILE_PADDING_HPP

// how a tile's values of one centering sit in its patch's slice of a field (damn #110's
//  padding strategies, chosen per tile at run time): doc/core/data/tiles/tile_padding.md

#include "damn/core/geometry/centered_box.hpp"
#include "damn/core/geometry/centering.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace damn::core
{
template<typename Type, std::size_t dim>
struct Box;

// the strategies combine: all off is NoPadding (packed)
struct TilePadding
{
    // the tile's first value on a multiple of this many values (AlignedPadding; 0 or 1: packed)
    std::uint32_t align = 1;
    // dual directions as long as primal ones, but the outermost, which nothing strides over
    //  (YeePadding): every centering's rows and planes the same pitch, so fields of different
    //  centerings keep their relative alignment row after row
    bool yee = false;

    MKN_KUL_FN_SIG_RET constexpr bool operator==(TilePadding const&) const = default;
};

template<std::size_t dim>
struct TileShape
{
    std::array<std::uint32_t, dim> shape; // the field's values per direction, ghosts included
    std::array<std::uint32_t, dim> pitch; // the values allocated per direction (>= shape)

    // the distance between neighbours along each direction (C order: the last contiguous)
    MKN_KUL_FN_SIG_RET constexpr std::array<std::size_t, dim> strides() const;
    MKN_KUL_FN_SIG_RET constexpr std::size_t values() const;
};

// a tile's shape and pitch for a centering, ghost width and padding (align places the tile's
//  start, not its shape)
template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr TileShape<dim>
tile_shape(Box<int, dim> const& tile, Centerings<dim> const& centering, std::uint32_t ghost_width,
           TilePadding const& padding);
} // namespace damn::core


namespace damn::core
{
template<std::size_t dim>
constexpr std::array<std::size_t, dim> TileShape<dim>::strides() const
{
    std::array<std::size_t, dim> s{};
    s[dim - 1] = 1;
    for (std::size_t d = dim - 1; d > 0; --d)
        s[d - 1] = s[d] * pitch[d];
    return s;
}

template<std::size_t dim>
constexpr std::size_t TileShape<dim>::values() const
{
    std::size_t n = 1;
    for (auto const p : pitch)
        n *= p;
    return n;
}

template<std::size_t dim>
constexpr TileShape<dim> tile_shape(Box<int, dim> const& tile, Centerings<dim> const& centering,
                                    std::uint32_t const ghost_width, TilePadding const& padding)
{
    auto const nodes = alloc_shape(tile, centering, ghost_width);
    TileShape<dim> s{};
    for (std::size_t d = 0; d < dim; ++d)
        s.shape[d] = s.pitch[d] = nodes[d];
    if (padding.yee)
        for (std::size_t d = 1; d < dim; ++d)
            if (centering[d] == Centering::dual)
                ++s.pitch[d];
    return s;
}
} // namespace damn::core

#endif // DAMN_CORE_DATA_TILES_TILE_PADDING_HPP
