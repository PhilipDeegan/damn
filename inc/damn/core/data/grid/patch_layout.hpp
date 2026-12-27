#ifndef DAMN_CORE_DATA_GRID_PATCH_LAYOUT_HPP
#define DAMN_CORE_DATA_GRID_PATCH_LAYOUT_HPP

// one patch's mesh, and free functions over it for a quantity or a centering:
//  doc/core/data/grid/patch_layout.md

#include "damn/core/data/clusters.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/centered_box.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace damn::core
{
// options_: the client's, with dimension and field_ghost_width
template<auto options_>
struct PatchLayout
{
    auto static constexpr options              = options_;
    std::size_t static constexpr dimension     = options.dimension;
    std::uint32_t static constexpr ghost_width = options.field_ghost_width;
    using AMRBox_t                             = Box<int, dimension>;

    AMRBox_t cells{}; // in the level (AMR) index space
    std::array<double, dimension> dx{};
    Point<double, dimension> origin{}; // the first cell's lower corner
    int level = 0;
    // the tiling of the patch's tile sets, null: default_tiling()
    TilingSpec const* tiling = nullptr;
    // the level's clusters (clusters.hpp), null: a patch each
    ClustersSpec const* clusters = nullptr;
};

template<typename T>
concept IsPatchLayout
    = requires { T::options; } && std::derived_from<std::decay_t<T>, PatchLayout<T::options>>;

// qty: a quantity (the client's centering<dim>(qty)), anything carrying one, or a centering
template<auto o>
MKN_KUL_FN_SIG_RET constexpr auto centering(PatchLayout<o> const& L, auto const& qty) DAMN_ALL;

// sizes and boxes: what to allocate (ghosts included), the domain's values; the domain's values
//  and all of them, local index space (ghosts included, the first ghost node at 0); the same in
//  the AMR index space
template<auto o>
MKN_KUL_FN_SIG_RET constexpr auto cell_count(PatchLayout<o> const& L) DAMN_ALL;
template<auto o>
MKN_KUL_FN_SIG_RET constexpr auto alloc_shape(PatchLayout<o> const& L, auto const& qty) DAMN_ALL;
template<auto o>
MKN_KUL_FN_SIG_RET constexpr auto physical_nodes(PatchLayout<o> const& L, auto const& qty) DAMN_ALL;
template<auto o>
MKN_KUL_FN_SIG_RET constexpr auto domain_box(PatchLayout<o> const& L, auto const& qty) DAMN_ALL;
template<auto o>
MKN_KUL_FN_SIG_RET constexpr auto ghost_box(PatchLayout<o> const& L, auto const& qty) DAMN_ALL;
template<auto o>
MKN_KUL_FN_SIG_RET constexpr auto centered_box(PatchLayout<o> const& L, auto const& qty) DAMN_ALL;
template<auto o>
MKN_KUL_FN_SIG_RET constexpr auto centered_ghost_box(PatchLayout<o> const& L,
                                                     auto const& qty) DAMN_ALL;

// index spaces
template<auto o, typename T>
MKN_KUL_FN_SIG_RET constexpr auto to_local(PatchLayout<o> const& L,
                                           Point<T, PatchLayout<o>::dimension> const& amr) DAMN_ALL;
template<auto o, typename T>
MKN_KUL_FN_SIG_RET constexpr auto to_local(PatchLayout<o> const& L,
                                           Box<T, PatchLayout<o>::dimension> const& amr);
template<auto o, typename T>
MKN_KUL_FN_SIG_RET constexpr auto to_amr(PatchLayout<o> const& L,
                                         Point<T, PatchLayout<o>::dimension> const& local);
template<auto o, typename T>
MKN_KUL_FN_SIG_RET constexpr auto to_amr(PatchLayout<o> const& L,
                                         Box<T, PatchLayout<o>::dimension> const& local);
// fn(amr_index, local_index) for each point of an AMR box
template<auto o>
void for_each_amr_local(PatchLayout<o> const& L, auto const& amr, auto&& fn);

// physical space, from the layout's origin: the position of an AMR index of qty, a cell's
//  centre, volume, 1 / dx
template<auto o>
MKN_KUL_FN_SIG_RET constexpr auto
coordinate(PatchLayout<o> const& L, auto const& qty,
           Point<int, PatchLayout<o>::dimension> const& amr) DAMN_ALL;
template<auto o>
MKN_KUL_FN_SIG_RET constexpr auto
cell_center(PatchLayout<o> const& L, Point<int, PatchLayout<o>::dimension> const& amr) DAMN_ALL;
template<auto o>
MKN_KUL_FN_SIG_RET constexpr double cell_volume(PatchLayout<o> const& L) DAMN_ALL;
template<auto o>
MKN_KUL_FN_SIG_RET constexpr auto inverse_mesh_size(PatchLayout<o> const& L) DAMN_ALL;

// the layout of a sub box of the patch's cells, the same level and mesh size, its origin in the
//  same frame
template<auto o>
MKN_KUL_FN_SIG_RET PatchLayout<o> sub_layout(PatchLayout<o> const& L,
                                             Box<int, PatchLayout<o>::dimension> const& box);
} // namespace damn::core


namespace damn::core
{
template<auto o>
constexpr auto centering(PatchLayout<o> const&, auto const& qty) DAMN_ALL
{
    return centering<PatchLayout<o>::dimension>(qty);
}

template<auto o>
constexpr auto cell_count(PatchLayout<o> const& L) DAMN_ALL
{
    return L.cells.shape().template toArray<std::uint32_t>();
}

template<auto o>
constexpr auto alloc_shape(PatchLayout<o> const& L, auto const& qty) DAMN_ALL
{
    return alloc_shape(L.cells, centering(L, qty), PatchLayout<o>::ghost_width);
}

template<auto o>
constexpr auto physical_nodes(PatchLayout<o> const& L, auto const& qty) DAMN_ALL
{
    return physical_nodes(L.cells, centering(L, qty));
}

template<auto o>
constexpr auto domain_box(PatchLayout<o> const& L, auto const& qty) DAMN_ALL
{
    return local_domain_box(L.cells, centering(L, qty), PatchLayout<o>::ghost_width);
}

template<auto o>
constexpr auto ghost_box(PatchLayout<o> const& L, auto const& qty) DAMN_ALL
{
    return local_ghost_box(L.cells, centering(L, qty), PatchLayout<o>::ghost_width);
}

template<auto o>
constexpr auto centered_box(PatchLayout<o> const& L, auto const& qty) DAMN_ALL
{
    return centered_box(L.cells, centering(L, qty));
}

template<auto o>
constexpr auto centered_ghost_box(PatchLayout<o> const& L, auto const& qty) DAMN_ALL
{
    return centered_ghost_box(L.cells, centering(L, qty), PatchLayout<o>::ghost_width);
}

template<auto o, typename T>
constexpr auto to_local(PatchLayout<o> const& L,
                        Point<T, PatchLayout<o>::dimension> const& amr) DAMN_ALL
{
    return amr_to_local(L.cells, amr, PatchLayout<o>::ghost_width);
}

template<auto o, typename T>
constexpr auto to_local(PatchLayout<o> const& L, Box<T, PatchLayout<o>::dimension> const& amr)
{
    return amr_to_local(L.cells, amr, PatchLayout<o>::ghost_width);
}

template<auto o, typename T>
constexpr auto to_amr(PatchLayout<o> const& L, Point<T, PatchLayout<o>::dimension> const& local)
{
    return local_to_amr(L.cells, local, PatchLayout<o>::ghost_width);
}

template<auto o, typename T>
constexpr auto to_amr(PatchLayout<o> const& L, Box<T, PatchLayout<o>::dimension> const& local)
{
    return local_to_amr(L.cells, local, PatchLayout<o>::ghost_width);
}

template<auto o>
void for_each_amr_local(PatchLayout<o> const& L, auto const& amr, auto&& fn)
{
    for_each_point_zip(amr, to_local(L, amr), fn);
}

template<auto o>
constexpr auto coordinate(PatchLayout<o> const& L, auto const& qty,
                          Point<int, PatchLayout<o>::dimension> const& amr) DAMN_ALL
{
    auto x = coordinate(L.dx, amr - L.cells.lower, centering(L, qty));
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] += L.origin[i];
    return x;
}

template<auto o>
constexpr auto cell_center(PatchLayout<o> const& L,
                           Point<int, PatchLayout<o>::dimension> const& amr) DAMN_ALL
{
    return coordinate(L, dual_centering<PatchLayout<o>::dimension>(), amr);
}

template<auto o>
constexpr double cell_volume(PatchLayout<o> const& L) DAMN_ALL
{
    return cell_volume(L.dx);
}

template<auto o>
constexpr auto inverse_mesh_size(PatchLayout<o> const& L) DAMN_ALL
{
    std::array<double, PatchLayout<o>::dimension> inv{};
    for (std::size_t i = 0; i < inv.size(); ++i)
        inv[i] = 1. / L.dx[i];
    return inv;
}

template<auto o>
PatchLayout<o> sub_layout(PatchLayout<o> const& L, Box<int, PatchLayout<o>::dimension> const& box)
{
    PatchLayout<o> sub = L;
    sub.cells          = box;
    for (std::size_t i = 0; i < PatchLayout<o>::dimension; ++i)
        sub.origin[i] = L.origin[i] + L.dx[i] * (box.lower[i] - L.cells.lower[i]);
    return sub;
}
} // namespace damn::core

#endif // DAMN_CORE_DATA_GRID_PATCH_LAYOUT_HPP
