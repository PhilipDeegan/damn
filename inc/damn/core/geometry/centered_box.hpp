#ifndef DAMN_CORE_GEOMETRY_CENTERED_BOX_HPP
#define DAMN_CORE_GEOMETRY_CENTERED_BOX_HPP

// a patch's values of one centering, over (cells, centering, ghost width):
//  doc/core/geometry/centering.md
//   cells: the patch's cell box in the level (AMR) index space
//   local index space: ghosts included, 0 on the first ghost node
//   gw: the ghost width, the same for primal and dual

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"

#include "mkn/kul/math.hpp"
#include "mkn/kul/std/array.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace damn::core
{
// per direction, n cells: the first and last domain index, the last ghost index (local)
MKN_KUL_FN_SIG_RET constexpr std::uint32_t physical_start(std::uint32_t gw) DAMN_ALL;
MKN_KUL_FN_SIG_RET constexpr std::uint32_t physical_end(Centering c, std::uint32_t n,
                                                        std::uint32_t gw) DAMN_ALL;
MKN_KUL_FN_SIG_RET constexpr std::uint32_t ghost_end(Centering c, std::uint32_t n,
                                                     std::uint32_t gw) DAMN_ALL;
// the index of the node of centering c next to (right of) / before (left of) a node of the
//  other centering
MKN_KUL_FN_SIG_RET constexpr std::uint32_t next_index(Centering c, std::uint32_t i) DAMN_ALL;
MKN_KUL_FN_SIG_RET constexpr std::uint32_t prev_index(Centering c, std::uint32_t i) DAMN_ALL;

// the domain's values per direction, and with the ghosts: what to allocate
template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto physical_nodes(Box<int, dim> const& cells,
                                                 Centerings<dim> const& centering) DAMN_ALL;
template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto alloc_shape(Box<int, dim> const& cells,
                                              Centerings<dim> const& centering,
                                              std::uint32_t gw) DAMN_ALL;

// the domain's values and all of them, local index space
template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto
local_domain_box(Box<int, dim> const& cells, Centerings<dim> const& centering, std::uint32_t gw);
template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto
local_ghost_box(Box<int, dim> const& cells, Centerings<dim> const& centering, std::uint32_t gw);

// the domain's values and all of them, AMR index space (a primal direction one node longer)
template<typename T, std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr Box<T, dim> centered_box(Box<T, dim> box,
                                                      Centerings<dim> const& centering);
template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto
centered_ghost_box(Box<int, dim> const& cells, Centerings<dim> const& centering, std::uint32_t gw);

// AMR and local indexes of a cell or a node (the same shift for both centerings)
template<typename T, std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto amr_to_local(Box<int, dim> const& cells, Point<T, dim> const& amr,
                                               std::uint32_t gw) DAMN_ALL;
template<typename T, std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto amr_to_local(Box<int, dim> const& cells, Box<T, dim> const& amr,
                                               std::uint32_t gw);
template<typename T, std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto local_to_amr(Box<int, dim> const& cells,
                                               Point<T, dim> const& local, std::uint32_t gw);
template<typename T, std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto local_to_amr(Box<int, dim> const& cells, Box<T, dim> const& local,
                                               std::uint32_t gw);

// the position of an AMR index (a dual one half a cell up), a cell's centre and volume
template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto coordinate(std::array<double, dim> const& dx,
                                             Point<int, dim> const& amr,
                                             Centerings<dim> const& centering) DAMN_ALL;
template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto cell_center(std::array<double, dim> const& dx,
                                              Point<int, dim> const& amr) DAMN_ALL;
template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr double cell_volume(std::array<double, dim> const& dx) DAMN_ALL;

// a point moved by +1 / -1 along direction d
template<auto d, typename T, std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto next(Point<T, dim> p) DAMN_ALL;
template<auto d, typename T, std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr auto previous(Point<T, dim> p) DAMN_ALL;
} // namespace damn::core


namespace damn::core
{
constexpr std::uint32_t physical_start(std::uint32_t const gw) DAMN_ALL
{
    return gw;
}

constexpr std::uint32_t physical_end(Centering const c, std::uint32_t const n,
                                     std::uint32_t const gw) DAMN_ALL
{
    return gw + n - dual_offset(c);
}

constexpr std::uint32_t ghost_end(Centering const c, std::uint32_t const n,
                                  std::uint32_t const gw) DAMN_ALL
{
    return physical_end(c, n, gw) + gw;
}

constexpr std::uint32_t next_index(Centering const c, std::uint32_t const i) DAMN_ALL
{
    return c == Centering::primal ? i + 1 : i;
}

constexpr std::uint32_t prev_index(Centering const c, std::uint32_t const i) DAMN_ALL
{
    return c == Centering::primal ? i : i - 1;
}

template<std::size_t dim>
constexpr auto physical_nodes(Box<int, dim> const& cells, Centerings<dim> const& centering) DAMN_ALL
{
    auto const shape = cells.shape();
    std::array<std::uint32_t, dim> nodes;
    for (std::size_t i = 0; i < dim; ++i)
        nodes[i] = shape[i] + 1 - dual_offset(centering[i]);
    return nodes;
}

template<std::size_t dim>
constexpr auto alloc_shape(Box<int, dim> const& cells, Centerings<dim> const& centering,
                           std::uint32_t const gw) DAMN_ALL
{
    auto nodes = physical_nodes(cells, centering);
    for (auto& n : nodes)
        n += 2 * gw;
    return nodes;
}

template<std::size_t dim>
constexpr auto local_domain_box(Box<int, dim> const& cells, Centerings<dim> const& centering,
                                std::uint32_t const gw)
{
    auto const shape = cells.shape();
    Box<std::uint32_t, dim> box;
    for (std::size_t i = 0; i < dim; ++i)
    {
        box.lower[i] = physical_start(gw);
        box.upper[i] = physical_end(centering[i], shape[i], gw);
    }
    return box;
}

template<std::size_t dim>
constexpr auto local_ghost_box(Box<int, dim> const& cells, Centerings<dim> const& centering,
                               std::uint32_t const gw)
{
    auto const shape = cells.shape();
    Box<std::uint32_t, dim> box;
    for (std::size_t i = 0; i < dim; ++i)
    {
        box.lower[i] = 0;
        box.upper[i] = ghost_end(centering[i], shape[i], gw);
    }
    return box;
}

template<typename T, std::size_t dim>
constexpr Box<T, dim> centered_box(Box<T, dim> box, Centerings<dim> const& centering)
{
    for (std::size_t i = 0; i < dim; ++i)
        if (centering[i] == Centering::primal)
            ++box.upper[i];
    return box;
}

template<std::size_t dim>
constexpr auto centered_ghost_box(Box<int, dim> const& cells, Centerings<dim> const& centering,
                                  std::uint32_t const gw)
{
    return grow(centered_box(cells, centering), mkn::kul::ConstArray<std::uint32_t, dim>(gw));
}

template<typename T, std::size_t dim>
constexpr auto amr_to_local(Box<int, dim> const& cells, Point<T, dim> const& amr,
                            std::uint32_t const gw) DAMN_ALL
{
    static_assert(std::is_integral_v<T>);
    Point<std::uint32_t, dim> local;
    for (std::size_t i = 0; i < dim; ++i)
    {
        int const l = static_cast<int>(amr[i]) - (cells.lower[i] - static_cast<int>(gw));
        assert(l >= 0);
        local[i] = static_cast<std::uint32_t>(l);
    }
    return local;
}

template<typename T, std::size_t dim>
constexpr auto amr_to_local(Box<int, dim> const& cells, Box<T, dim> const& amr,
                            std::uint32_t const gw)
{
    return Box<std::uint32_t, dim>{amr_to_local(cells, amr.lower, gw),
                                   amr_to_local(cells, amr.upper, gw)};
}

template<typename T, std::size_t dim>
constexpr auto local_to_amr(Box<int, dim> const& cells, Point<T, dim> const& local,
                            std::uint32_t const gw)
{
    static_assert(std::is_integral_v<T>);
    Point<int, dim> amr;
    for (std::size_t i = 0; i < dim; ++i)
        amr[i] = static_cast<int>(local[i]) + (cells.lower[i] - static_cast<int>(gw));
    return amr;
}

template<typename T, std::size_t dim>
constexpr auto local_to_amr(Box<int, dim> const& cells, Box<T, dim> const& local,
                            std::uint32_t const gw)
{
    return Box<int, dim>{local_to_amr(cells, local.lower, gw),
                         local_to_amr(cells, local.upper, gw)};
}

template<std::size_t dim>
constexpr auto coordinate(std::array<double, dim> const& dx, Point<int, dim> const& amr,
                          Centerings<dim> const& centering) DAMN_ALL
{
    Point<double, dim> x;
    for (std::size_t i = 0; i < dim; ++i)
        x[i] = (static_cast<double>(amr[i]) + 0.5 * dual_offset(centering[i])) * dx[i];
    return x;
}

template<std::size_t dim>
constexpr auto cell_center(std::array<double, dim> const& dx, Point<int, dim> const& amr) DAMN_ALL
{
    return coordinate(dx, amr, dual_centering<dim>());
}

template<std::size_t dim>
constexpr double cell_volume(std::array<double, dim> const& dx) DAMN_ALL
{
    return mkn::kul::math::product(dx, 1.0);
}

template<auto d, typename T, std::size_t dim>
constexpr auto next(Point<T, dim> p) DAMN_ALL
{
    ++p[static_cast<std::size_t>(d)];
    return p;
}

template<auto d, typename T, std::size_t dim>
constexpr auto previous(Point<T, dim> p) DAMN_ALL
{
    --p[static_cast<std::size_t>(d)];
    return p;
}
} // namespace damn::core

#endif // DAMN_CORE_GEOMETRY_CENTERED_BOX_HPP
