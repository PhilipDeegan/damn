#ifndef DAMN_AMR_UNSET_VALUES_HPP
#define DAMN_AMR_UNSET_VALUES_HPP

// a debug check that a level's fields are set over their ghost boxes: a NaN where nothing filled
//  them (a client's fields start as NaN), past a non periodic domain boundary not looked at

// IWYU pragma: no_forward_declare damn::core::Point
// IWYU pragma: no_forward_declare damn::core::Box
// first_unset's ghost_box / domain_box / value are found by ADL on the resource
// IWYU pragma: no_include "damn/amr/cell_items.hpp"
// IWYU pragma: no_include "damn/core/geometry/coordinates.hpp"
// IWYU pragma: no_include "damn/core/data/tiles/tile_padding.hpp"
// IWYU pragma: no_include "damn/core/data/clusters.hpp"

#include "damn/core/def.hpp"
#include "damn/core/geometry/box.hpp" // IWYU pragma: keep (Box)
#include "damn/core/geometry/box_spans.hpp"

#include "damn/amr/box_data.hpp"
#include "damn/amr/field_resource.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/untiled.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace damn::amr
{
// the first point of a field resource's ghost box that is NaN (nothing filled it), points past
//  a non periodic domain boundary skipped; std::nullopt for other resources
template<typename Resource, std::size_t dim>
MKN_KUL_FN_SIG_RET std::optional<core::Point<int, dim>>
first_unset(Resource const& r, core::Box<int, dim> const& cells, core::Box<int, dim> const& domain,
            std::array<bool, dim> const& periodic);

// a value nothing set: NaN, any component of one with components (an array)
template<typename T>
MKN_KUL_FN_SIG_RET bool unset(T const& v);

// DAMN_DEBUG: throws at the first point of names' fields nothing set in ld, level ln's data in h
//  (where: the caller, for the message); only: those patches (a copy over a subgraph fills its
//  destinations' only), none: all. Tiled fields checked on untiled temporaries
template<std::size_t dim, typename Lattice>
void check_set(Hierarchy<dim, Lattice> const& h, auto& ld, std::size_t ln,
               std::vector<std::string> const& names, std::string const& where,
               std::vector<std::size_t> const* only = nullptr);



template<typename T>
bool unset(T const& v)
{
    if constexpr (std::is_floating_point_v<T>)
        return std::isnan(v);
    else if constexpr (std::ranges::range<T>)
        return std::ranges::any_of(v, [](auto const& c) { return unset(c); });
    else
        return false;
}

template<typename Resource, std::size_t dim>
std::optional<core::Point<int, dim>>
first_unset(Resource const& r, core::Box<int, dim> const& cells, core::Box<int, dim> const& domain,
            std::array<bool, dim> const& periodic)
{
    if constexpr (!BoxData<Resource, dim>)
        return std::nullopt;
    else
    {
        auto box          = ghost_box(r, cells);
        auto const inside = domain_box(r, domain);
        for (std::size_t d = 0; d < dim; ++d)
        {
            if (periodic[d])
                continue;
            box.lower[d] = std::max(box.lower[d], inside.lower[d]);
            box.upper[d] = std::min(box.upper[d], inside.upper[d]);
        }
        std::optional<core::Point<int, dim>> at;
        core::for_each_point(box, [&](auto const& p) {
            if (!at and unset(value(r, cells, p)))
                at = p;
        });
        return at;
    }
}

template<std::size_t dim, typename Lattice>
void check_set(Hierarchy<dim, Lattice> const& h, auto& ld, std::size_t const ln,
               std::vector<std::string> const& names, std::string const& where,
               std::vector<std::size_t> const* const only)
{
    if constexpr (DAMN_DEBUG)
    {
        auto const domain = level_domain(h, static_cast<int>(ln));
        Leases leases;
        leases.add(ld, names, Lease::read);
        auto const n = only ? only->size() : size(ld);
        for (std::size_t k = 0; k < n; ++k)
            for (auto const i = only ? (*only)[k] : k; auto const& name : names)
                with_resource(ld.data[i], name, [&](auto const& r) {
                    auto const& cells = ld.patches[i].box;
                    auto const at     = damn::amr::first_unset(r, cells, domain, h.periodic);
                    if (!at)
                        return;
                    std::stringstream ss;
                    ss << "damn::amr::check_set (" << where << "): " << name << " unset at " << *at
                       << " of level " << ln << " patch " << cells;
                    throw std::runtime_error(ss.str());
                });
    }
}

} // namespace damn::amr

#endif // DAMN_AMR_UNSET_VALUES_HPP
