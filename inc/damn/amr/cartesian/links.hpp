#ifndef DAMN_AMR_CARTESIAN_LINKS_HPP
#define DAMN_AMR_CARTESIAN_LINKS_HPP

// a level's links: its patches' neighbours on the level, the map to the coarser level, the
//  ghost cells a coarser level fills (level ghosts): doc/amr/cartesian.md

// IWYU pragma: no_forward_declare damn::amr::Topology

#include "damn/core/def.hpp"
#include "damn/core/geometry/box.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/amr/topology.hpp"

#include "mkn/kul/std/array.hpp"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace damn::amr::cartesian
{
// how far a level's data reaches outside a patch, in the level's cells
struct Reach
{
    std::size_t same    = 0; // to its neighbours on the level
    std::size_t coarser = 0; // into the coarser level (a refined ghost's stencil, a split particle)
    std::size_t ghosts  = 0; // its ghost cells: those a coarser level fills
};

template<std::size_t dim>
struct Links
{
    Neighbours<dim> neighbours{};
    std::optional<LevelMap<dim>> to_coarser{}; // none on level 0
    // per patch (in the order given), its ghost cells no patch of the level covers
    std::vector<std::vector<core::Box<int, dim>>> level_ghost_cells{};
};

// level ln's links for rank's patches (in the order of its level data)
template<std::size_t dim, typename Lattice>
MKN_KUL_FN_SIG_RET Links<dim> link(Hierarchy<dim, Lattice> const& h, std::size_t ln,
                                   std::vector<Patch<dim>> const& patches, int rank,
                                   Topology const& topology, Reach const& reach);

} // namespace damn::amr::cartesian

namespace damn::amr::cartesian::detail
{
// box less what level ln's patches cover
template<std::size_t dim, typename Lattice>
MKN_KUL_FN_SIG_RET std::vector<core::Box<int, dim>>
uncovered(Hierarchy<dim, Lattice> const& h, int ln, core::Box<int, dim> const& box);
} // namespace damn::amr::cartesian::detail

namespace damn::amr::cartesian
{

template<std::size_t dim, typename Lattice>
Links<dim> link(Hierarchy<dim, Lattice> const& h, std::size_t const ln,
                std::vector<Patch<dim>> const& patches, int const rank, Topology const& topology,
                Reach const& reach)
{
    auto const l = static_cast<int>(ln); // damn's level numbers, signed: l - 1 below
    Links<dim> links{.neighbours
                     = make_neighbours(h, l, rank, topology, static_cast<int>(reach.same))};
    if (ln == 0)
        return links;
    links.to_coarser  = make_level_map(h, l - 1, rank, topology, static_cast<int>(reach.coarser));
    auto const ghosts = mkn::kul::ConstArray<int, dim>(static_cast<int>(reach.ghosts));
    // the periodic images next to the level's domain are all covered_by_level looks at
    auto const extent = level_domain(h, l).shape();
    for (std::size_t d = 0; d < dim; ++d)
        if (h.periodic[d] and ghosts[d] > extent[d])
            throw std::runtime_error("damn::amr::cartesian::link: level " + std::to_string(ln)
                                     + " ghosts reach " + std::to_string(ghosts[d])
                                     + " cells, wider than its periodic domain ("
                                     + std::to_string(extent[d]) + " cells)");
    links.level_ghost_cells.reserve(patches.size());
    for (auto const& p : patches)
        links.level_ghost_cells.push_back(detail::uncovered(h, l, core::grow(p.box, ghosts)));
    return links;
}

} // namespace damn::amr::cartesian

namespace damn::amr::cartesian::detail
{

template<std::size_t dim, typename Lattice>
std::vector<core::Box<int, dim>> uncovered(Hierarchy<dim, Lattice> const& h, int const ln,
                                           core::Box<int, dim> const& box)
{
    std::vector<core::Box<int, dim>> cells{box};
    for (auto const& covered : covered_by_level(h, ln, box))
    {
        std::vector<core::Box<int, dim>> rest;
        for (auto const& c : cells)
            for (auto const& r : c.remove(covered))
                rest.push_back(r);
        cells = std::move(rest);
    }
    return cells;
}

} // namespace damn::amr::cartesian::detail

#endif // DAMN_AMR_CARTESIAN_LINKS_HPP
