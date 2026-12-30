#ifndef DAMN_MPI_LEVEL_TRANSFERS_HPP
#define DAMN_MPI_LEVEL_TRANSFERS_HPP

// a hierarchy's level data moved within a level (copy_level) and between levels (refine_level,
//  coarsen_level): damn::mpi's over ranks, damn::amr's on one. Tiled fields on leased untiled
//  temporaries (doc/amr/leases.md), untiled ones by accessors resolved once:
//  doc/mpi/level_transfers.md

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/copy.hpp"
#include "damn/amr/copy_dao.hpp"
#include "damn/amr/field_access.hpp"
#include "damn/amr/inter_level.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/amr/untiled.hpp"

#include "damn/mpi/copy.hpp"
#include "damn/mpi/inter_level.hpp"

#include <any>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <utility>
#include <vector>

namespace damn::mpi
{
// level ln's copy (how: damn::amr's copy operations) of pairs in ld, by access
template<std::size_t dim>
void copy_level(amr::cartesian::Hierarchy<dim>& h, std::size_t ln, auto how, auto const& pairs,
                auto const& access, auto& ld);
// body() with the pairs' tiled fields leased on ld: the destinations as how writes them first
//  (they win), the sources read
void with_copy_leases(auto& ld, auto how, auto const& pairs, auto&& body);
// how's accessors of key's resources on ld's patches: resolved once into cache (by key) for
//  untiled patches, a copy not leaving its region; else by name
auto const& copy_access(auto& cache, auto& ld, std::string const& key, auto const& resources,
                        auto how);
// from coarse (level ln - 1) into fine (level ln), the pairs' fields at alpha in the coarser
//  level's step: accessors resolved once into h for untiled patches, else by name
template<std::size_t dim>
void refine_level(amr::cartesian::Hierarchy<dim>& h, std::size_t ln, auto const& op,
                  amr::LevelRegion region, std::vector<amr::LevelPair> const& pairs, auto& fine,
                  auto& coarse, double alpha = 0);
// as refine_level, by access (the client's: its particle arrays')
template<std::size_t dim>
void refine_level_by(amr::cartesian::Hierarchy<dim>& h, std::size_t ln, auto const& op,
                     amr::LevelRegion region, std::vector<amr::LevelPair> const& pairs,
                     auto const& access, auto& fine, auto& coarse);
// from fine (level ln) onto coarse (level ln - 1), the pairs' fields
template<std::size_t dim>
void coarsen_level(amr::cartesian::Hierarchy<dim>& h, std::size_t ln, auto const& op,
                   std::vector<amr::LevelPair> const& pairs, auto& fine, auto& coarse);
} // namespace damn::mpi

namespace damn::mpi::detail
{
// a level data's patch type; either level of a pair tiled (their schedules go by name)
template<typename LD>
using patch_of_t = std::decay_t<decltype(*std::declval<LD&>().data[0])>;
template<typename FineLD, typename CoarseLD>
inline constexpr bool any_tiled_v
    = amr::TiledFieldsPatch<patch_of_t<FineLD>> or amr::TiledFieldsPatch<patch_of_t<CoarseLD>>;
template<typename FineLD, typename CoarseLD>
using level_access_t
    = std::vector<amr::LevelFieldAccess<{.coarse = patch_of_t<CoarseLD>::field_ghost_width,
                                         .fine   = patch_of_t<FineLD>::field_ghost_width}>>;

template<typename LD, amr::Region region, amr::Arrival arrival>
    requires(region != amr::Region::Leaving and !amr::TiledFieldsPatch<patch_of_t<LD>>)
auto const& copy_access(auto& cache, LD& ld, std::string const& key, auto const& resources,
                        amr::CopyOp<region, arrival>);
auto const& copy_access(auto&, auto&, std::string const&, auto const&, auto);

// fn(how refine / coarsen reach the pairs' resources): accessors when resolved (untiled
//  fields), else by name; tiled patches by name only (their accessors are not even compiled:
//  a tiled grid has no point access)
template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires any_tiled_v<FineLD, CoarseLD>
void with_level_access(amr::cartesian::Hierarchy<dim>&, FineLD&, CoarseLD&,
                       std::vector<amr::LevelPair> const&, auto&& fn);
template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires(!any_tiled_v<FineLD, CoarseLD>)
void with_level_access(amr::cartesian::Hierarchy<dim>& h, FineLD& fine, CoarseLD& coarse,
                       std::vector<amr::LevelPair> const& pairs, auto&& fn);

// tiled fields: the pairs' names leased on both levels (the plans read them on both), the
//  written ones first: fill (refine: the fine ones, coarsen: the coarse ones)
template<typename FineLD, typename CoarseLD>
    requires any_tiled_v<FineLD, CoarseLD>
void lease_level_pairs(amr::Leases& leases, FineLD& fine_ld, CoarseLD& coarse_ld,
                       std::vector<amr::LevelPair> const& pairs, bool refine);
template<typename FineLD, typename CoarseLD>
    requires(!any_tiled_v<FineLD, CoarseLD>)
void lease_level_pairs(amr::Leases&, FineLD&, CoarseLD&, std::vector<amr::LevelPair> const&, bool);

// h's cached accessors of the pairs; null: by name (no patch of either level here yet)
template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires(!any_tiled_v<FineLD, CoarseLD>)
auto const* level_access(amr::cartesian::Hierarchy<dim>& h, FineLD& fine, CoarseLD& coarse,
                         std::vector<amr::LevelPair> const& pairs);
} // namespace damn::mpi::detail

namespace damn::mpi
{
template<std::size_t dim>
void copy_level(amr::cartesian::Hierarchy<dim>& h, std::size_t const ln, auto const how,
                auto const& pairs, auto const& access, auto& ld)
{
    auto& n = h.levels[ln].links.neighbours;
    if (h.mpi())
        damn::mpi::copy(how, n, pairs, ld, access);
    else
        damn::amr::copy(how, n, pairs, ld, access);
}

void with_copy_leases(auto& ld, auto const how, auto const& pairs, auto&& body)
{
    static thread_local std::vector<std::string> dst, src; // read by the leases' add only
    dst.clear(), src.clear();
    for (auto const& r : pairs)
        dst.push_back(r.dst), src.push_back(r.src);
    amr::Leases leases;
    auto constexpr write = amr::lease_of<std::decay_t<decltype(how)>>();
    leases.add(ld, dst, write);
    leases.add(ld, src, write == amr::Lease::sum ? amr::Lease::read_summed : amr::Lease::read);
    body();
}

auto const& copy_access(auto& cache, auto& ld, std::string const& key, auto const& resources,
                        auto const how)
{
    return detail::copy_access(cache, ld, key, resources, how);
}

template<std::size_t dim>
void refine_level(amr::cartesian::Hierarchy<dim>& h, std::size_t const ln, auto const& op,
                  amr::LevelRegion const region, std::vector<amr::LevelPair> const& pairs,
                  auto& fine, auto& coarse, double const alpha)
{
    auto& map = *h.levels[ln].links.to_coarser;
    amr::Leases leases;
    detail::lease_level_pairs(leases, fine, coarse, pairs, /*refine=*/true);
    detail::with_level_access(h, fine, coarse, pairs, [&](auto const& access) {
        if (h.mpi())
            damn::mpi::refine(op, region, map, pairs, access, coarse, fine, alpha);
        else
            damn::amr::refine(op, region, map, pairs, access, coarse, fine, alpha);
    });
}

template<std::size_t dim>
void refine_level_by(amr::cartesian::Hierarchy<dim>& h, std::size_t const ln, auto const& op,
                     amr::LevelRegion const region, std::vector<amr::LevelPair> const& pairs,
                     auto const& access, auto& fine, auto& coarse)
{
    auto& map = *h.levels[ln].links.to_coarser;
    amr::Leases leases;
    detail::lease_level_pairs(leases, fine, coarse, pairs, /*refine=*/true);
    if (h.mpi())
        damn::mpi::refine(op, region, map, pairs, access, coarse, fine);
    else
        damn::amr::refine(op, region, map, pairs, access, coarse, fine);
}

template<std::size_t dim>
void coarsen_level(amr::cartesian::Hierarchy<dim>& h, std::size_t const ln, auto const& op,
                   std::vector<amr::LevelPair> const& pairs, auto& fine, auto& coarse)
{
    auto& map = *h.levels[ln].links.to_coarser;
    amr::Leases leases;
    detail::lease_level_pairs(leases, fine, coarse, pairs, /*refine=*/false);
    detail::with_level_access(h, fine, coarse, pairs, [&](auto const& access) {
        if (h.mpi())
            damn::mpi::coarsen(op, map, pairs, access, fine, coarse);
        else
            damn::amr::coarsen(op, map, pairs, access, fine, coarse);
    });
}
} // namespace damn::mpi

namespace damn::mpi::detail
{
template<typename LD, amr::Region region, amr::Arrival arrival>
    requires(region != amr::Region::Leaving and !amr::TiledFieldsPatch<patch_of_t<LD>>)
auto const& copy_access(auto& cache, LD& ld, std::string const& key, auto const& resources,
                        amr::CopyOp<region, arrival>)
{
    using Patch_t = patch_of_t<LD>;
    auto it       = cache.find(key);
    if (it == cache.end())
    {
        if (amr::size(ld) == 0) // no patch here: never called, one per pair all the same
        {
            // per count of pairs, each kept: an earlier result is not resized by a later one
            static thread_local std::map<std::size_t,
                                         std::vector<amr::FieldAccess<Patch_t::field_ghost_width>>>
                none;
            return none.try_emplace(resources.size(), resources.size()).first->second;
        }
        it = cache
                 .emplace(key,
                          amr::field_access<Patch_t::field_ghost_width>(*ld.data[0], resources))
                 .first;
    }
    amr::fill_grid_tables(ld); // a regrid's new patches too, before the copy's tasks
    return it->second;
}

auto const& copy_access(auto&, auto&, std::string const&, auto const&, auto)
{
    return amr::by_name;
}

template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires any_tiled_v<FineLD, CoarseLD>
void with_level_access(amr::cartesian::Hierarchy<dim>&, FineLD&, CoarseLD&,
                       std::vector<amr::LevelPair> const&, auto&& fn)
{
    fn(amr::by_name);
}

template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires(!any_tiled_v<FineLD, CoarseLD>)
void with_level_access(amr::cartesian::Hierarchy<dim>& h, FineLD& fine, CoarseLD& coarse,
                       std::vector<amr::LevelPair> const& pairs, auto&& fn)
{
    if (auto const* access = detail::level_access(h, fine, coarse, pairs))
        fn(*access);
    else
        fn(amr::by_name);
}

template<typename FineLD, typename CoarseLD>
    requires any_tiled_v<FineLD, CoarseLD>
void lease_level_pairs(amr::Leases& leases, FineLD& fine_ld, CoarseLD& coarse_ld,
                       std::vector<amr::LevelPair> const& pairs, bool const refine)
{
    static thread_local std::vector<std::string> fine, coarser, all; // read by add only
    fine.clear(), coarser.clear();
    for (auto const& p : pairs)
    {
        fine.push_back(p.fine);
        coarser.push_back(p.coarse);
        if (!p.coarse_new.empty())
            coarser.push_back(p.coarse_new);
    }
    all.assign(fine.begin(), fine.end());
    all.insert(all.end(), coarser.begin(), coarser.end());
    if (refine)
        leases.add(fine_ld, fine, amr::Lease::fill);
    else
        leases.add(coarse_ld, coarser, amr::Lease::fill);
    leases.add(fine_ld, all, amr::Lease::read);
    leases.add(coarse_ld, all, amr::Lease::read);
}

template<typename FineLD, typename CoarseLD>
    requires(!any_tiled_v<FineLD, CoarseLD>)
void lease_level_pairs(amr::Leases&, FineLD&, CoarseLD&, std::vector<amr::LevelPair> const&, bool)
{
}

template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires(!any_tiled_v<FineLD, CoarseLD>)
auto const* level_access(amr::cartesian::Hierarchy<dim>& h, FineLD& fine, CoarseLD& coarse,
                         std::vector<amr::LevelPair> const& pairs)
{
    using F        = patch_of_t<FineLD>;
    using C        = patch_of_t<CoarseLD>;
    using Access_t = level_access_t<FineLD, CoarseLD>;
    using Cached_t = std::optional<Access_t>;
    using Key_t    = amr::cartesian::Hierarchy<dim>::AccessKey;
    std::type_index const fine_t{typeid(F)}, coarse_t{typeid(C)};
    // looked up by reference: the pairs copied into a key once, when first resolved
    auto it = h.level_access.find(
        std::tuple<std::type_index, std::type_index, std::vector<amr::LevelPair> const&>{
            fine_t, coarse_t, pairs});
    if (it == h.level_access.end())
    {
        if (amr::size(fine) == 0 or amr::size(coarse) == 0)
            return static_cast<Access_t const*>(nullptr);
        it = h.level_access
                 .emplace(Key_t{fine_t, coarse_t, pairs},
                          amr::level_field_access<{.coarse = C::field_ghost_width,
                                                   .fine   = F::field_ghost_width}>(
                              *coarse.data[0], *fine.data[0], pairs))
                 .first;
    }
    auto const& cached = std::any_cast<Cached_t const&>(it->second);
    if (!cached)
        return static_cast<Access_t const*>(nullptr);
    amr::fill_grid_tables(fine);
    amr::fill_grid_tables(coarse);
    return &*cached;
}
} // namespace damn::mpi::detail

#endif // DAMN_MPI_LEVEL_TRANSFERS_HPP
