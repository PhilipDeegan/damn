#ifndef DAMN_AMR_NEIGHBOURS_HPP
#define DAMN_AMR_NEIGHBOURS_HPP

// the patches of a level near each of a rank's patches, periodic images included:
// doc/amr/neighbours.md. Geometric; plans kept here, so a regrid drops them

#include "damn/core/def.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/amr/topology.hpp"

#include "mkn/kul/limits.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace damn::amr
{
inline constexpr std::size_t not_local = mkn::kul::max_v<std::size_t>;

template<std::size_t dim>
struct Link
{
    Patch<dim> patch{};            // the linked patch
    core::Point<int, dim> shift{}; // its image is at patch.box + shift (linked level's space)
    Distance distance = Distance::Remote;
    std::size_t local = not_local; // its LevelData index, if this rank holds it
};

// what moves between patches for a resource: from src's resource to dst's (the same name for
// fields, e.g. a patch ghost item resource to a domain one)
struct ResourcePair
{
    std::string src{};
    std::string dst{};

    auto operator<=>(ResourcePair const&) const = default;
};

MKN_KUL_FN_SIG_RET inline std::vector<ResourcePair>
same_names(std::vector<std::string> const& names)
{
    std::vector<ResourcePair> pairs;
    pairs.reserve(names.size());
    for (auto const& name : names)
        pairs.push_back({name, name});
    return pairs;
}

// same_names("Bx", "rho")
MKN_KUL_FN_SIG_RET std::vector<ResourcePair>
same_names(std::convertible_to<std::string> auto const&... names)
    requires(sizeof...(names) > 0)
{
    return {ResourcePair{names, names}...};
}

enum class Region : std::uint8_t {
    Ghosts,  // neighbours' domain points -> my ghost points
    Borders, // neighbours' ghost points -> the same points of mine (ghost boxes overlap)
    Leaving, // neighbours' items outside their domain -> my domain, where their cell is mine
};

// one region of one resource from one linked patch into one patch
template<std::size_t dim>
struct Piece
{
    std::size_t dst = 0; // local patch (LevelData index), not_local for outgoing pieces
    Link<dim> src{};     // where from
    ResourcePair names{};
    core::Box<int, dim> box{}; // dst points (or cells), level index space
    std::size_t offset = 0;    // into the plan's buffer, if it goes through one (bytes)
    std::size_t bytes  = 0;    // field values (0 for items: their number varies)
    int dst_rank       = 0;
    std::uint32_t pair = 0; // its resources' index in the copy's pairs (and accessors)
};

// the pieces of one destination patch and resource pair, summed together (copy.hpp's fold_sums)
template<std::size_t dim>
struct FoldGroup
{
    std::size_t begin = 0, end = 0;             // its pieces' indices: Plan::fold_order[begin, end)
    std::vector<core::Box<int, dim>> covered{}; // the points they cover, as disjoint boxes
    std::size_t points = 0;                     // in covered
};

// from one rank's point of view; both ranks of a transfer make the same pieces in the same
// order, so messages need no description of their content
template<std::size_t dim>
struct Plan
{
    Region region = Region::Ghosts;
    std::vector<Piece<dim>> pieces{};
    std::vector<Piece<dim>> outgoing{};
    std::vector<std::byte> buffer{}; // local pieces' values (sums, maxes, released), kept
    std::map<int, std::vector<std::byte>> sent{}, received{}; // per peer rank, kept as well
    std::shared_ptr<void> device{};    // device_copy.hpp's pieces table (GPU builds), kept as well
    std::shared_ptr<void> in_flight{}; // mpi/copy.hpp's per peer schedule (mpi::Copy), kept as well

    // per other rank sending me pieces (rank order): their indices in pieces, in plan order
    std::vector<std::pair<int, std::vector<std::size_t>>> from{};
    // Borders: pieces by destination and resource pair, then their source's image in the
    //  destination's space (fold_sums' order), and the groups of one destination and pair
    std::vector<std::size_t> fold_order{};
    std::vector<FoldGroup<dim>> fold_groups{};
    // per destination patch + 1 (CSR): its fold_groups, summed in order by one task (pairs of
    //  other sources may share its destination resource)
    std::vector<std::size_t> fold_at{};
    std::vector<std::byte const*> sources{}; // per piece, its values for fold_sums (per copy)
    // Leaving: per destination resource, its first piece (cell_items::appended once each)
    std::vector<std::size_t> appended{};
    // the local pieces per destination patch, plan order: core::fan_out's tasks (pieces of a
    //  destination overlap at corners, the later's values kept)
    std::vector<std::vector<std::size_t>> by_dst{};
    // a local piece's source is another destination's resource: items appended in order (an
    //  append may move the items another task reads)
    bool appends_in_order = false;
};

template<std::size_t dim>
struct Neighbours
{
    // a tuple: found by a tuple of references (std::less<>), the pairs not copied per copy
    using PlanKey = std::tuple<Region, std::vector<ResourcePair>, std::size_t>; // + its slot

    int level = 0;
    int rank  = 0;
    int reach = 0;
    std::vector<Patch<dim>> built_on{};     // the level's patches when built
    std::vector<Patch<dim>> local{};        // this rank's, in LevelData order
    std::vector<std::vector<Link<dim>>> of; // of[i]: links of local[i]
    // other ranks' patches near mine, in level order, with all their links: I send them what
    // the links to my patches give, the others decide which image of a point fills a ghost
    std::vector<std::pair<Patch<dim>, std::vector<Link<dim>>>> remote{};
    // copy.hpp's, by region, resources and slot (mpi::Copy's lane: copies of the same in flight
    //  together each their own buffers and schedule)
    std::map<PlanKey, Plan<dim>, std::less<>> plans{};
};


// level ln's neighbours of rank's patches
template<std::size_t dim, typename Lattice>
MKN_KUL_FN_SIG_RET Neighbours<dim> make_neighbours(Hierarchy<dim, Lattice> const& h, int const ln,
                                                   int const rank, Topology const& topology,
                                                   int const reach)
{
    DAMN_LOG_SCOPE(1, "damn::amr::make_neighbours");
    if (!level_exists(h, ln))
        throw std::runtime_error("damn::amr::make_neighbours: no level " + std::to_string(ln));
    if (reach < 0)
        throw std::runtime_error("damn::amr::make_neighbours: negative reach");

    auto const& level = h.levels[ln];

    std::vector<core::Point<int, dim>> shifts{core::Point<int, dim>{}};
    for (auto const& s : periodic_shifts(h, ln))
        shifts.push_back(s);

    Neighbours<dim> n{ln, rank, reach, level.patches, local_patches(level, rank), {}, {}, {}};

    std::map<std::uint32_t, std::size_t> local_index_of;
    for (std::size_t i = 0; i < n.local.size(); ++i)
        local_index_of[n.local[i].id] = i;

    // dst's links to the level's patches (only to rank's if mine_only), in level order: every
    // rank makes the same links for a pair of patches, so their pieces come in the same order
    auto const links_of = [&](Patch<dim> const& dst, bool const mine_only) {
        std::vector<Link<dim>> links;
        auto const reach_of_dst = core::grow(dst.box, reach);
        for (auto const& src : level.patches)
            for (auto const& shift : shifts)
            {
                bool const self = src.id == dst.id;
                if ((self and shift == core::Point<int, dim>{}) or (mine_only and src.rank != rank))
                    continue;
                if (!(reach_of_dst * core::shift(core::grow(src.box, reach), shift)))
                    continue;

                auto const found = local_index_of.find(src.id);
                links.push_back({src, shift,
                                 self ? Distance::Self : distance(topology, dst.rank, src.rank),
                                 found == local_index_of.end() ? not_local : found->second});
            }
        return links;
    };

    for (auto const& dst : n.local)
        n.of.push_back(links_of(dst, false));

    if (!n.local.empty())
        for (auto const& dst : level.patches)
            if (dst.rank != rank)
                if (auto links = links_of(dst, false);
                    std::any_of(links.begin(), links.end(),
                                [](auto const& l) { return l.local != not_local; }))
                    n.remote.emplace_back(dst, std::move(links));

    return n;
}

// true if level still has the patches the neighbours were built on
template<std::size_t dim>
MKN_KUL_FN_SIG_RET bool is_current(Neighbours<dim> const& n, Level<dim> const& level)
{
    return n.level == level.number and n.built_on == level.patches;
}

// n's links from a patch src into a patch dst for which keep(dst, src) (amr::Patch's), no plans:
//  copies between some patches only (a cluster's). keep alike on every rank, as both ends of a
//  transfer make its pieces from the links
template<std::size_t dim>
MKN_KUL_FN_SIG_RET Neighbours<dim> subgraph(Neighbours<dim> const& n, auto const& keep)
{
    Neighbours<dim> sub{n.level, n.rank, n.reach, n.built_on, n.local, {}, {}, {}};
    auto const kept = [&](Patch<dim> const& dst, std::vector<Link<dim>> const& links) {
        std::vector<Link<dim>> out;
        for (auto const& link : links)
            if (keep(dst, link.patch))
                out.push_back(link);
        return out;
    };
    sub.of.reserve(n.of.size());
    for (std::size_t i = 0; i < n.of.size(); ++i)
        sub.of.push_back(kept(n.local[i], n.of[i]));
    for (auto const& [patch, links] : n.remote)
        if (auto out = kept(patch, links);
            std::ranges::any_of(out, [](auto const& l) { return l.local != not_local; }))
            sub.remote.emplace_back(patch, std::move(out));
    return sub;
}

// the farthest any local patch's data has to come from
template<std::size_t dim>
MKN_KUL_FN_SIG_RET Distance farthest(Neighbours<dim> const& n)
{
    Distance d = Distance::Self;
    for (auto const& links : n.of)
        for (auto const& link : links)
            if (link.distance > d)
                d = link.distance;
    return d;
}

} // namespace damn::amr

#endif // DAMN_AMR_NEIGHBOURS_HPP
