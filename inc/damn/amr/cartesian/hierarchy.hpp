#ifndef DAMN_AMR_CARTESIAN_HIERARCHY_HPP
#define DAMN_AMR_CARTESIAN_HIERARCHY_HPP

// a client's levels as data, model free: their boxes, each level's links (its patches'
//  neighbours, its map to the coarser level), the ranks they are spread over, each level's step
//  within its coarser level's; how a level's boxes become patches (Shape):
//  doc/amr/cartesian.md#hierarchy

// IWYU pragma: no_include <format>
// IWYU pragma: no_forward_declare damn::core::Box
// IWYU pragma: no_include "damn/core/geometry/box_spans.hpp"

#include "damn/core/data/clusters.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/geometry/box.hpp" // IWYU pragma: keep (Box)

#include "damn/amr/cartesian/links.hpp"
#include "damn/amr/cartesian/patch_shape.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/topology.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp" // IWYU pragma: keep (MKN_KUL_FN_SIG_RET)

#include <any>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <tuple>
#include <typeindex>
#include <vector>

namespace damn::amr::cartesian
{
template<std::size_t dim>
struct Hierarchy
{
    struct Level;

    // a refine / coarsen's untiled field accessors, resolved once per patch types (fine, coarse:
    //  their accessors' type) and pairs
    using AccessKey = std::tuple<std::type_index, std::type_index, std::vector<LevelPair>>;

    damn::amr::Hierarchy<dim> boxes;
    std::vector<Level> levels;
    int rank       = 0;
    int n_ranks    = 1;
    int time_ratio = 0; // a finer level's steps a coarser one's; 0: by level (time_ratio_powers)
    // per level ln (from 1; none past the end: 2): its steps in level ln - 1's are boxes.ratio to
    //  this power, 1 where a level's step goes as its mesh size, 2 as its square (whistlers)
    std::vector<int> time_ratio_powers{};
    // the last level generation given out (Level::generation): never one twice in the
    //  hierarchy's life, a level made again included
    std::uint64_t generations = 0;
    Topology topology; // the ranks' nodes
    std::map<AccessKey, std::any, std::less<>> level_access{};

    // more than one rank: damn::mpi's transfers
    MKN_KUL_FN_SIG_RET bool mpi() const { return n_ranks > 1; }
};

// a level's links, and its step within its coarser level's
template<std::size_t dim>
struct Hierarchy<dim>::Level
{
    // neighbours, the map to the coarser level, the level ghost cells
    Links<dim> links;
    double coarse_t = 0, coarse_dt = 0; // the coarser level's step this level subcycles in
    // its last substep done (last_step): its new level ghosts swapped into the old ones
    bool ghosts_swapped = false;
    // the start of its step (prepare_step): a reflux redoes it from there
    double old_t = 0;
    // its last step's share of its coarser level's step (flux sums' weight); 0 at level 0
    double substep_weight = 0;
    // a new one (Hierarchy::generations) whenever the level's geometry is (re)built: what is
    //  kept per decomposition (boxings, device box lists, launch lists, step clusters) is rebuilt
    //  when it differs. 0: never linked
    std::uint64_t generation = 0;
};

// how a level's boxes become patches
template<std::size_t dim>
struct Shape
{
    PatchShape<dim> patches{};           // the input's patch sizes (patch_shape_from)
    damn::core::TilingSpec tiling{};     // every layout points at it
    damn::core::ClustersSpec clusters{}; // every layout points at it
    // levels decomposed together (finest, aligned) where every level's boxes are known
    //  (initialization with pretag or tag boxes, rebalance), taken by damn::amr::decompose_level,
    //  then cleared
    std::vector<damn::amr::Level<dim>> planned{};
};

// the layout of a patch of level ln over box (that level's cells)
template<typename Layout_t, std::size_t dim>
MKN_KUL_FN_SIG_RET Layout_t layout_of(Hierarchy<dim> const& h, Shape<dim> const& shape, int ln,
                                      damn::core::Box<int, dim> const& box);

// level ln's place at t in its coarser level's step (old data: 0, new: 1); 1 when no coarser step
//  is in progress (initialization, regrid): the coarser level's data now
template<std::size_t dim>
MKN_KUL_FN_SIG_RET double alpha(Hierarchy<dim> const& h, std::size_t ln, double t);
// level ln's substeps in its coarser level's step (ln from 1): time_ratio when given, else the
//  refinement ratio to the level's power (Hierarchy::time_ratio_powers)
template<std::size_t dim>
MKN_KUL_FN_SIG_RET int time_ratio(Hierarchy<dim> const& h, std::size_t ln);
// every level's (index ln; level 0's 1)
template<std::size_t dim>
MKN_KUL_FN_SIG_RET std::vector<int> time_ratios(Hierarchy<dim> const& h);

// level ln's links (link(boxes, ...)) for the rank's patches of level ln, reach the client's; a
//  new generation
template<std::size_t dim>
void link(Hierarchy<dim>& h, std::size_t ln, auto const& patches, Reach const& reach);



template<typename Layout_t, std::size_t dim>
Layout_t layout_of(Hierarchy<dim> const& h, Shape<dim> const& shape, int const ln,
                   damn::core::Box<int, dim> const& box)
{
    return Layout_t{box,
                    damn::amr::mesh_size(h.boxes, ln),
                    damn::amr::position(h.boxes, ln, box.lower),
                    ln,
                    &shape.tiling,
                    &shape.clusters};
}

template<std::size_t dim>
void link(Hierarchy<dim>& h, std::size_t const ln, auto const& patches, Reach const& reach)
{
    auto& l      = h.levels[ln];
    l.links      = link(h.boxes, ln, patches, h.rank, h.topology, reach);
    l.generation = ++h.generations; // a new decomposition: what is kept per decomposition is stale
}

template<std::size_t dim>
double alpha(Hierarchy<dim> const& h, std::size_t const ln, double const t)
{
    auto const& l = h.levels[ln];
    return l.coarse_dt > 0 ? (t - l.coarse_t) / l.coarse_dt : 1;
}

template<std::size_t dim>
int time_ratio(Hierarchy<dim> const& h, std::size_t const ln)
{
    if (h.time_ratio > 0)
        return h.time_ratio;
    auto const power = ln < h.time_ratio_powers.size() ? h.time_ratio_powers[ln] : 2;
    return power == 1 ? h.boxes.ratio : h.boxes.ratio * h.boxes.ratio;
}

template<std::size_t dim>
std::vector<int> time_ratios(Hierarchy<dim> const& h)
{
    std::vector<int> ratios{1};
    for (std::size_t ln = 1; ln < static_cast<std::size_t>(h.boxes.max_levels); ++ln)
        ratios.push_back(time_ratio(h, ln));
    return ratios;
}

} // namespace damn::amr::cartesian

#endif // DAMN_AMR_CARTESIAN_HIERARCHY_HPP
