#ifndef DAMN_CORE_DATA_CLUSTERS_HPP
#define DAMN_CORE_DATA_CLUSTERS_HPP

// how a level's patches are grouped into clusters, a cluster's patches worked on together:
//  doc/core/data/clusters.md

#include "damn/core/one_of.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace damn::core
{
template<typename Type, std::size_t dim>
struct Box;
} // namespace damn::core

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

namespace damn::core
{
enum class ClustersMode : std::uint8_t { patch, all, blocks, coupling };
} // namespace damn::core

template<>
struct mkn::kul::dao::names<damn::core::ClustersMode>
{
    static constexpr std::string_view of[] = {"patch", "all", "blocks", "coupling"};
};

namespace damn::core
{
// each patch its own cluster
struct ClustersPatch
{
    void validate() const {}
};

// every patch in one cluster
struct ClustersAll
{
    void validate() const {}
};

// blocks of cells^dim of the level's cells: a patch's is the one its lower corner is in
struct ClustersBlocks
{
    std::size_t cells = 64;

    void validate() const;
};

// two clusters, by the finer level rather than a patch's box: the patches the finer level reads
//  (its boxes coarsened, grown by the coupling band and margin more cells), then the rest. The
//  client makes the split; how it steps them is its own:
//  margin: the cells beyond what the finer level reads kept in the first; < 0: the client's
//    default
//  lag: the stages the rest may run behind the first (0: in step)
//  retune: every retune coarse steps, try both and keep the faster (0: off)
struct ClustersCoupling
{
    int margin         = -1;
    std::size_t lag    = 0;
    std::size_t retune = 0;

    void validate() const;
};

// a spec per clusters mode (one_of.hpp), in ClustersMode's order
using ClustersSpec
    = OneOf<ClustersMode, ClustersPatch, ClustersAll, ClustersBlocks, ClustersCoupling>;

// equal keys, one cluster
template<std::size_t dim>
using ClusterKey = std::array<long, dim + 1>;

// the cluster key of patch i, its box box
template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersPatch const&, Box<int, dim> const& box, std::size_t i);
template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersAll const&, Box<int, dim> const& box, std::size_t i);
template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersBlocks const& blocks, Box<int, dim> const& box, std::size_t i);
// coupling: by the finer level, which the client splits by; here one cluster, as all
template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersCoupling const&, Box<int, dim> const& box, std::size_t i);
// spec null: each patch its own (ClustersPatch)
template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersSpec const* spec, Box<int, dim> const& box, std::size_t i);

// the storage a patch's data is in: its cluster's (all, blocks); patch, coupling or no spec: one
//  for the level (storage per patch would multiply allocations and launches)
template<std::size_t dim>
ClusterKey<dim> storage_key(ClustersSpec const* spec, Box<int, dim> const& box);
} // namespace damn::core


namespace damn::core
{
inline void ClustersBlocks::validate() const
{
    if (cells < 1 || cells > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("ClustersBlocks: cells from 1 to the largest int");
}

inline void ClustersCoupling::validate() const
{
    if (retune == 1)
        throw std::runtime_error("ClustersCoupling: retune 0 (off) or 2 and above");
    if (margin < -1)
        throw std::runtime_error("ClustersCoupling: margin -1 (the client's default) or above");
    if (lag > 9)
        throw std::runtime_error("ClustersCoupling: lag 0 to 9 stages");
}

template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersPatch const&, Box<int, dim> const&, std::size_t const i)
{
    ClusterKey<dim> key{};
    key[dim] = static_cast<long>(i);
    return key;
}

template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersAll const&, Box<int, dim> const&, std::size_t)
{
    return {};
}

template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersBlocks const& blocks, Box<int, dim> const& box, std::size_t)
{
    ClusterKey<dim> key{};
    for (std::size_t d = 0; d < dim; ++d)
    {
        long const side = static_cast<long>(blocks.cells);
        long const at   = box.lower[d];
        key[d]          = at / side - (at % side < 0 ? 1 : 0); // floor
    }
    return key;
}

template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersCoupling const&, Box<int, dim> const&, std::size_t)
{
    return {};
}

template<std::size_t dim>
ClusterKey<dim> cluster_key(ClustersSpec const* const spec, Box<int, dim> const& box,
                            std::size_t const i)
{
    if (!spec)
        return cluster_key(ClustersPatch{}, box, i);
    return (*spec)([&](auto const& dao) { return cluster_key(dao, box, i); });
}

template<std::size_t dim>
ClusterKey<dim> storage_key(ClustersSpec const* const spec, Box<int, dim> const& box)
{
    if (!spec or spec->mode == ClustersMode::patch or spec->mode == ClustersMode::coupling)
        return {};
    return cluster_key(spec, box, 0);
}
} // namespace damn::core

#endif // DAMN_CORE_DATA_CLUSTERS_HPP
