#ifndef DAMN_MPI_CLUSTERING_HPP
#define DAMN_MPI_CLUSTERING_HPP

// damn::amr::cluster over MPI: every rank's tagged tiles gathered on every rank, then clustered
// there, so every rank gets the same boxes (collective)

#include "damn/amr/clustering.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/gather.hpp"

#include <cstddef>
#include <set>
#include <span>
#include <vector>

namespace damn::mpi
{
template<std::size_t dim, typename Lattice>
MKN_KUL_FN_SIG_RET std::vector<core::Box<int, dim>>
cluster(amr::Hierarchy<dim, Lattice> const& h, int const ln,
        std::vector<core::Point<int, dim>> const& tagged,
        amr::ClusteringOptions<dim> const& options, comm::Comm const& comm = comm::world())
{
    auto const mine = amr::tagged_tiles(h, ln, tagged, options);

    std::vector<int> flat;
    flat.reserve(mine.size() * dim);
    for (auto const& tile : mine)
        flat.insert(flat.end(), tile.begin(), tile.end());

    auto const all = comm::all_gather_flat(std::span<int const>{flat}, comm);

    std::set<amr::Tile<dim>> tiles;
    for (std::size_t i = 0; i < all.size(); i += dim)
    {
        amr::Tile<dim> tile;
        for (std::size_t d = 0; d < dim; ++d)
            tile[d] = all[i + d];
        tiles.insert(tile);
    }
    return amr::cluster(h, ln, tiles, options);
}

} // namespace damn::mpi

#endif // DAMN_MPI_CLUSTERING_HPP
