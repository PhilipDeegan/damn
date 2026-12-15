#ifndef DAMN_MPI_TOPOLOGY_HPP
#define DAMN_MPI_TOPOLOGY_HPP

// the Topology of comm's ranks: which share a node (their memory). One memory domain
// and no device per rank for now (a rank per core)

#include "damn/core/def.hpp"

#include "damn/amr/topology.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/gather.hpp"
#include "damn/comm/reduce.hpp"

#include <algorithm>
#include <vector>

namespace damn::mpi
{
MKN_KUL_FN_SIG_RET inline amr::Topology topology(comm::Comm const& comm = comm::world())
{
    int const size = comm.size();
    // a node is named by its lowest rank
    auto const leaders = comm::all_gather(comm::min(comm.rank(), comm.node()), comm);

    auto nodes = leaders;
    std::sort(nodes.begin(), nodes.end());
    nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());

    amr::Topology t;
    t.ranks.resize(size);
    for (int r = 0; r < size; ++r)
        t.ranks[r] = {r,
                      static_cast<int>(std::lower_bound(nodes.begin(), nodes.end(), leaders[r])
                                       - nodes.begin()),
                      0, -1};
    return t;
}

} // namespace damn::mpi

#endif // DAMN_MPI_TOPOLOGY_HPP
