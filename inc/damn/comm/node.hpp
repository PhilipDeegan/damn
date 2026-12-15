#ifndef DAMN_COMM_NODE_HPP
#define DAMN_COMM_NODE_HPP

// damn::comm: the node (host) a rank runs on: doc/comm/comm.md

#include "damn/core/def.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/mpi/comm.hpp"

#include <string>

namespace damn::comm
{
MKN_KUL_FN_SIG_RET std::string hostname();
// true for the lowest world rank on each node; collective on the first call (every rank makes it)
MKN_KUL_FN_SIG_RET bool is_node_leader();



inline std::string hostname()
{
    return mpi::processor_name();
}

inline bool is_node_leader()
{
    static bool const leader = world().node().rank() == 0;
    return leader;
}

} // namespace damn::comm

#endif // DAMN_COMM_NODE_HPP
