#ifndef DAMN_MPI_COPY_DAO_HPP
#define DAMN_MPI_COPY_DAO_HPP

// damn::mpi::copy's and damn::mpi::Copy's arguments: an amr copy's (amr/copy_dao.hpp) and the
//  communicator. Each takes its DAO, or the leaves as plain arguments in order (DAMN_DAO_FN), so
//  call sites need not name it. doc/mpi/copy.md

#include "damn/amr/copy_dao.hpp"

#include "damn/comm/comm.hpp"
#include "damn/mpi/outbox.hpp"

#include <utility>
#include <vector>

namespace damn::amr
{
struct ResourcePair;
template<std::size_t dim>
struct Neighbours;
} // namespace damn::amr

namespace damn::mpi
{
// Copy_: an amr::CopyDAO. Its referents and comm outlive a Copy; lane: doc/mpi/copy.md#outbox.
//  Also Copy's spec: its template argument
template<typename Copy_>
struct CopyDAO
{
    static constexpr auto region  = Copy_::region;
    static constexpr auto arrival = Copy_::arrival;
    static constexpr auto dim     = Copy_::dim;
    using Copy_t                  = Copy_;

    Copy_ copy;
    comm::Comm const& comm = comm::world();
    Lane lane              = Lane::level;
};

// from an amr copy's leaves (op, n, pairs, ld[, access]), on comm::world()
template<typename... Args>
CopyDAO(Args&&...) -> CopyDAO<decltype(amr::CopyDAO{std::declval<Args>()...})>;

// from the leaves, then the communicator (and lane): access given, by_name too
template<typename Op_t, typename LevelData_, amr::Accessors Access, typename... Rest>
CopyDAO(Op_t, amr::Neighbours<LevelData_::dimension>&, std::vector<amr::ResourcePair> const&,
        LevelData_&, Access const&, comm::Comm const&, Rest...)
    -> CopyDAO<
        amr::CopyDAO<Op_t, amr::Route<LevelData_::dimension>, amr::Resources<LevelData_, Access>>>;

// an amr copy, and the communicator (and lane)
template<typename Op_t, typename Route_t, typename Resources_t, typename... Rest>
CopyDAO(amr::CopyDAO<Op_t, Route_t, Resources_t>, comm::Comm const&, Rest...)
    -> CopyDAO<amr::CopyDAO<Op_t, Route_t, Resources_t>>;

} // namespace damn::mpi

#endif // DAMN_MPI_COPY_DAO_HPP
