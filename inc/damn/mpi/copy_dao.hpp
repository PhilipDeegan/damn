#ifndef DAMN_MPI_COPY_DAO_HPP
#define DAMN_MPI_COPY_DAO_HPP

// damn::mpi::copy's and damn::mpi::Copy's arguments: each takes its DAO, or the DAO's members as
//  plain arguments in order (DAMN_DAO_FN), so call sites need not name it. doc/mpi/copy.md

#include "damn/amr/copy.hpp"

#include "damn/comm/comm.hpp"
#include "damn/mpi/outbox.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace damn::amr
{
template<std::size_t dim, typename PatchData>
struct LevelData;
enum class Region : std::uint8_t;
struct ResourcePair;
template<std::size_t dim>
struct Neighbours;
} // namespace damn::amr

namespace damn::mpi
{
// access: amr::by_name, or accessors one per pair. n, pairs, access, ld and comm outlive a Copy;
//  lane: doc/mpi/copy.md#outbox.
//  Also Copy's spec: its template argument
template<amr::Region region_, amr::Arrival arrival_, std::size_t dim_, typename Access,
         typename PatchData>
struct CopyDAO
{
    static constexpr auto region  = region_;
    static constexpr auto arrival = arrival_;
    static constexpr auto dim     = dim_;
    using Access_t                = Access;
    using PatchData_t             = PatchData;

    amr::CopyOp<region_, arrival_> op;
    amr::Neighbours<dim_>& n;
    std::vector<amr::ResourcePair> const& pairs;
    Access const& access;
    amr::LevelData<dim_, PatchData>& ld;
    comm::Comm const& comm = comm::world();
    Lane lane              = Lane::level;
};

// the resources by name (amr::by_name)
template<amr::Region region, amr::Arrival arrival, std::size_t dim, typename PatchData>
struct CopyByNameDAO
{
    amr::CopyOp<region, arrival> op;
    amr::Neighbours<dim>& n;
    std::vector<amr::ResourcePair> const& pairs;
    amr::LevelData<dim, PatchData>& ld;
    comm::Comm const& comm = comm::world();
    Lane lane              = Lane::level;
};

} // namespace damn::mpi

#endif // DAMN_MPI_COPY_DAO_HPP
