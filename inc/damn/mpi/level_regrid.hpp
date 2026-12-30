#ifndef DAMN_MPI_LEVEL_REGRID_HPP
#define DAMN_MPI_LEVEL_REGRID_HPP

// damn::amr::regrid_level (damn/amr/level_regrid.hpp) over MPI: doc/amr/regrid.md#a-level-regridded

#include "damn/amr/level_regrid.hpp"

#include "damn/mpi/regrid.hpp"

#include <utility>

namespace damn::mpi
{
// ld regridded by map as damn::amr::regrid_level, its patches moving between ranks; mpi false:
//  damn::amr's, on this rank alone
auto regrid_level(auto const& map, auto&& ld, auto const& make, bool mpi);



auto regrid_level(auto const& map, auto&& ld, auto const& make, bool const mpi)
{
    if (!mpi)
        return amr::regrid_level(map, std::move(ld), make);
    return amr::detail::regrid_level(
        map, std::move(ld), make,
        [](auto const& m, auto&& l, auto&& mk) { return damn::mpi::regrid(m, std::move(l), mk); });
}

} // namespace damn::mpi

#endif // DAMN_MPI_LEVEL_REGRID_HPP
