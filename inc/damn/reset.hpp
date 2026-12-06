#ifndef DAMN_RESET_HPP
#define DAMN_RESET_HPP

#include "damn/core/reset.hpp" // IWYU pragma: export

namespace damn
{
// the whole tree: damn as before setup, nothing left for static destruction. Between simulations
//  in one process, and before MPI_Finalize
inline void reset()
{
    core::reset();
}
} // namespace damn

#endif // DAMN_RESET_HPP
