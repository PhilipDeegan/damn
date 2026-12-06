#ifndef DAMN_CORE_RESET_HPP
#define DAMN_CORE_RESET_HPP

#include "damn/core/exec/reset.hpp" // IWYU pragma: export
#include "damn/core/reset_ids.hpp"  // IWYU pragma: export

namespace damn::core
{
// every context of damn::core, in Reset's order
inline void reset()
{
    for_each_id<Reset>([]<Reset id>() { reset<id>(); });
}
} // namespace damn::core

#endif // DAMN_CORE_RESET_HPP
