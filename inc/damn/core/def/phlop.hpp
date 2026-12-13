#ifndef DAMN_CORE_DEF_PHLOP_HPP
#define DAMN_CORE_DEF_PHLOP_HPP


#include "phlop/timing/scope.hpp" // IWYU pragma: keep
// IWYU pragma: no_include "damn/core/logger.hpp"
#if __has_include("phlop/timing/mpi_para_scope_timer.hpp")                                         \
                  and (!defined(DAMN_HAVE_PHLOP) || DAMN_HAVE_PHLOP == 1)

#if __has_include("mpi.h")
// scopes open on any thread (e.g. ThreadedStreamLauncher's): one stack per thread
#include "phlop/timing/mpi_para_scope_timer.hpp" // IWYU pragma: keep
#else
#include "phlop/timing/scope_timer.hpp" // IWYU pragma: keep
#endif

#define DAMN_HAVE_PHLOP 1
#define DAMN_WITH_PHLOP(...) __VA_ARGS__

namespace damn::detail
{
// the timer DAMN_LOG_SCOPE records into (a static of phlop's): what must outlive damn's threads
inline auto& scope_timer_man()
{
#if __has_include("mpi.h")
    return phlop::mpi::para::scope_timer();
#else
    return phlop::scope_timer();
#endif
}
} // namespace damn::detail

#define DAMN_SCOPE_TIMER PHLOP_SCOPE_TIMER
#define DAMN_SCOPE(str, ...) PHLOP_SCOPE(str, __VA_ARGS__)

// phlop scope options per log level, any of time, mem, perf_light, perf_all,
//  eg -DDAMN_LOG_SCOPE_FLAGS_1=time,mem,perf_light
//  mem and perf_* are only recorded when enabled at runtime:
//    PHLOP_SCOPE_MEM=1, PHLOP_PERF_LIGHT / PHLOP_PERF_ALL, see phlop/timing/scope.hpp
//  with -DPHLOP_NVTX every scope is also an NVTX range (domain "phlop"), see phlop/timing/nvtx.hpp
#ifndef DAMN_LOG_SCOPE_FLAGS_1
#define DAMN_LOG_SCOPE_FLAGS_1 PHLOP_SCOPE_DEFAULT
#endif
#ifndef DAMN_LOG_SCOPE_FLAGS_2
#define DAMN_LOG_SCOPE_FLAGS_2 PHLOP_SCOPE_DEFAULT
#endif
#ifndef DAMN_LOG_SCOPE_FLAGS_3 // hot loops, a memory sample costs ~10us
#define DAMN_LOG_SCOPE_FLAGS_3 time
#endif

#else

#define DAMN_HAVE_PHLOP 0
#define DAMN_WITH_PHLOP(...)

#endif // __has_include(...)

#endif /* DAMN_CORE_DEF_PHLOP_HPP */
