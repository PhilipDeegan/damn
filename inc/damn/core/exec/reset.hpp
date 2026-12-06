#ifndef DAMN_CORE_EXEC_RESET_HPP
#define DAMN_CORE_EXEC_RESET_HPP

#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/exec/work_graph.hpp"
#include "damn/core/reset_ids.hpp"

namespace damn::core
{
// the graph's threads joined: init_graph(n) starts them again
template<Reset id>
    requires(id == Reset::graph_threads)
void reset()
{
    GraphWorkers::INSTANCE().start(0);
}

// the pools' threads joined, queued tasks run first: configure() before their next use
template<Reset id>
    requires(id == Reset::pool_threads)
void reset()
{
    ThreadPool::INSTANCE().stop();
}
} // namespace damn::core

#endif // DAMN_CORE_EXEC_RESET_HPP
