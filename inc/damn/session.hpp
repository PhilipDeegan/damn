#ifndef DAMN_SESSION_HPP
#define DAMN_SESSION_HPP

// Session: one per binary (a python module, a test), at file scope. Its constructor makes the
//  statics damn's threads use (phlop's scope timer, the thread pools, the graph workers), so it is
//  destroyed before them: its destructor joins every thread (damn::reset()) while what they hand
//  their reports to is still there. doc/core/reset.md

#include "damn/core/def/phlop.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/exec/work_graph.hpp"

#include "damn/reset.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>

namespace damn
{
struct Session
{
    Session();
    ~Session();

    Session(Session const&)            = delete;
    Session& operator=(Session const&) = delete;
};



inline Session::Session()
{
    DAMN_WITH_PHLOP((void)detail::scope_timer_man();)
    (void)core::ThreadPool::INSTANCE();
    (void)core::GraphWorkers::INSTANCE();
}

// a reset that throws at exit (e.g. a graph still running) is a bug: said, then abort
inline Session::~Session()
{
    try
    {
        reset();
    }
    catch (std::exception const& e)
    {
        std::cerr << "damn::Session: reset failed at exit: " << e.what() << std::endl;
        std::abort();
    }
}

} // namespace damn

#endif // DAMN_SESSION_HPP
