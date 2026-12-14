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
#include <memory>

namespace damn
{
struct Session
{
    Session();
    ~Session();

    Session(Session const&)            = delete;
    Session& operator=(Session const&) = delete;
};

// a binary's session at file scope: `auto const session = damn::make_session();`. One that cannot
//  be made (at import, in static initialisation) is said, then the process ends there
std::unique_ptr<Session> make_session();



inline Session::Session()
{
    DAMN_WITH_PHLOP((void)detail::scope_timer_man();)
    (void)core::ThreadPool::INSTANCE();
    (void)core::GraphWorkers::INSTANCE();
}

inline std::unique_ptr<Session> make_session()
{
    try
    {
        return std::make_unique<Session>();
    }
    catch (std::exception const& e)
    {
        std::cerr << "damn::make_session: " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "damn::make_session: an unknown exception" << std::endl;
    }
    std::abort();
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
