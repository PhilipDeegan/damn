#ifndef DAMN_CORE_SUBOPTIMAL_HPP
#define DAMN_CORE_SUBOPTIMAL_HPP

// DAMN_SUBOPTIMAL("what"): a step done the slow way for now (a host step of a device path, one
//  not yet fused): logged once per site, timed in its scope; with NDEBUG it throws, so a release
//  build never runs it: doc/core/suboptimal.md

#include "damn/core/logger.hpp"

#include <format>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace damn
{
// what a DAMN_SUBOPTIMAL site throws with NDEBUG
struct SuboptimalPath : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

#if defined(NDEBUG)
bool constexpr static suboptimal_throws = true;
#else
bool constexpr static suboptimal_throws = false;
#endif

// a site reached: "suboptimal: what (file:line)" thrown, or written to std::cout
template<bool throws = suboptimal_throws>
void suboptimal(std::string_view const what, std::string_view const file, int const line)
{
    auto const message = std::format("suboptimal: {} ({}:{})", what, file, line);
    if constexpr (throws)
        throw SuboptimalPath{message};
    else
        std::cout << message << std::endl;
}

} // namespace damn

// `what` a string literal; declares the scope's timer, so a statement of its own in the scope the
//  slow step runs in. Once per site and process: the lambda's static, whose initialisation is
//  tried again while it throws
#define DAMN_SUBOPTIMAL(what)                                                                      \
    DAMN_LOG_SCOPE(2, "suboptimal: " what);                                                        \
    [] {                                                                                           \
        [[maybe_unused]] static bool const damn_suboptimal_once_                                   \
            = (damn::suboptimal(what, __FILE__, __LINE__), true);                                  \
    }()

#endif // DAMN_CORE_SUBOPTIMAL_HPP
