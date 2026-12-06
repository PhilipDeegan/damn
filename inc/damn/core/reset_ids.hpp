#ifndef DAMN_CORE_RESET_IDS_HPP
#define DAMN_CORE_RESET_IDS_HPP

#include <cstddef>
#include <utility>

// damn::core's reset ids: reset<id>() resets one context (its leaf header, e.g. exec/reset.hpp),
//  reset() (core/reset.hpp) every one, damn::reset() (damn/reset.hpp) the whole tree. A reset puts
//  what it owns back as before setup: its threads joined, its memory released; setup starts again
namespace damn::core
{
// fn.template operator()<id>() for every id of E in declaration order: E's values 0 .. count - 1
//  (no initializers), count last
template<typename E>
constexpr void for_each_id(auto&& fn)
{
    [&]<std::size_t... i>(std::index_sequence<i...>) {
        (fn.template operator()<static_cast<E>(i)>(), ...);
    }(std::make_index_sequence<static_cast<std::size_t>(E::count)>{});
}

// in reset order: threads first (a joined thread touches nothing after)
enum class Reset {
    graph_threads, // the work graph's workers (GraphWorkers)
    pool_threads,  // the patch thread pools (ThreadPool)
    count
};
} // namespace damn::core

#endif // DAMN_CORE_RESET_IDS_HPP
