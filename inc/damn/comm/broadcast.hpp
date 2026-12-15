#ifndef DAMN_COMM_BROADCAST_HPP
#define DAMN_COMM_BROADCAST_HPP

// damn::comm broadcasts from one rank to all (collective): doc/comm/comm.md

#include "damn/core/def.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/gather.hpp"
#include "damn/comm/mpi/collectives.hpp"

#include <type_traits>

namespace damn::comm
{
// root's value on every rank: scalars, std::arrays, trivially copyable structs, std::strings and
//  std::vectors (resized)
template<typename T>
void broadcast(T& value, int root = 0, Comm const& comm = world());
// fn(args...) evaluated on root only, its result on every rank
template<typename Fn, typename... Args>
MKN_KUL_FN_SIG_RET auto broadcast_from(int root, Fn&& fn, Args&&... args);



template<typename T>
void broadcast(T& value, int const root, Comm const& comm)
{
    if constexpr (detail::Sequence<T>)
    {
        auto n = value.size();
        broadcast(n, root, comm);
        value.resize(n);
        mpi::broadcast(value.data(), n, root, comm.mpi());
    }
    else
        mpi::broadcast(&value, 1, root, comm.mpi());
}

template<typename Fn, typename... Args>
auto broadcast_from(int const root, Fn&& fn, Args&&... args)
{
    std::decay_t<std::invoke_result_t<Fn&, Args&...>> value{};
    if (rank() == root)
        value = fn(args...);
    broadcast(value, root);
    return value;
}

} // namespace damn::comm

#endif // DAMN_COMM_BROADCAST_HPP
