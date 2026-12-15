#ifndef DAMN_COMM_REDUCE_HPP
#define DAMN_COMM_REDUCE_HPP

// damn::comm reductions over the ranks (collective): doc/comm/comm.md

#include "damn/core/def.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/def.hpp"
#include "damn/comm/mpi/collectives.hpp"
#include "damn/comm/mpi/datatype.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace damn::comm
{
// in place: each element over the ranks
template<mpi::Native T, std::size_t N>
void all_reduce(std::span<T, N> values, Op op, Comm const& comm = world());
template<mpi::Native T>
MKN_KUL_FN_SIG_RET T all_reduce(T value, Op op, Comm const& comm = world());
// on root: each element of every rank's values reduced; elsewhere empty
template<mpi::Native T, std::size_t N>
MKN_KUL_FN_SIG_RET std::vector<T> reduce_to(int root, std::span<T const, N> values, Op op,
                                            Comm const& comm = world());

template<mpi::Native T>
MKN_KUL_FN_SIG_RET T max(T value, Comm const& comm = world());
template<mpi::Native T>
MKN_KUL_FN_SIG_RET T min(T value, Comm const& comm = world());
template<mpi::Native T>
MKN_KUL_FN_SIG_RET T sum(T value, Comm const& comm = world());
// true on any rank
MKN_KUL_FN_SIG_RET bool any(bool value, Comm const& comm = world());
// true on every rank
MKN_KUL_FN_SIG_RET bool all(bool value, Comm const& comm = world());



template<mpi::Native T, std::size_t N>
void all_reduce(std::span<T, N> const values, Op const op, Comm const& comm)
{
    mpi::all_reduce(values.data(), values.size(), op, comm.mpi());
}

template<mpi::Native T>
T all_reduce(T value, Op const op, Comm const& comm)
{
    all_reduce(std::span<T, 1>{&value, 1}, op, comm);
    return value;
}

template<mpi::Native T, std::size_t N>
std::vector<T> reduce_to(int const root, std::span<T const, N> const values, Op const op,
                         Comm const& comm)
{
    std::vector<T> out(comm.rank() == root ? values.size() : 0);
    mpi::reduce_to(root, values.data(), out.data(), values.size(), op, comm.mpi());
    return out;
}

template<mpi::Native T>
T max(T const value, Comm const& comm)
{
    return all_reduce(value, Op::max, comm);
}

template<mpi::Native T>
T min(T const value, Comm const& comm)
{
    return all_reduce(value, Op::min, comm);
}

template<mpi::Native T>
T sum(T const value, Comm const& comm)
{
    return all_reduce(value, Op::sum, comm);
}

inline bool any(bool const value, Comm const& comm)
{
    return max(static_cast<int>(value), comm) != 0;
}

inline bool all(bool const value, Comm const& comm)
{
    return min(static_cast<int>(value), comm) != 0;
}

} // namespace damn::comm

#endif // DAMN_COMM_REDUCE_HPP
