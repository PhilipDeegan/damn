#ifndef DAMN_COMM_MPI_COLLECTIVES_HPP
#define DAMN_COMM_MPI_COLLECTIVES_HPP

// damn::comm's MPI backend: reductions, gathers, broadcasts (damn/comm/{reduce,gather,
//  broadcast}.hpp's)

#include "damn/comm/def.hpp"
#include "damn/comm/mpi/comm.hpp"
#include "damn/comm/mpi/datatype.hpp"
#include "damn/comm/mpi/mpi_header.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/limits.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace damn::comm::mpi
{
// values: in place, each element over the ranks
template<Native T>
void all_reduce(T* values, std::size_t n, Op op, Handle comm);
// on root only: out (n) the elements of every rank's values reduced
template<Native T>
void reduce_to(int root, T const* values, T* out, std::size_t n, Op op, Handle comm);

// n Ts from each rank into out (n * size), rank after rank
template<typename T>
void all_gather(T const* values, std::size_t n, T* out, Handle comm);
// counts[r] Ts from rank r into out at displs[r]
template<typename T>
void all_gatherv(T const* values, std::size_t n, T* out, std::vector<int> const& counts,
                 std::vector<int> const& displs, Handle comm);
// on root only: n Ts from each rank into out (n * size)
template<typename T>
void gather_to(int root, T const* values, std::size_t n, T* out, Handle comm);
// on root only: counts[r] Ts from rank r into out at displs[r]
template<typename T>
void gatherv_to(int root, T const* values, std::size_t n, T* out, std::vector<int> const& counts,
                std::vector<int> const& displs, Handle comm);

// n Ts from root into values on every rank
template<typename T>
void broadcast(T* values, std::size_t n, int root, Handle comm);
} // namespace damn::comm::mpi


namespace damn::comm::mpi::detail
{
MKN_KUL_FN_SIG_RET MPI_Op op(Op op);
MKN_KUL_FN_SIG_RET int count(std::size_t n, int per);
MKN_KUL_FN_SIG_RET std::vector<int> scaled(std::vector<int> const& v, int per);
} // namespace damn::comm::mpi::detail


namespace damn::comm::mpi
{
template<Native T>
void all_reduce(T* const values, std::size_t const n, Op const op, Handle const comm)
{
    MPI_Allreduce(MPI_IN_PLACE, values, detail::count(n, 1), native<T>(), detail::op(op), comm);
}

template<Native T>
void reduce_to(int const root, T const* const values, T* const out, std::size_t const n,
               Op const op, Handle const comm)
{
    MPI_Reduce(values, out, detail::count(n, 1), native<T>(), detail::op(op), root, comm);
}

template<typename T>
void all_gather(T const* const values, std::size_t const n, T* const out, Handle const comm)
{
    auto const [type, per] = datatype<T>();
    auto const c           = detail::count(n, per);
    MPI_Allgather(values, c, type, out, c, type, comm);
}

template<typename T>
void all_gatherv(T const* const values, std::size_t const n, T* const out,
                 std::vector<int> const& counts, std::vector<int> const& displs, Handle const comm)
{
    auto const [type, per] = datatype<T>();
    auto const c = detail::scaled(counts, per), d = detail::scaled(displs, per);
    MPI_Allgatherv(values, detail::count(n, per), type, out, c.data(), d.data(), type, comm);
}

template<typename T>
void gather_to(int const root, T const* const values, std::size_t const n, T* const out,
               Handle const comm)
{
    auto const [type, per] = datatype<T>();
    auto const c           = detail::count(n, per);
    MPI_Gather(values, c, type, out, c, type, root, comm);
}

template<typename T>
void gatherv_to(int const root, T const* const values, std::size_t const n, T* const out,
                std::vector<int> const& counts, std::vector<int> const& displs, Handle const comm)
{
    auto const [type, per] = datatype<T>();
    auto const c = detail::scaled(counts, per), d = detail::scaled(displs, per);
    MPI_Gatherv(values, detail::count(n, per), type, out, c.data(), d.data(), type, root, comm);
}

template<typename T>
void broadcast(T* const values, std::size_t const n, int const root, Handle const comm)
{
    auto const [type, per] = datatype<T>();
    MPI_Bcast(values, detail::count(n, per), type, root, comm);
}

inline MPI_Op detail::op(Op const op)
{
    switch (op)
    {
        case Op::sum: return MPI_SUM;
        case Op::min: return MPI_MIN;
        case Op::max: return MPI_MAX;
    }
    return MPI_SUM;
}

inline int detail::count(std::size_t const n, int const per)
{
    auto const c = n * static_cast<std::size_t>(per);
    if (c > static_cast<std::size_t>(mkn::kul::max_v<int>))
        throw std::runtime_error("damn::comm::mpi: a message over MPI's int count");
    return static_cast<int>(c);
}

inline std::vector<int> detail::scaled(std::vector<int> const& v, int const per)
{
    if (per == 1)
        return v;
    std::vector<int> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
        out[i] = count(static_cast<std::size_t>(v[i]), per);
    return out;
}
} // namespace damn::comm::mpi

#endif // DAMN_COMM_MPI_COLLECTIVES_HPP
