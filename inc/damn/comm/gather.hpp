#ifndef DAMN_COMM_GATHER_HPP
#define DAMN_COMM_GATHER_HPP

// damn::comm gathers over the ranks (collective), in rank order: doc/comm/comm.md

#include "damn/core/def.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/mpi/collectives.hpp"

#include "mkn/kul/span.hpp"

#include <cstddef>
#include <numeric>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::comm
{
// every rank's value, one per rank: scalars, std::arrays, trivially copyable structs, and
//  std::strings / std::vectors of any length
template<typename T>
MKN_KUL_FN_SIG_RET std::vector<T> all_gather(T const& value, Comm const& comm = world());
// every rank's values, rank after rank
template<typename T>
MKN_KUL_FN_SIG_RET std::vector<T> all_gather_flat(std::span<T const> values,
                                                  Comm const& comm = world());
// every rank's values in one buffer, a span per rank (shared: the buffer lives with it)
template<typename T>
MKN_KUL_FN_SIG_RET auto all_gather_spans(std::span<T const> values, Comm const& comm = world());
// on root: every rank's values, rank after rank; elsewhere empty
template<typename T>
MKN_KUL_FN_SIG_RET std::vector<T> gather_flat_to(int root, std::span<T const> values,
                                                 Comm const& comm = world());
} // namespace damn::comm


namespace damn::comm::detail
{
template<typename T>
concept Sequence
    = std::is_same_v<T, std::string> or std::is_same_v<T, std::vector<typename T::value_type>>;

// each rank's count, and where it starts
struct Layout
{
    std::vector<int> counts, displs;
    std::size_t total = 0;
};
MKN_KUL_FN_SIG_RET Layout layout(std::vector<int> counts);
} // namespace damn::comm::detail


namespace damn::comm
{
template<typename T>
std::vector<T> all_gather(T const& value, Comm const& comm)
{
    if constexpr (detail::Sequence<T>)
    {
        using V          = typename T::value_type;
        auto const spans = all_gather_spans(std::span<V const>{value.data(), value.size()}, comm);
        std::vector<T> out;
        out.reserve(spans->spans());
        for (auto const& span : *spans)
            out.emplace_back(span.data(), span.data() + span.size());
        return out;
    }
    else
    {
        std::vector<T> out(static_cast<std::size_t>(comm.size()));
        mpi::all_gather(&value, 1, out.data(), comm.mpi());
        return out;
    }
}

template<typename T>
std::vector<T> all_gather_flat(std::span<T const> const values, Comm const& comm)
{
    auto const l = detail::layout(all_gather(static_cast<int>(values.size()), comm));
    std::vector<T> out(l.total);
    mpi::all_gatherv(values.data(), values.size(), out.data(), l.counts, l.displs, comm.mpi());
    return out;
}

template<typename T>
auto all_gather_spans(std::span<T const> const values, Comm const& comm)
{
    auto counts  = all_gather(static_cast<int>(values.size()), comm);
    auto const l = detail::layout(counts);
    std::vector<T> out(l.total);
    mpi::all_gatherv(values.data(), values.size(), out.data(), l.counts, l.displs, comm.mpi());
    // MPI's counts are ints, never negative: the span set's sizes unsigned
    std::vector<std::size_t> const sizes(counts.begin(), counts.end());
    return mkn::kul::owned_span_set<T>(std::move(out), sizes);
}

template<typename T>
std::vector<T> gather_flat_to(int const root, std::span<T const> const values, Comm const& comm)
{
    auto const n = static_cast<int>(values.size());
    std::vector<int> counts(comm.rank() == root ? static_cast<std::size_t>(comm.size()) : 0);
    mpi::gather_to(root, &n, 1, counts.data(), comm.mpi());
    auto const l = detail::layout(std::move(counts));
    std::vector<T> out(l.total);
    mpi::gatherv_to(root, values.data(), values.size(), out.data(), l.counts, l.displs, comm.mpi());
    return out;
}

inline detail::Layout detail::layout(std::vector<int> counts)
{
    Layout l{std::move(counts), {}, 0};
    l.displs.resize(l.counts.size());
    if (!l.counts.empty())
        std::exclusive_scan(l.counts.begin(), l.counts.end(), l.displs.begin(), 0);
    l.total = static_cast<std::size_t>(std::accumulate(l.counts.begin(), l.counts.end(), 0));
    return l;
}
} // namespace damn::comm

#endif // DAMN_COMM_GATHER_HPP
