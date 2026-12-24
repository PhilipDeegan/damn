#ifndef DAMN_COMM_MPI_DATATYPE_HPP
#define DAMN_COMM_MPI_DATATYPE_HPP

// the MPI datatype a T goes as, and how many of it per T: a native type, an array of one, or its
//  bytes (any other trivially copyable T: moved, never reduced)

#include "damn/core/def.hpp"

#include "damn/comm/mpi/mpi_header.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace damn::comm::mpi
{
struct Datatype
{
    MPI_Datatype type;
    int per = 1; // of type per T
};

// a T with an MPI type of its own: reductions take only these
template<typename T>
concept Native = std::is_same_v<T, double> or std::is_same_v<T, float> or std::is_same_v<T, int>
                 or std::is_same_v<T, unsigned> or std::is_same_v<T, std::int64_t>
                 or std::is_same_v<T, std::uint64_t> or std::is_same_v<T, std::uint8_t>
                 or std::is_same_v<T, char> or std::is_same_v<T, std::byte>;

template<Native T>
MKN_KUL_FN_SIG_RET MPI_Datatype native();

template<typename T>
    requires std::is_trivially_copyable_v<T>
MKN_KUL_FN_SIG_RET Datatype datatype();



template<Native T>
MPI_Datatype native()
{
    if constexpr (std::is_same_v<T, double>)
        return MPI_DOUBLE;
    else if constexpr (std::is_same_v<T, float>)
        return MPI_FLOAT;
    else if constexpr (std::is_same_v<T, int>)
        return MPI_INT;
    else if constexpr (std::is_same_v<T, unsigned>)
        return MPI_UNSIGNED;
    else if constexpr (std::is_same_v<T, std::int64_t>)
        return MPI_INT64_T;
    else if constexpr (std::is_same_v<T, std::uint64_t>)
        return MPI_UINT64_T;
    else if constexpr (std::is_same_v<T, std::uint8_t>)
        return MPI_UINT8_T;
    else if constexpr (std::is_same_v<T, char>)
        return MPI_CHAR;
    else
        return MPI_BYTE;
}
} // namespace damn::comm::mpi


namespace damn::comm::mpi::detail
{
template<typename T>
struct IsNativeArray : std::false_type
{
};
template<Native T, std::size_t N>
struct IsNativeArray<std::array<T, N>> : std::true_type
{
};
} // namespace damn::comm::mpi::detail


namespace damn::comm::mpi
{
template<typename T>
    requires std::is_trivially_copyable_v<T>
Datatype datatype()
{
    if constexpr (Native<T>)
        return {native<T>(), 1};
    else if constexpr (detail::IsNativeArray<T>::value)
        return {native<typename T::value_type>(), static_cast<int>(std::tuple_size_v<T>)};
    else
        return {MPI_BYTE, static_cast<int>(sizeof(T))};
}
} // namespace damn::comm::mpi

#endif // DAMN_COMM_MPI_DATATYPE_HPP
