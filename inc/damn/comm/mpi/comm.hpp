#ifndef DAMN_COMM_MPI_COMM_HPP
#define DAMN_COMM_MPI_COMM_HPP

// damn::comm's MPI backend: the life cycle, communicators, ranks (damn/comm/comm.hpp's)

#include "damn/core/def.hpp"

#include "damn/comm/def.hpp"
#include "damn/comm/mpi/mpi_header.hpp"

#include <cstddef>
#include <string>

namespace damn::comm::mpi
{
using Handle = MPI_Comm;

MKN_KUL_FN_SIG_RET Handle world();
MKN_KUL_FN_SIG_RET Handle null();

// the thread level MPI provides
Threads init(int* argc, char*** argv, Threads wanted);
void finalize();
MKN_KUL_FN_SIG_RET bool initialized();
MKN_KUL_FN_SIG_RET bool finalized();
MKN_KUL_FN_SIG_RET Threads thread_level();
[[noreturn]] void abort(Handle comm, int code);

MKN_KUL_FN_SIG_RET int rank(Handle comm);
MKN_KUL_FN_SIG_RET int size(Handle comm);
void barrier(Handle comm);
// the ranks of comm on this rank's node (shared memory), ordered as in comm
MKN_KUL_FN_SIG_RET Handle node(Handle comm);
void free(Handle& comm);
MKN_KUL_FN_SIG_RET std::string processor_name();
} // namespace damn::comm::mpi


namespace damn::comm::mpi::detail
{
MKN_KUL_FN_SIG_RET int level(Threads threads);
} // namespace damn::comm::mpi::detail


namespace damn::comm::mpi
{
inline Handle world()
{
    return MPI_COMM_WORLD;
}

inline Handle null()
{
    return MPI_COMM_NULL;
}

inline Threads init(int* const argc, char*** const argv, Threads const wanted)
{
    int got = 0;
    MPI_Init_thread(argc, argv, detail::level(wanted), &got);
    return thread_level();
}

inline void finalize()
{
    MPI_Finalize();
}

inline bool initialized()
{
    int flag = 0;
    MPI_Initialized(&flag);
    return flag != 0;
}

inline bool finalized()
{
    int flag = 0;
    MPI_Finalized(&flag);
    return flag != 0;
}

inline Threads thread_level()
{
    int level = MPI_THREAD_SINGLE;
    MPI_Query_thread(&level);
    if (level >= MPI_THREAD_MULTIPLE)
        return Threads::multiple;
    if (level >= MPI_THREAD_SERIALIZED)
        return Threads::serialized;
    if (level >= MPI_THREAD_FUNNELED)
        return Threads::funneled;
    return Threads::single;
}

inline void abort(Handle const comm, int const code)
{
    MPI_Abort(comm, code);
    __builtin_unreachable();
}

inline int rank(Handle const comm)
{
    int r = 0;
    MPI_Comm_rank(comm, &r);
    return r;
}

inline int size(Handle const comm)
{
    int s = 0;
    MPI_Comm_size(comm, &s);
    return s;
}

inline void barrier(Handle const comm)
{
    MPI_Barrier(comm);
}

inline Handle node(Handle const comm)
{
    Handle shared = MPI_COMM_NULL;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank(comm), MPI_INFO_NULL, &shared);
    return shared;
}

inline void free(Handle& comm)
{
    if (comm != MPI_COMM_NULL)
        MPI_Comm_free(&comm);
}

inline std::string processor_name()
{
    char name[MPI_MAX_PROCESSOR_NAME];
    int len = 0;
    MPI_Get_processor_name(name, &len);
    return std::string(name, static_cast<std::size_t>(len));
}

inline int detail::level(Threads const threads)
{
    switch (threads)
    {
        case Threads::single: return MPI_THREAD_SINGLE;
        case Threads::funneled: return MPI_THREAD_FUNNELED;
        case Threads::serialized: return MPI_THREAD_SERIALIZED;
        case Threads::multiple: return MPI_THREAD_MULTIPLE;
    }
    return MPI_THREAD_SINGLE;
}
} // namespace damn::comm::mpi

#endif // DAMN_COMM_MPI_COMM_HPP
