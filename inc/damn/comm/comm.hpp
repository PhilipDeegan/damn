#ifndef DAMN_COMM_COMM_HPP
#define DAMN_COMM_COMM_HPP

// damn::comm: how ranks talk, whatever carries it; call sites name no transport, a backend per
//  build and data (MPI always, for control and host data: damn/comm/mpi/): doc/comm/comm.md
// This file: the life cycle, communicators, ranks

#include "damn/core/def.hpp"

#include "damn/comm/def.hpp"
#include "damn/comm/mpi/comm.hpp"

#include <utility>

namespace damn::comm
{
// a group of ranks: the world's, or one made from it (owned: freed with it)
class Comm
{
public:
    Comm() = default; // the world
    Comm(Comm&& that) noexcept;
    Comm& operator=(Comm&& that) noexcept;
    Comm(Comm const&)            = delete;
    Comm& operator=(Comm const&) = delete;
    ~Comm();

    MKN_KUL_FN_SIG_RET int rank() const;
    MKN_KUL_FN_SIG_RET int size() const;
    void barrier() const;
    // the ranks of this one on this rank's node (sharing its memory), in this one's order
    MKN_KUL_FN_SIG_RET Comm node() const;

    // the MPI communicator, for MPI's own clients (parallel HDF5); else the backends'
    MKN_KUL_FN_SIG_RET mpi::Handle mpi() const { return mpi_; }

private:
    explicit Comm(mpi::Handle const owned)
        : mpi_{owned}
        , owned_{true}
    {
    }

    mpi::Handle mpi_ = mpi::world();
    bool owned_      = false;
};

MKN_KUL_FN_SIG_RET Comm const& world();

// argc, argv: the program's, or none; the thread level provided (it may be under wanted)
Threads init(int& argc, char**& argv, Threads wanted = Threads::single);
Threads init(Threads wanted = Threads::single);
void finalize();
MKN_KUL_FN_SIG_RET bool initialized();
MKN_KUL_FN_SIG_RET bool finalized();
MKN_KUL_FN_SIG_RET Threads thread_level();
[[noreturn]] void abort(int code = 1, Comm const& comm = world());

// the world's
MKN_KUL_FN_SIG_RET int rank();
MKN_KUL_FN_SIG_RET int size();
void barrier();



inline Comm::Comm(Comm&& that) noexcept
    : mpi_{std::exchange(that.mpi_, mpi::world())}
    , owned_{std::exchange(that.owned_, false)}
{
}

inline Comm& Comm::operator=(Comm&& that) noexcept
{
    if (this != &that)
    {
        if (owned_)
            mpi::free(mpi_);
        mpi_   = std::exchange(that.mpi_, mpi::world());
        owned_ = std::exchange(that.owned_, false);
    }
    return *this;
}

inline Comm::~Comm()
{
    if (owned_ and !mpi::finalized())
        mpi::free(mpi_);
}

inline int Comm::rank() const
{
    return mpi::rank(mpi_);
}

inline int Comm::size() const
{
    return mpi::size(mpi_);
}

inline void Comm::barrier() const
{
    mpi::barrier(mpi_);
}

inline Comm Comm::node() const
{
    return Comm{mpi::node(mpi_)};
}

inline Comm const& world()
{
    static Comm const w;
    return w;
}

inline Threads init(int& argc, char**& argv, Threads const wanted)
{
    return mpi::init(&argc, &argv, wanted);
}

inline Threads init(Threads const wanted)
{
    return mpi::init(nullptr, nullptr, wanted);
}

inline void finalize()
{
    mpi::finalize();
}

inline bool initialized()
{
    return mpi::initialized();
}

inline bool finalized()
{
    return mpi::finalized();
}

inline Threads thread_level()
{
    return mpi::thread_level();
}

inline void abort(int const code, Comm const& comm)
{
    mpi::abort(comm.mpi(), code);
}

inline int rank()
{
    return world().rank();
}

inline int size()
{
    return world().size();
}

inline void barrier()
{
    world().barrier();
}

} // namespace damn::comm

#endif // DAMN_COMM_COMM_HPP
