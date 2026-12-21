#ifndef DAMN_COMM_EXCHANGE_HPP
#define DAMN_COMM_EXCHANGE_HPP

// damn::comm point to point messages: posted, then waited; messages of a size the receiver does
//  not know (probed) go over MPI. Device buffers of known size: an NCCL / RCCL backend where built
//  (PhilipDeegan/damn#150), MPI (device aware) else: doc/comm/comm.md

#include "damn/core/def.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/mpi/exchange.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace damn::comm
{
using Request = mpi::Request;

MKN_KUL_FN_SIG_RET Request send(std::span<std::byte const> bytes, int peer, int tag,
                                Comm const& comm = world());
MKN_KUL_FN_SIG_RET Request receive(std::span<std::byte> bytes, int peer, int tag,
                                   Comm const& comm = world());
// received: each receive's bytes
void wait_all(std::span<Request> requests, std::span<std::size_t> received = {});
// whether a request is done (then it needs no wait)
MKN_KUL_FN_SIG_RET bool done(Request& request);
// a receive's bytes once done: waited for, or none if not done yet
MKN_KUL_FN_SIG_RET std::size_t wait(Request& request);
MKN_KUL_FN_SIG_RET std::optional<std::size_t> test(Request& request);
// a pending receive cancelled (true), or it had matched a message, now taken (false)
MKN_KUL_FN_SIG_RET bool cancel(Request& request);

// the size of peer's next message, which receive_message then takes; wait false: none if it has
//  not arrived
MKN_KUL_FN_SIG_RET std::optional<std::size_t> probe(int peer, int tag, bool wait = true,
                                                    Comm const& comm = world());
// the next message from peer into buffer (resized to it)
void receive_message(int peer, int tag, std::vector<std::byte>& buffer, Comm const& comm = world());
// the next message from any rank into buffer, its sender; wait false: none if none has arrived
MKN_KUL_FN_SIG_RET std::optional<int> receive_any(int tag, std::vector<std::byte>& buffer,
                                                  bool wait = true, Comm const& comm = world());

// whether device buffers may be sent and received as they are
MKN_KUL_FN_SIG_RET bool takes_device_buffers();



inline Request send(std::span<std::byte const> const bytes, int const peer, int const tag,
                    Comm const& comm)
{
    return mpi::send(bytes, peer, tag, comm.mpi());
}

inline Request receive(std::span<std::byte> const bytes, int const peer, int const tag,
                       Comm const& comm)
{
    return mpi::receive(bytes, peer, tag, comm.mpi());
}

inline void wait_all(std::span<Request> const requests, std::span<std::size_t> const received)
{
    mpi::wait_all(requests, received);
}

inline bool done(Request& request)
{
    return mpi::done(request);
}

inline std::size_t wait(Request& request)
{
    return mpi::wait(request);
}

inline std::optional<std::size_t> test(Request& request)
{
    return mpi::test(request);
}

inline bool cancel(Request& request)
{
    return mpi::cancel(request);
}

inline std::optional<std::size_t> probe(int const peer, int const tag, bool const wait,
                                        Comm const& comm)
{
    return mpi::probe(peer, tag, wait, comm.mpi());
}

inline void receive_message(int const peer, int const tag, std::vector<std::byte>& buffer,
                            Comm const& comm)
{
    mpi::receive_message(peer, tag, buffer, comm.mpi());
}

inline std::optional<int> receive_any(int const tag, std::vector<std::byte>& buffer,
                                      bool const wait, Comm const& comm)
{
    return mpi::receive_any(tag, buffer, wait, comm.mpi());
}

inline bool takes_device_buffers()
{
    static bool const aware = mpi::device_aware();
    return aware;
}

} // namespace damn::comm

#endif // DAMN_COMM_EXCHANGE_HPP
