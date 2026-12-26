#ifndef DAMN_COMM_MPI_EXCHANGE_HPP
#define DAMN_COMM_MPI_EXCHANGE_HPP

// damn::comm's MPI backend: point to point messages (damn/comm/exchange.hpp's); messages of a
//  size the receiver does not know are probed, which only this backend can do

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"

#include "damn/comm/mpi/comm.hpp"
#include "damn/comm/mpi/mpi_header.hpp"

#include "mkn/gpu/def.hpp" // IWYU pragma: keep (MKN_GPU_CUDA, MKN_GPU_ROCM: GPU hardware builds)
#include "mkn/kul/limits.hpp"

#if DAMN_HAVE_GPU && __has_include(<mpi-ext.h>)
#include <mpi-ext.h> // MPIX_Query_cuda_support, MPIX_Query_rocm_support (Open MPI)
#endif

#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace damn::comm::mpi
{
struct Request
{
    MPI_Request request = MPI_REQUEST_NULL;
};

MKN_KUL_FN_SIG_RET Request send(std::span<std::byte const> bytes, int peer, int tag, Handle comm);
MKN_KUL_FN_SIG_RET Request receive(std::span<std::byte> bytes, int peer, int tag, Handle comm);
// received: each request's bytes (receives; sends give 0)
void wait_all(std::span<Request> requests, std::span<std::size_t> received = {});
MKN_KUL_FN_SIG_RET bool done(Request& request);
// a receive's bytes once done: waited for, or none if not done yet
MKN_KUL_FN_SIG_RET std::size_t wait(Request& request);
MKN_KUL_FN_SIG_RET std::optional<std::size_t> test(Request& request);
// a pending receive cancelled (true), or it had matched a message, now taken (false)
MKN_KUL_FN_SIG_RET bool cancel(Request& request);

// the size of peer's next message; wait false: none if it has not arrived
MKN_KUL_FN_SIG_RET std::optional<std::size_t> probe(int peer, int tag, bool wait, Handle comm);
// the next message from peer, its size probed, into buffer (resized)
void receive_message(int peer, int tag, std::vector<std::byte>& buffer, Handle comm);
// the next message from any rank into buffer: its sender; wait false: none if nothing has arrived
MKN_KUL_FN_SIG_RET std::optional<int> receive_any(int tag, std::vector<std::byte>& buffer,
                                                  bool wait, Handle comm);

// whether MPI reads and writes device buffers itself (CUDA / ROCm aware)
MKN_KUL_FN_SIG_RET bool device_aware();
} // namespace damn::comm::mpi


namespace damn::comm::mpi::detail
{
MKN_KUL_FN_SIG_RET int bytes(std::size_t n);
MKN_KUL_FN_SIG_RET std::size_t count(MPI_Status const& status);
void receive_probed(MPI_Status const& status, int tag, std::vector<std::byte>& buffer, Handle comm);
} // namespace damn::comm::mpi::detail


namespace damn::comm::mpi
{
inline Request send(std::span<std::byte const> const bytes, int const peer, int const tag,
                    Handle const comm)
{
    Request r;
    MPI_Isend(bytes.data(), detail::bytes(bytes.size()), MPI_BYTE, peer, tag, comm, &r.request);
    return r;
}

inline Request receive(std::span<std::byte> const bytes, int const peer, int const tag,
                       Handle const comm)
{
    Request r;
    MPI_Irecv(bytes.data(), detail::bytes(bytes.size()), MPI_BYTE, peer, tag, comm, &r.request);
    return r;
}

inline void wait_all(std::span<Request> const requests, std::span<std::size_t> const received)
{
    static_assert(sizeof(Request) == sizeof(MPI_Request), "requests: MPI's array");
    auto* const raw = reinterpret_cast<MPI_Request*>(requests.data());
    auto const n    = static_cast<int>(requests.size());
    if (received.empty())
    {
        MPI_Waitall(n, raw, MPI_STATUSES_IGNORE);
        return;
    }
    thread_local std::vector<MPI_Status> status; // reused: per step
    status.resize(requests.size());
    MPI_Waitall(n, raw, status.data());
    for (std::size_t k = 0; k < requests.size(); ++k)
        received[k] = detail::count(status[k]);
}

inline bool done(Request& request)
{
    int flag = 0;
    MPI_Test(&request.request, &flag, MPI_STATUS_IGNORE);
    return flag != 0;
}

inline std::size_t wait(Request& request)
{
    MPI_Status status;
    MPI_Wait(&request.request, &status);
    return detail::count(status);
}

inline std::optional<std::size_t> test(Request& request)
{
    int flag = 0;
    MPI_Status status;
    MPI_Test(&request.request, &flag, &status);
    if (!flag)
        return std::nullopt;
    return detail::count(status);
}

inline bool cancel(Request& request)
{
    if (request.request == MPI_REQUEST_NULL)
        return false;
    MPI_Cancel(&request.request);
    MPI_Status status;
    MPI_Wait(&request.request, &status);
    int cancelled = 0;
    MPI_Test_cancelled(&status, &cancelled);
    return cancelled != 0;
}

inline std::optional<std::size_t> probe(int const peer, int const tag, bool const wait,
                                        Handle const comm)
{
    MPI_Status status;
    if (wait)
        MPI_Probe(peer, tag, comm, &status);
    else
    {
        int flag = 0;
        MPI_Iprobe(peer, tag, comm, &flag, &status);
        if (!flag)
            return std::nullopt;
    }
    return detail::count(status);
}

inline void receive_message(int const peer, int const tag, std::vector<std::byte>& buffer,
                            Handle const comm)
{
    MPI_Status status;
    MPI_Probe(peer, tag, comm, &status);
    detail::receive_probed(status, tag, buffer, comm);
}

inline std::optional<int> receive_any(int const tag, std::vector<std::byte>& buffer,
                                      bool const wait, Handle const comm)
{
    MPI_Status status;
    if (wait)
        MPI_Probe(MPI_ANY_SOURCE, tag, comm, &status);
    else
    {
        int flag = 0;
        MPI_Iprobe(MPI_ANY_SOURCE, tag, comm, &flag, &status);
        if (!flag)
            return std::nullopt;
    }
    detail::receive_probed(status, tag, buffer, comm);
    return status.MPI_SOURCE;
}

// "device" buffers without GPU hardware (mkn.gpu's CPU backend) are the host's: any MPI takes them
inline bool device_aware()
{
#if !DAMN_HAVE_GPU
    return true;
#elif MKN_GPU_CUDA && defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
    return MPIX_Query_cuda_support() == 1;
#elif MKN_GPU_ROCM && defined(MPIX_ROCM_AWARE_SUPPORT) && MPIX_ROCM_AWARE_SUPPORT
    return MPIX_Query_rocm_support() == 1;
#else
    return false;
#endif
}

inline int detail::bytes(std::size_t const n)
{
    if (n > static_cast<std::size_t>(mkn::kul::max_v<int>))
        throw std::runtime_error("damn::comm::mpi: a message over 2GB");
    return static_cast<int>(n);
}

inline std::size_t detail::count(MPI_Status const& status)
{
    int n = 0;
    MPI_Get_count(&status, MPI_BYTE, &n);
    if (n == MPI_UNDEFINED or n < 0) // a native peer's message over 2GB: not supported
        throw std::runtime_error("damn::comm::mpi: a message over 2GB");
    return static_cast<std::size_t>(n);
}

inline void detail::receive_probed(MPI_Status const& status, int const tag,
                                   std::vector<std::byte>& buffer, Handle const comm)
{
    buffer.resize(count(status));
    MPI_Recv(buffer.data(), bytes(buffer.size()), MPI_BYTE, status.MPI_SOURCE, tag, comm,
             MPI_STATUS_IGNORE);
}
} // namespace damn::comm::mpi

#endif // DAMN_COMM_MPI_EXCHANGE_HPP
