#ifndef DAMN_MPI_REGRID_HPP
#define DAMN_MPI_REGRID_HPP

// damn::amr regrids over MPI (damn/amr/regrid.hpp): the same regrid, with patches moving
// between ranks; collective over the ranks holding either level's patches
//
// memory: transfers to another rank are packed into that peer's buffer as each old patch is
// visited (then freed), and sent once the buffer reaches chunk bytes. While more than
// max_in_flight bytes are being sent, the rank receives what has arrived (and frees completed
// sends) before packing more. Messages hold whole transfers, in map order: MPI keeps the
// messages of a peer in order, so a receiver unpacks them against its own map

#include "damn/core/def.hpp"
#include "damn/core/logger.hpp"

#include "damn/amr/level_data.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/amr/regrid.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/exchange.hpp"

#include <cstddef>
#include <initializer_list>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace damn::mpi
{
inline constexpr int regrid_tag = 0xdb;

struct RegridLimits
{
    std::size_t chunk         = std::size_t{64} << 20;  // send a peer's buffer at this size
    std::size_t max_in_flight = std::size_t{256} << 20; // sent, not yet received, by this rank
};

template<std::size_t dim, typename PatchData, typename Make>
MKN_KUL_FN_SIG_RET amr::LevelData<dim, PatchData>
regrid(amr::RegridMap<dim> const& map, amr::LevelData<dim, PatchData>&& old, Make&& make,
       RegridLimits const limits = {}, comm::Comm const& comm = comm::world())
{
    using namespace amr;
    DAMN_LOG_SCOPE(1, "damn::mpi::regrid");

    // what comes from each peer, in map order
    std::map<int, std::vector<Transfer<dim> const*>> incoming;
    std::size_t expected = 0;
    for (auto const& t : map.transfers)
        if (t.src == not_local)
        {
            incoming[t.from.rank].push_back(&t);
            ++expected;
        }
    std::map<int, std::size_t> cursor; // next incoming transfer per peer

    struct Send
    {
        std::vector<std::byte> buffer;
        comm::Request request;
    };
    std::list<Send> sends; // in flight
    std::size_t in_flight = 0;
    std::map<int, std::vector<std::byte>> buffers; // per peer, being packed

    std::vector<std::byte> received;

    // received holds peer's message
    auto const unpack = [&](int const peer, auto& new_data) {
        auto const& from     = incoming[peer];
        auto& next           = cursor[peer];
        std::byte const* at  = received.data();
        std::byte const* end = received.data() + received.size();
        while (at < end)
        {
            if (next == from.size())
                throw std::runtime_error("damn::mpi::regrid: rank " + std::to_string(peer)
                                         + " sent more than this rank's map expects");
            auto const& t = *from[next++];
            amr::detail::unpack_transfer(map, t, new_data(t.dst), at);
            --expected;
        }
        if (at != end)
            throw std::runtime_error("damn::mpi::regrid: rank " + std::to_string(peer)
                                     + "'s message does not match this rank's map");
    };

    // receives whatever has arrived, frees completed sends
    auto const progress = [&](auto& new_data) {
        while (expected)
        {
            auto const peer = comm::receive_any(regrid_tag, received, /*wait=*/false, comm);
            if (!peer)
                break;
            unpack(*peer, new_data);
        }
        for (auto it = sends.begin(); it != sends.end();)
        {
            if (comm::done(it->request))
            {
                in_flight -= it->buffer.size();
                it = sends.erase(it);
            }
            else
                ++it;
        }
    };

    auto const flush = [&](int const peer, std::vector<std::byte>& buffer) {
        auto& s = sends.emplace_back(Send{std::move(buffer), {}});
        buffer  = {};
        in_flight += s.buffer.size();
        s.request = comm::send(s.buffer, peer, regrid_tag, comm);
    };

    return amr::detail::regrid(
        map, std::move(old), make,
        [&](Transfer<dim> const& t, PatchData& src, auto& new_data) { // send
            auto& buffer = buffers[t.to.rank];
            amr::detail::pack_transfer(map, t, src, buffer);
            if (buffer.size() >= limits.chunk)
                flush(t.to.rank, buffer);
            if (in_flight > limits.max_in_flight)
            {
                DAMN_LOG_SCOPE(2, "damn::mpi::regrid::over_max_in_flight");
                while (in_flight > limits.max_in_flight)
                    progress(new_data);
            }
        },
        [&](auto& new_data) { // finish
            for (auto& [peer, buffer] : buffers)
                if (!buffer.empty())
                    flush(peer, buffer);
            DAMN_LOG_SCOPE(2, "damn::mpi::regrid::receive"); // waits for other ranks
            while (expected)
                unpack(*comm::receive_any(regrid_tag, received, /*wait=*/true, comm), new_data);
            for (auto& s : sends)
                comm::wait_all(std::span{&s.request, 1});
            sends.clear();
        });
}

} // namespace damn::mpi

#endif // DAMN_MPI_REGRID_HPP
