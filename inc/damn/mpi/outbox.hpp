#ifndef DAMN_MPI_OUTBOX_HPP
#define DAMN_MPI_OUTBOX_HPP

// damn::mpi::Outbox: what a lane of a rank's copies (mpi::Copy) keeps beyond any one copy, per
//  communicator: the messages posted to and received from each peer, the sends of copies that
//  ended unfinished (an exception) until MPI is done with them, and whether such a copy left
//  messages pending (broken: copies throw until reset). doc/mpi/copy.md#outbox

#include "damn/comm/comm.hpp"
#include "damn/comm/exchange.hpp"
#include "damn/comm/gather.hpp"
#include "damn/comm/mpi/comm.hpp"
#include "damn/comm/mpi/exchange.hpp"
#include "damn/comm/mpi/mpi_header.hpp"
#include "damn/comm/reduce.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <list>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace damn::mpi
{
inline constexpr int copy_tag        = 0xda;
inline constexpr int copy_counts_tag = 0xdd; // device items: their counts before them

// copies in flight together, a Copy at a time on each, with tags of its own: level, a level's
//  step's copies; the others by index (Lane{k}, k < count), e.g. a step's stages, each its own
//  while clusters run apart (doc/mpi/copy.md#outbox)
enum class Lane : std::uint8_t { level, count = 16 };

// a lane's tags, its data's then its counts': level's copy_tag and copy_counts_tag, the others
//  beyond every other transfer's
MKN_KUL_FN_SIG_RET constexpr std::array<int, 2> lane_tags(Lane const lane)
{
    auto const l = static_cast<int>(lane);
    if (l == 0)
        return {copy_tag, copy_counts_tag};
    return {0x1000 + 2 * l, 0x1001 + 2 * l};
}
} // namespace damn::mpi


namespace damn::mpi::detail
{
// comm's channels forgotten in every lane when it is freed (an attribute deleted with it):
//  MPI may give a freed communicator's handle to the next one
void watch(comm::mpi::Handle comm);
} // namespace damn::mpi::detail


namespace damn::mpi
{
class Outbox
{
public:
    // the tags a copy's messages use, each counted apart: tags[kind], the lane's
    enum class Kind : std::uint8_t { data, counts };
    std::array<int, 2> tags = lane_tags(Lane::level);

    MKN_KUL_FN_SIG_RET int tag(Kind const kind = Kind::data) const
    {
        return tags[static_cast<std::size_t>(kind)];
    }

    enum class State : std::uint8_t {
        clean,  // every message posted on it received, or still to be by a running copy
        broken, // an abandoned copy left messages pending: reset() before the next copy
        lost,   // abandoned within a device copy's exchange: what it posted is not known
    };

    // a lane on one communicator
    struct Channel
    {
        struct Send
        {
            std::vector<std::byte> buffer;
            comm::Request request;
        };

        comm::mpi::Handle handle;
        std::size_t n = 0;                  // the communicator's ranks
        std::vector<std::uint64_t> sent{};  // per kind, per peer: messages posted
        std::vector<std::uint64_t> taken{}; // per kind, per peer: messages received
        std::vector<Send> sends{};          // abandoned copies', until MPI is done with them
        State state = State::clean;

        void posted(int const peer, Kind const kind = Kind::data) { ++sent[at_(peer, kind)]; }
        void received(int const peer, Kind const kind = Kind::data) { ++taken[at_(peer, kind)]; }

    private:
        MKN_KUL_FN_SIG_RET std::size_t at_(int const peer, Kind const kind) const
        {
            return static_cast<std::size_t>(kind) * n + static_cast<std::size_t>(peer);
        }
    };

    // comm's channel for a copy with peers peers: throws unless clean; the parked sends done
    //  released, room for this copy's kept (its destructor parks them, allocating nothing)
    MKN_KUL_FN_SIG_RET Channel& open(comm::Comm const& comm, std::size_t const peers)
    {
        auto& ch = channel(comm);
        if (ch.state != State::clean)
            throw std::runtime_error(
                "damn::mpi::Copy: an abandoned copy left messages pending on this lane: "
                "damn::mpi::reset(comm) on every rank first");
        std::erase_if(ch.sends, [](auto& s) { return comm::done(s.request); });
        ch.sends.reserve(ch.sends.size() + peers);
        release_retired_();
        return ch;
    }

    MKN_KUL_FN_SIG_RET Channel& channel(comm::Comm const& comm)
    {
        auto const handle = comm.mpi();
        for (auto& ch : channels_)
            if (ch.handle == handle)
                return ch;
        auto const n = static_cast<std::size_t>(comm.size());
        Channel ch{.handle = handle,
                   .n      = n,
                   .sent   = std::vector<std::uint64_t>(tags.size() * n, 0),
                   .taken  = std::vector<std::uint64_t>(tags.size() * n, 0)};
        detail::watch(handle);
        // found only once whole: nothing above left half made
        return channels_.emplace_back(std::move(ch));
    }

    // the channels kept, freed communicators' with parked sends included
    MKN_KUL_FN_SIG_RET std::size_t size() const { return channels_.size(); }

    // handle's communicator freed: its channels never found again (a Copy on it is the
    //  caller's error), released now, or with parked sends once MPI is done with them (the next
    //  open). No MPI call: this runs within MPI_Comm_free
    void forget(comm::mpi::Handle const handle)
    {
        std::erase_if(channels_, [&](Channel& ch) {
            if (ch.handle != handle)
                return false;
            ch.handle = comm::mpi::null();
            return ch.sends.empty();
        });
    }

    // collective over comm, every rank (broken or not): the messages abandoned copies posted
    //  received and dropped, the parked sends waited for, the channel clean. Throws on every rank
    //  if one's is lost
    void reset(comm::Comm const& comm)
    {
        auto& ch = channel(comm);
        if (comm::any(ch.state == State::lost, comm))
            throw std::runtime_error("damn::mpi::reset: a device copy was abandoned within its "
                                     "exchange: its messages are not known");
        auto const me    = static_cast<std::size_t>(comm.rank());
        auto const width = tags.size() * ch.n;
        auto const all   = comm::all_gather_flat(std::span<std::uint64_t const>{ch.sent}, comm);
        std::vector<std::byte> dropped;
        for (std::size_t k = 0; k < tags.size(); ++k)
            for (std::size_t p = 0; p < ch.n; ++p)
                for (auto owed = all[p * width + k * ch.n + me] - ch.taken[k * ch.n + p]; owed > 0;
                     --owed)
                    comm::receive_message(static_cast<int>(p), tags[k], dropped, comm);
        for (auto& s : ch.sends) // in place: nothing allocated once the messages are dropped
            comm::wait_all(std::span{&s.request, 1});
        ch.sends = {};
        std::ranges::fill(ch.sent, 0);
        std::ranges::fill(ch.taken, 0);
        ch.state = State::clean;
    }

private:
    // freed communicators' channels whose parked sends are all done
    void release_retired_()
    {
        std::erase_if(channels_, [](Channel& ch) {
            if (ch.handle != comm::mpi::null())
                return false;
            std::erase_if(ch.sends, [](auto& s) { return comm::done(s.request); });
            return ch.sends.empty();
        });
    }

    std::list<Channel> channels_{}; // a Copy holds its channel: erasing others leaves it be
};

// the rank's outbox of a lane
inline Outbox& outbox(Lane const lane = Lane::level)
{
    // never destroyed: MPI_Finalize, maybe after static destruction, forgets the world's channels
    static auto& lanes = *[] {
        auto* made = new std::array<Outbox, static_cast<std::size_t>(Lane::count)>{};
        for (std::size_t l = 0; l < made->size(); ++l)
            (*made)[l].tags = lane_tags(static_cast<Lane>(l));
        return made;
    }();
    return lanes.at(static_cast<std::size_t>(lane));
}
} // namespace damn::mpi


namespace damn::mpi::detail
{
inline int on_free(MPI_Comm const comm, int, void*, void*)
{
    for (std::size_t l = 0; l < static_cast<std::size_t>(Lane::count); ++l)
        outbox(static_cast<Lane>(l)).forget(comm);
    return MPI_SUCCESS;
}

inline void watch(comm::mpi::Handle const comm)
{
    static int const key = [] {
        int k = MPI_KEYVAL_INVALID;
        MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, on_free, &k, nullptr);
        return k;
    }();
    void* value = nullptr;
    int found   = 0;
    MPI_Comm_get_attr(comm, key, &value, &found);
    if (!found) // set once: setting it again would delete the first, forgetting comm
        MPI_Comm_set_attr(comm, key, nullptr);
}
} // namespace damn::mpi::detail


namespace damn::mpi
{
// collective over comm: after any rank abandoned a copy on it (doc/mpi/copy.md#outbox)
inline void reset(comm::Comm const& comm = comm::world(), Lane const lane = Lane::level)
{
    outbox(lane).reset(comm);
}
} // namespace damn::mpi

#endif // DAMN_MPI_OUTBOX_HPP
