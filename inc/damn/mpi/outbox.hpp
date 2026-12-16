#ifndef DAMN_MPI_OUTBOX_HPP
#define DAMN_MPI_OUTBOX_HPP

// damn::mpi::Outbox: a lane of a rank's copies in flight (mpi::Copy), what outlives them: each
//  copy's own tag, and the sends and expected messages of a copy that ended unfinished (an
//  exception) until MPI is done with them. doc/mpi/copy.md#outbox

#include "damn/comm/exchange.hpp"
#include "damn/comm/mpi/exchange.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <utility>
#include <vector>

namespace damn::comm
{
class Comm;
} // namespace damn::comm

namespace damn::mpi
{
// a priority of copies, its own tags. One today: a level's step's copies (coupled / far lanes:
//  doc/mpi/copy.md#outbox)
enum class Lane : std::uint8_t { level, count };

class Outbox
{
public:
    // tags per lane: a copy's tag is reused this many copies later
    static constexpr int tags = 256;

    explicit Outbox(Lane const lane)
        : base_{0x100 + static_cast<int>(lane) * tags}
    {
    }

    // the next copy's tag: every rank takes one per copy, in the same order (copies are
    //  collective, over one communicator: the world's). Expected messages still parked under it are
    //  given up: a message sent tags copies ago has arrived, or was never sent
    MKN_KUL_FN_SIG_RET int next_tag(comm::Comm const& comm)
    {
        int const tag = base_ + static_cast<int>(epoch_++ % tags);
        progress(comm);
        std::erase_if(expected_, [&](Expected const& e) { return e.tag == tag; });
        return tag;
    }

    // a send the copy did not wait for: its buffer kept until it is done
    void park_send(std::vector<std::byte>&& buffer, comm::Request const request)
    {
        sends_.push_back({std::move(buffer), request});
    }

    // a message the copy did not receive: discarded when it arrives
    void park_expected(int const peer, int const tag) { expected_.push_back({peer, tag}); }

    // the parked sends done released, the parked messages arrived discarded
    void progress(comm::Comm const& comm)
    {
        std::erase_if(sends_, [](Send& s) { return comm::done(s.request); });
        std::erase_if(expected_, [&](Expected const& e) {
            if (!comm::probe(e.peer, e.tag, /*wait=*/false, comm))
                return false;
            comm::receive_message(e.peer, e.tag, discarded_, comm);
            return true;
        });
        discarded_ = {};
    }

    MKN_KUL_FN_SIG_RET std::size_t parked() const { return sends_.size() + expected_.size(); }

private:
    struct Send
    {
        std::vector<std::byte> buffer;
        comm::Request request;
    };
    struct Expected
    {
        int peer, tag;
    };

    int base_;
    std::size_t epoch_ = 0;
    std::vector<Send> sends_{};
    std::vector<Expected> expected_{};
    std::vector<std::byte> discarded_{};
};

// the rank's outbox of a lane
inline Outbox& outbox(Lane const lane = Lane::level)
{
    static std::array<Outbox, static_cast<std::size_t>(Lane::count)> lanes{Outbox{Lane::level}};
    return lanes[static_cast<std::size_t>(lane)];
}

} // namespace damn::mpi

#endif // DAMN_MPI_OUTBOX_HPP
