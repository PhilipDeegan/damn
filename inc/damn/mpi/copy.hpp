#ifndef DAMN_MPI_COPY_HPP
#define DAMN_MPI_COPY_HPP

// damn::amr copies between patches of any rank, collective: doc/mpi/copy.md
// every source is read (1, 2) before anything is written (3, 4), so sums and maxes use the
// values from before the copy. Device resources take a device path: doc/mpi/copy.md
// damn::mpi::Copy spreads the steps over the level's work: doc/mpi/copy.md#in-flight

#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/logger.hpp"

#include "damn/amr/copy.hpp"
#include "damn/amr/neighbours.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/exchange.hpp"
#include "damn/mpi/outbox.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace damn::amr
{
template<std::size_t dim, typename PatchData>
struct LevelData;
} // namespace damn::amr

namespace damn::mpi
{
namespace detail
{
    MKN_KUL_FN_SIG_RET inline std::span<std::byte const> bytes_of(void const* const at,
                                                                  std::size_t const n)
    {
        return {static_cast<std::byte const*>(at), n};
    }
    MKN_KUL_FN_SIG_RET inline std::span<std::byte> bytes_of(void* const at, std::size_t const n)
    {
        return {static_cast<std::byte*>(at), n};
    }

#if DAMN_HAVE_GPU
    // device buffers handed over as they are: a transport that does not read them on the device
    //  would read them on the host
    inline void check_device_aware()
    {
        if (!comm::takes_device_buffers())
            throw std::runtime_error("damn::mpi::copy: device resources need a GPU aware MPI");
    }

    // the device path: field messages' sizes are the plan's, so receives are posted first
    template<amr::Arrival arrival, std::size_t dim, typename PatchData>
    void copy_on_device(amr::Plan<dim> const& plan, amr::detail::DeviceTable<dim>& table,
                        amr::LevelData<dim, PatchData> const& ld, comm::Comm const& comm,
                        std::array<int, 2> const tags)
    {
        if (!table.to.empty() or !table.from.empty())
            check_device_aware();
        auto const value = sizeof(double);

        core::ScratchVector<comm::Request> recvs;
        recvs.resize(table.from.size());
        for (std::size_t k = 0; k < table.from.size(); ++k)
        {
            auto const& peer = table.from[k];
            recvs[k] = comm::receive(bytes_of(table.recv.data() + peer.begin, peer.count * value),
                                     peer.rank, tags[0], comm);
        }

        core::ScratchVector<comm::Request> sends;
        sends.resize(table.to.size());
        {
            DAMN_LOG_SCOPE(2, "damn::mpi::copy::pack_send");
            amr::pack_on_device(table); // done when it returns: the launch waits
            for (std::size_t k = 0; k < table.to.size(); ++k)
            {
                auto const& peer = table.to[k];
                sends[k] = comm::send(bytes_of(table.send.data() + peer.begin, peer.count * value),
                                      peer.rank, tags[0], comm);
            }
        }

        core::ScratchVector<std::size_t> received;
        received.resize(table.from.size());
        {
            DAMN_LOG_SCOPE(2, "damn::mpi::copy::wait"); // for the peers' messages
            comm::wait_all(recvs, received);
        }
        for (std::size_t k = 0; k < table.from.size(); ++k)
        {
            if (received[k] != table.from[k].count * value)
                throw std::runtime_error("damn::mpi::copy: rank "
                                         + std::to_string(table.from[k].rank)
                                         + "'s message does not match this rank's plan");
        }

        {
            DAMN_LOG_SCOPE(2, "damn::mpi::copy::finish");
            amr::finish_on_device<arrival>(plan, table, ld);
        }
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::sends"); // until the peers have received them
        comm::wait_all(sends);
    }
#endif // DAMN_HAVE_GPU

#if DAMN_HAVE_GPU && DAMN_HAVE_THRUST
    // leaving items on the device: per peer a counts message (host, its size the plan's), then
    //  its blocks (device), received at the place the counts give
    template<std::size_t dim, typename Access, typename PatchData>
    void items_on_device(amr::Plan<dim> const& plan, amr::detail::ItemTable<dim>& table,
                         Access const& access, amr::LevelData<dim, PatchData>& ld,
                         comm::Comm const& comm, std::array<int, 2> const tags)
    {
        if (!table.to.empty() or !table.from.empty())
            check_device_aware();
        auto const words = sizeof(std::uint64_t);

        core::ScratchVector<comm::Request> counts;
        counts.resize(table.from.size());
        for (std::size_t k = 0; k < table.from.size(); ++k)
        {
            auto& peer = table.from[k];
            counts[k]  = comm::receive(bytes_of(peer.header.data(), peer.header.size() * words),
                                       peer.rank, tags[1], comm);
        }

        core::ScratchVector<comm::Request> sends;
        sends.resize(2 * table.to.size());
        {
            DAMN_LOG_SCOPE(2, "damn::mpi::copy::pack_send");
            amr::pack_items_on_device(plan, access, ld, table); // done when it returns
            auto const* const send = reinterpret_cast<std::byte const*>(table.send.data());
            for (std::size_t k = 0; k < table.to.size(); ++k)
            {
                auto const& peer = table.to[k];
                sends[2 * k] = comm::send(bytes_of(peer.header.data(), peer.header.size() * words),
                                          peer.rank, tags[1], comm);
                sends[2 * k + 1]
                    = comm::send(bytes_of(send + peer.begin, peer.bytes), peer.rank, tags[0], comm);
            }
        }

        {
            DAMN_LOG_SCOPE(2, "damn::mpi::copy::wait"); // for the peers' counts
            comm::wait_all(counts);
        }
        std::size_t bytes = 0;
        for (std::size_t k = 0; k < table.from.size(); ++k)
        {
            auto& peer = table.from[k];
            peer.begin = bytes;
            peer.bytes = amr::detail::received_bytes(plan, table, k);
            bytes += peer.bytes;
        }
        table.recv.resize(bytes / words);

        core::ScratchVector<comm::Request> recvs;
        recvs.resize(table.from.size());
        core::ScratchVector<std::size_t> received;
        received.resize(table.from.size());
        auto* const recv = reinterpret_cast<std::byte*>(table.recv.data());
        for (std::size_t k = 0; k < table.from.size(); ++k)
        {
            auto const& peer = table.from[k];
            recvs[k]
                = comm::receive(bytes_of(recv + peer.begin, peer.bytes), peer.rank, tags[0], comm);
        }
        {
            DAMN_LOG_SCOPE(2, "damn::mpi::copy::wait"); // for the peers' items
            comm::wait_all(recvs, received);
        }
        for (std::size_t k = 0; k < table.from.size(); ++k)
        {
            if (received[k] != table.from[k].bytes or !amr::place_received(plan, table, k))
                throw std::runtime_error("damn::mpi::copy: rank "
                                         + std::to_string(table.from[k].rank)
                                         + "'s items do not match its counts");
        }

        {
            DAMN_LOG_SCOPE(2, "damn::mpi::copy::finish");
            amr::unpack_items_on_device(plan, access, ld, table);
            amr::detail::appended(plan, access, ld); // local and received items in, each once
        }
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::sends"); // until the peers have received them
        comm::wait_all(sends);
    }
#endif // DAMN_HAVE_GPU && DAMN_HAVE_THRUST

    // one damn::mpi::Copy per lane at a time: its messages matched by peer and the lane's tags
    //  (#57)
    inline std::array<bool, static_cast<std::size_t>(Lane::count)> copy_in_flight{};

    // damn::mpi::Copy's schedule, built once per plan (plan.in_flight), with its per copy state
    struct InFlight
    {
        using Clock = std::chrono::steady_clock;

        std::vector<int> ranks{};             // per peer, rank order
        std::vector<std::size_t> pieces_at{}; // per peer + 1, into pieces (CSR)
        std::vector<std::size_t> pieces{};    // into plan.outgoing, plan order: the message's
        std::vector<std::size_t> feeds_at{};  // per local patch + 1, into feeds (CSR)
        std::vector<std::size_t> feeds{};     // peers, a patch feeding one counted once
        std::vector<std::size_t> feeders{};   // per peer: local patches it waits for
        std::vector<std::size_t> remote_first{};

        // local moves (host fields: assign, sum, max), by destination patch d: piece indices
        std::vector<std::size_t> into_at{}, into{};     // per d + 1 (CSR): local pieces, plan order
        std::vector<std::size_t> remote_at{}, remote{}; // per d + 1: received ones, plan.from order
        std::vector<std::size_t> out_at{}, out{};       // per local patch + 1: local pieces from it
        std::vector<std::size_t> fed_by_at{}, fed_by{}; // per peer + 1: the local patches it reads
        std::vector<std::size_t> groups_at{};           // per d + 1: plan.fold_groups (Borders)
        // per d: what its moves wait for: itself, each local piece's source, each received
        //  piece, each message its values go in (packed: a fold must not change them before)
        std::vector<std::size_t> needs{};
        std::vector<std::uint8_t> moving{}; // per d: has moves

        // release_at_done: per entry of pieces, its piece's offset in its peer's message, and per
        //  peer the message's bytes (fields: their sizes are the plan's); made on first use
        std::vector<std::size_t> at_in_message{}, message_bytes{};
        // per d: its moves written (or none to write) and every read of it done
        std::unique_ptr<std::atomic<std::uint8_t>[]> written{};
        // release_at_done: per d, every value it waits for in (its moves wait for wait(d))
        std::vector<std::uint8_t> arrived{};
        // release_at_done, items: per local piece its items, per entry of pieces its piece's
        //  (their sizes vary), kept so a step does not allocate once grown
        std::vector<std::vector<std::byte>> local_items{}, out_items{};

        std::vector<std::size_t> waiting{};
        std::vector<std::size_t> need{};                      // per d, needs counted down
        std::vector<std::uint8_t> sent{}, done{}, received{}; // per peer, patch, plan.from entry
        std::vector<comm::Request> sends{};
        std::vector<std::size_t> probed{}; // simulate_latency's message sizes, per plan.from entry
        std::vector<std::optional<Clock::time_point>> due{};
    };

    template<std::size_t dim>
    InFlight& in_flight(amr::Plan<dim>& plan, std::size_t const n_local)
    {
        if (plan.in_flight)
            return *static_cast<InFlight*>(plan.in_flight.get());

        auto made = std::make_shared<InFlight>();
        auto& f   = *made;
        for (auto const& piece : plan.outgoing)
            f.ranks.push_back(piece.dst_rank);
        std::sort(f.ranks.begin(), f.ranks.end());
        f.ranks.erase(std::unique(f.ranks.begin(), f.ranks.end()), f.ranks.end());
        auto const peer_of = [&](int const rank) {
            return static_cast<std::size_t>(std::lower_bound(f.ranks.begin(), f.ranks.end(), rank)
                                            - f.ranks.begin());
        };

        f.pieces_at.assign(f.ranks.size() + 1, 0);
        for (auto const& piece : plan.outgoing)
            ++f.pieces_at[peer_of(piece.dst_rank) + 1];
        std::partial_sum(f.pieces_at.begin(), f.pieces_at.end(), f.pieces_at.begin());
        f.pieces.resize(plan.outgoing.size());
        {
            auto at = f.pieces_at;
            for (std::size_t i = 0; i < plan.outgoing.size(); ++i)
                f.pieces[at[peer_of(plan.outgoing[i].dst_rank)]++] = i;
        }

        std::vector<std::pair<std::size_t, std::size_t>> fed; // (local patch, peer), unique
        for (auto const& piece : plan.outgoing)
        {
            if (piece.src.local >= n_local)
                throw std::runtime_error("damn::mpi::Copy: an outgoing piece from no local patch");
            fed.emplace_back(piece.src.local, peer_of(piece.dst_rank));
        }
        std::sort(fed.begin(), fed.end());
        fed.erase(std::unique(fed.begin(), fed.end()), fed.end());
        f.feeds_at.assign(n_local + 1, 0);
        f.feeders.assign(f.ranks.size(), 0);
        for (auto const& [patch, peer] : fed)
        {
            ++f.feeds_at[patch + 1];
            ++f.feeders[peer];
            f.feeds.push_back(peer);
        }
        std::partial_sum(f.feeds_at.begin(), f.feeds_at.end(), f.feeds_at.begin());

        for (std::size_t i = 0; i < n_local; ++i)
            if (f.feeds_at[i] != f.feeds_at[i + 1])
                f.remote_first.push_back(i);
        for (std::size_t i = 0; i < n_local; ++i)
            if (f.feeds_at[i] == f.feeds_at[i + 1])
                f.remote_first.push_back(i);

        // CSR of pieces by a patch: key(i) per piece index i, those of no patch left out
        auto const csr = [&](std::vector<std::size_t>& at, std::vector<std::size_t>& of,
                             auto const& indices, auto const& key) {
            at.assign(n_local + 1, 0);
            for (auto const i : indices)
                if (auto const k = key(i); k < n_local)
                    ++at[k + 1];
            std::partial_sum(at.begin(), at.end(), at.begin());
            of.resize(at.back());
            auto next = at;
            for (auto const i : indices)
                if (auto const k = key(i); k < n_local)
                    of[next[k]++] = i;
        };
        auto const& pieces = plan.pieces;
        std::vector<std::size_t> all(pieces.size()), received;
        std::iota(all.begin(), all.end(), std::size_t{0});
        for (auto const& [rank, indices] : plan.from)
            received.insert(received.end(), indices.begin(), indices.end());
        auto const local_dst = [&](std::size_t const i) {
            return amr::detail::is_local(pieces[i]) ? pieces[i].dst : amr::not_local;
        };
        csr(f.into_at, f.into, all, local_dst);
        csr(f.remote_at, f.remote, received, [&](std::size_t const i) { return pieces[i].dst; });
        csr(f.out_at, f.out, all, [&](std::size_t const i) {
            return amr::detail::is_local(pieces[i]) ? pieces[i].src.local : amr::not_local;
        });

        f.fed_by_at.assign(f.ranks.size() + 1, 0);
        for (auto const& [patch, peer] : fed)
            ++f.fed_by_at[peer + 1];
        std::partial_sum(f.fed_by_at.begin(), f.fed_by_at.end(), f.fed_by_at.begin());
        f.fed_by.resize(fed.size());
        {
            auto next = f.fed_by_at;
            for (auto const& [patch, peer] : fed)
                f.fed_by[next[peer]++] = patch;
        }

        f.groups_at.assign(n_local + 1, 0);
        for (auto const& group : plan.fold_groups)
            ++f.groups_at[pieces[plan.fold_order[group.begin]].dst + 1];
        std::partial_sum(f.groups_at.begin(), f.groups_at.end(), f.groups_at.begin());

        f.needs.assign(n_local, 1);
        f.moving.assign(n_local, 0);
        for (std::size_t d = 0; d < n_local; ++d)
        {
            auto const into     = f.into_at[d + 1] - f.into_at[d];
            auto const received = f.remote_at[d + 1] - f.remote_at[d];
            f.needs[d] += into + received + (f.feeds_at[d + 1] - f.feeds_at[d]);
            f.moving[d] = into + received > 0;
        }

        f.written      = std::make_unique<std::atomic<std::uint8_t>[]>(n_local);
        plan.in_flight = made;
        return f;
    }
} // namespace detail

// a copy in flight while the level's work runs: doc/mpi/copy.md#in-flight
// n, pairs, access, ld and comm outlive the Copy; comm calls from one thread (Threads::funneled).
//  lane: one Copy in flight per lane, a plan of its own (amr::plan_for's slot) and tags
template<amr::Region region, amr::Arrival arrival, std::size_t dim, typename Access,
         typename PatchData>
class Copy
{
    using Clock = detail::InFlight::Clock;

public:
    Copy(amr::CopyOp<region, arrival> const op, amr::Neighbours<dim>& n,
         std::vector<amr::ResourcePair> const& pairs, Access const& access,
         amr::LevelData<dim, PatchData>& ld, comm::Comm const& comm = comm::world(),
         Lane const lane = Lane::level)
        : op_{op}
        , access_{access}
        , ld_{ld}
        , comm_{comm}
        , lane_{static_cast<std::size_t>(lane)}
        , outbox_{outbox(lane)}
        , plan_{(amr::check_access(access, pairs.size()),
                 amr::plan_for(region, n, ld, pairs, lane_))}
        , f_{detail::in_flight(plan_, ld.patches.size())}
    {
        // before the plan's per copy state is reset: another Copy may be on the same plan
        if (detail::copy_in_flight[lane_])
            throw std::runtime_error("damn::mpi::Copy: another copy is in flight on its lane");

        // on the device or not, from the resources' sides (a host and device mix throws here); the
        //  table, the resources' addresses, made by finish(), after the work (a plan's first use)
#if DAMN_HAVE_GPU
        if constexpr (region != amr::Region::Leaving)
            on_device_ = plan_.device ? amr::detail::device_table(plan_, access, ld).usable
                                      : amr::detail::plan_sides(plan_, access, ld).device > 0;
#endif
#if DAMN_HAVE_GPU && DAMN_HAVE_THRUST
        if constexpr (region == amr::Region::Leaving)
            on_device_ = plan_.device ? amr::detail::item_table(plan_, access, ld).usable
                                      : amr::detail::item_plan_sides(plan_, access, ld).device > 0;
#endif

#if DAMN_HAVE_GPU
        if (on_device_ and (!f_.ranks.empty() or !plan_.from.empty()))
            detail::check_device_aware(); // before the lane: nothing exchanged
#endif
        f_.waiting = f_.feeders;
        f_.sent.assign(f_.ranks.size(), 0);
        f_.done.assign(ld.patches.size(), 0);
        f_.received.assign(plan_.from.size(), 0);
        f_.sends.assign(f_.ranks.size(), comm::Request{});
        for (std::size_t d = 0; d < ld.patches.size(); ++d)
            f_.written[d].store(0, std::memory_order_relaxed);
        if (moves_())
        {
            f_.need = f_.needs;
            amr::detail::local_sources(plan_); // received ones' set as they come
        }
        // last: a constructor that throws leaves none in flight, nothing on the channel
        ch_                           = &outbox_.open(comm, f_.ranks.size());
        detail::copy_in_flight[lane_] = true;
    }

    Copy(Copy const&)            = delete;
    Copy& operator=(Copy const&) = delete;

    // unfinished (an exception): its sends parked in the outbox, so the next copies reuse no
    //  buffer MPI still reads; messages left pending break the lane until a reset
    ~Copy()
    {
        wait_moves_(); // none still writing the level
        if (!finished_ and !comm::finalized())
            abandon_();
        detail::copy_in_flight[lane_] = false;
    }

    // a dispatch order for the work before the copy (ThreadPool::PatchHooks::order)
    MKN_KUL_FN_SIG_RET std::span<std::size_t const> remote_first() const { return f_.remote_first; }

    // done(i) packs patch i's values for every piece it feeds, then i is the caller's again
    //  (else i is the copy's until finish), and a destination is written by wait (or finish)
    //  alone: host resources, before any done (doc/mpi/copy.md#released)
    void release_at_done();

    // local patch i's sources are final
    void done(std::size_t const i)
    {
        if (on_device_ or i >= f_.done.size() or f_.done[i])
            return;
        if (release_)
            return release_done_(i);
        mark_done_(i);
        for (auto k = f_.feeds_at[i]; k < f_.feeds_at[i + 1]; ++k)
            if (--f_.waiting[f_.feeds[k]] == 0)
                send_(f_.feeds[k]);
    }

    // release_at_done: every value local patch d waits for in (wait(d) does not wait)
    MKN_KUL_FN_SIG_RET bool ready(std::size_t const d) const
    {
        return release_ and f_.arrived[d] != 0;
    }
    // release_at_done: until ready(d), receiving what d waits for, then d written (once); throws
    //  unless can_wait(d) (it would never be ready)
    void wait(std::size_t d);
    // release_at_done: d local and done, and its local sources too
    MKN_KUL_FN_SIG_RET bool can_wait(std::size_t d) const;

    // benchmarks on one node, where messages arrive at once: doc/mpi/copy.md#in-flight
    void simulate_latency(std::function<double(int, std::size_t)> latency)
    {
        latency_ = std::move(latency);
        f_.due.assign(plan_.from.size(), std::nullopt);
        f_.probed.assign(plan_.from.size(), 0);
    }

    // receives what has arrived, writes nothing
    void poll()
    {
        if (on_device_)
            return;
        for (std::size_t j = 0; j < plan_.from.size(); ++j)
        {
            if (f_.received[j])
                continue;
            auto const peer = plan_.from[j].first;
            if (!latency_)
            {
                if (comm::probe(peer, outbox_.tag(), /*wait=*/false, comm_))
                    receive_(j);
                continue;
            }
            if (!f_.due[j])
                if (auto const bytes = comm::probe(peer, outbox_.tag(), /*wait=*/false, comm_))
                {
                    f_.probed[j] = *bytes;
                    f_.due[j]    = due_of_(j);
                }
            if (f_.due[j] and Clock::now() >= *f_.due[j])
                receive_(j);
        }
    }

    void finish()
    {
        finish_();
        finished_ = true;
    }

private:
    void finish_()
    {
        using namespace amr;
        DAMN_LOG_SCOPE(2, "damn::mpi::copy<" + std::string{name(op_)} + ">");

#if DAMN_HAVE_GPU
        if constexpr (region != Region::Leaving)
            if (on_device_)
            {
                auto& table = amr::detail::device_table(plan_, access_, ld_);
                exchanging_ = true;
                detail::copy_on_device<arrival>(plan_, table, ld_, comm_, outbox_.tags);
                exchanging_ = false;
                return counted_(table, Outbox::Kind::data);
            }
#endif
#if DAMN_HAVE_GPU && DAMN_HAVE_THRUST
        if constexpr (region == Region::Leaving)
            if (on_device_)
            {
                auto& table = amr::detail::item_table(plan_, access_, ld_);
                exchanging_ = true;
                detail::items_on_device(plan_, table, access_, ld_, comm_, outbox_.tags);
                exchanging_ = false;
                counted_(table, Outbox::Kind::counts);
                return counted_(table, Outbox::Kind::data);
            }
#endif

        if (release_) // every patch not done, done (each message sent once full), all received,
        {             //  every destination not written by wait written
            for (std::size_t i = 0; i < f_.done.size(); ++i)
                if (!f_.done[i])
                    release_done_(i);
            for (std::size_t j = 0; j < plan_.from.size(); ++j)
                if (!f_.received[j])
                {
                    wait_(j);
                    receive_(j);
                }
            for (std::size_t d = 0; d < f_.done.size(); ++d)
                write_(d);
            DAMN_LOG_SCOPE(2, "damn::mpi::copy::sends");
            comm::wait_all(f_.sends);
            return;
        }

        // 1. send: every message not sent yet packed, then sent (a packing failure sends none)
        {
            DAMN_LOG_SCOPE(2, "damn::mpi::copy::pack_send");
            for (std::size_t p = 0; p < f_.ranks.size(); ++p)
                if (!f_.sent[p])
                    pack_(p);
            for (std::size_t p = 0; p < f_.ranks.size(); ++p)
                if (!f_.sent[p])
                    post_(p);
        }

        if constexpr (arrival != Arrival::Append)
        {
            // 2. local moves: each destination's as its sources are final (here, those not done)
            for (std::size_t i = 0; i < f_.done.size(); ++i)
                if (!f_.done[i])
                    mark_done_(i);

            // 3. receive: each message's pieces moved as their destinations are ready
            for (std::size_t j = 0; j < plan_.from.size(); ++j)
                if (!f_.received[j])
                {
                    wait_(j);
                    receive_(j);
                }

            // 4. the moves run elsewhere ended
            DAMN_LOG_SCOPE(2, "damn::mpi::copy::moves");
            wait_moves_();
            if (auto error = std::exchange(move_error_, nullptr))
                std::rethrow_exception(error);
        }
        else // items: the local in, then the received, then each destination resource once
        {
            {
                DAMN_LOG_SCOPE(2, "damn::mpi::copy::local");
                amr::detail::append_items(plan_, access_, ld_);
            }
            for (std::size_t j = 0; j < plan_.from.size(); ++j)
            {
                auto const& [peer, indices] = plan_.from[j];
                if (!f_.received[j])
                {
                    wait_(j);
                    receive_(j);
                }

                DAMN_LOG_SCOPE(2, "damn::mpi::copy::unpack");
                auto const& buffer  = plan_.received[peer];
                std::byte const* at = buffer.data();
                for (auto const i : indices)
                    unpack_piece<arrival>(region, plan_.pieces[i], access_, ld_, at);
                if (at != buffer.data() + buffer.size())
                    throw std::runtime_error("damn::mpi::copy: rank " + std::to_string(peer)
                                             + "'s message does not match this rank's plan");
            }
            DAMN_LOG_SCOPE(2, "damn::mpi::copy::finish");
            amr::detail::appended(plan_, access_, ld_);
        }
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::sends"); // until the peers have received them
        comm::wait_all(f_.sends);
    }

    // the sends posted parked (room kept by open: no allocation); a peer not sent to, or a
    //  message not received, breaks the lane: its next copies would match them
    void abandon_() noexcept
    {
        if (exchanging_)
        {
            ch_->state = Outbox::State::lost;
            return;
        }
        bool pending = false;
        for (std::size_t p = 0; p < f_.ranks.size(); ++p)
            if (f_.sent[p])
                ch_->sends.push_back({std::exchange(plan_.sent[f_.ranks[p]], {}), f_.sends[p]});
            else
                pending = true;
        for (std::size_t j = 0; j < plan_.from.size(); ++j)
            pending = pending or !f_.received[j];
        if (pending)
            ch_->state = Outbox::State::broken;
    }

    // a device copy's messages of a kind: to each peer, from each peer
    void counted_(auto const& table, Outbox::Kind const kind)
    {
        for (auto const& peer : table.to)
            ch_->posted(peer.rank, kind);
        for (auto const& peer : table.from)
            ch_->received(peer.rank, kind);
    }

    // release_at_done's done(i): i's values packed into each message it feeds, at their places, a
    //  message sent once every feeder packed; i's local pieces packed (mark_done_), then every
    //  read of i done
    void release_done_(std::size_t const i)
    {
        thread_local std::vector<std::byte> one; // a piece's values, then at their place
        for (auto k = f_.feeds_at[i]; k < f_.feeds_at[i + 1]; ++k)
        {
            auto const p = f_.feeds[k];
            auto& buffer = plan_.sent[f_.ranks[p]];
            for (auto e = f_.pieces_at[p]; e < f_.pieces_at[p + 1]; ++e)
                if (auto const& piece = plan_.outgoing[f_.pieces[e]]; piece.src.local == i)
                {
                    if constexpr (arrival == amr::Arrival::Append) // whole at post_
                    {
                        f_.out_items[e].clear();
                        amr::pack_piece(region, piece, access_, ld_, f_.out_items[e]);
                        continue;
                    }
                    one.clear();
                    amr::pack_piece(region, piece, access_, ld_, one);
                    if (one.size() != piece.bytes)
                        throw std::runtime_error("damn::mpi::Copy: a piece's values are not its "
                                                 "plan's size");
                    std::memcpy(buffer.data() + f_.at_in_message[e], one.data(), one.size());
                }
        }
        mark_done_(i);
        for (auto k = f_.feeds_at[i]; k < f_.feeds_at[i + 1]; ++k)
        {
            ready_(i); // its values in that message
            if (--f_.waiting[f_.feeds[k]] == 0)
                post_(f_.feeds[k]);
        }
    }

    // peer p's message (done(): its sources final)
    void send_(std::size_t const p)
    {
        if (f_.sent[p])
            return;
        pack_(p);
        post_(p);
    }

    void pack_(std::size_t const p)
    {
        auto& buffer = plan_.sent[f_.ranks[p]];
        buffer.clear();
        for (auto k = f_.pieces_at[p]; k < f_.pieces_at[p + 1]; ++k)
        {
            DAMN_LOG_SCOPE(3, "damn::mpi::copy::pack_send::piece"); // one patch overlap
            amr::pack_piece(region, plan_.outgoing[f_.pieces[k]], access_, ld_, buffer);
        }
    }

    void post_(std::size_t const p)
    {
        if constexpr (arrival == amr::Arrival::Append)
            if (release_) // its pieces' items in plan order, each after its bytes (a receiver
            {             //  finds each piece's without unpacking the ones before)
                auto& buffer = plan_.sent[f_.ranks[p]];
                buffer.clear();
                for (auto e = f_.pieces_at[p]; e < f_.pieces_at[p + 1]; ++e)
                {
                    auto const& items = f_.out_items[e];
                    std::uint64_t const bytes{items.size()};
                    auto const at = buffer.size();
                    buffer.resize(at + sizeof(bytes));
                    std::memcpy(buffer.data() + at, &bytes, sizeof(bytes));
                    buffer.insert(buffer.end(), items.begin(), items.end());
                }
            }
        f_.sends[p] = comm::send(plan_.sent[f_.ranks[p]], f_.ranks[p], outbox_.tag(), comm_);
        f_.sent[p]  = 1;
        ch_->posted(f_.ranks[p]);
        if (moves_() and !release_) // the patches it read may change now (released: at done)
            for (auto k = f_.fed_by_at[p]; k < f_.fed_by_at[p + 1]; ++k)
                ready_(f_.fed_by[k]);
    }

    // local moves: host fields (items: all at finish)
    MKN_KUL_FN_SIG_RET bool moves_() const
    {
        return arrival != amr::Arrival::Append and !on_device_;
    }

    // patch i's sources final: its local pieces packed (sums, maxes: before its own fold), then
    //  it and the destinations it feeds a step nearer their moves
    void mark_done_(std::size_t const i)
    {
        f_.done[i] = 1;
        if (!moves_() and !release_)
            return;
        if constexpr (arrival == amr::Arrival::Append) // released: its local pieces' items
            for (auto k = f_.out_at[i]; k < f_.out_at[i + 1]; ++k)
            {
                f_.local_items[f_.out[k]].clear();
                amr::pack_piece(region, plan_.pieces[f_.out[k]], access_, ld_,
                                f_.local_items[f_.out[k]]);
            }
        else if (arrival == amr::Arrival::Sum or arrival == amr::Arrival::Max or release_)
            for (auto k = f_.out_at[i]; k < f_.out_at[i + 1]; ++k)
                amr::detail::pack_local_piece(plan_, plan_.pieces[f_.out[k]], access_, ld_);
        ready_(i);
        for (auto k = f_.out_at[i]; k < f_.out_at[i + 1]; ++k)
            ready_(plan_.pieces[f_.out[k]].dst);
    }

    // release_at_done: d's moves, once, here (its values all in)
    void write_(std::size_t const d)
    {
        if (f_.written[d].load(std::memory_order_relaxed))
            return;
        if (!f_.arrived[d])
            throw std::logic_error("damn::mpi::Copy: a destination written before its values");
        if (f_.moving[d])
            move_(d);
        f_.written[d].store(1, std::memory_order_release);
    }

    // one of d's needs met: its moves run when none are left
    void ready_(std::size_t const d)
    {
        if (--f_.need[d] != 0)
            return;
        if (release_) // written by wait(d) or finish
        {
            f_.arrived[d] = 1;
            return;
        }
        if (!f_.moving[d])
            return f_.written[d].store(1, std::memory_order_release);
        if constexpr (arrival == amr::Arrival::Append) // here: appending is not known thread safe
        {
            move_(d);
            return f_.written[d].store(1, std::memory_order_release);
        }
        auto& pool = core::ThreadPool::INSTANCE();
        moving_ += pool.siblings() > 0;
        pool.sibling_task([this, d]() noexcept {
            try
            {
                move_(d);
                f_.written[d].store(1, std::memory_order_release);
            }
            catch (...)
            {
                std::scoped_lock lock{move_mutex_};
                if (!move_error_)
                    move_error_ = std::current_exception();
            }
        });
    }

    // d's moves, in the order of a copy without them: assign local then received pieces, max
    //  received then local, sums by fold_group
    void move_(std::size_t const d)
    {
        using amr::Arrival;
        auto const& pieces  = plan_.pieces;
        auto const received = [&] {
            for (auto k = f_.remote_at[d]; k < f_.remote_at[d + 1]; ++k)
            {
                std::byte const* at = plan_.sources[f_.remote[k]];
                amr::unpack_piece<arrival>(region, pieces[f_.remote[k]], access_, ld_, at);
            }
        };
        if constexpr (arrival == Arrival::Append) // as finish: local, received, then appended
        {
            for (auto k = f_.into_at[d]; k < f_.into_at[d + 1]; ++k)
            {
                std::byte const* at = f_.local_items[f_.into[k]].data();
                amr::unpack_piece<arrival>(region, pieces[f_.into[k]], access_, ld_, at);
            }
            received();
            amr::detail::appended(plan_, access_, ld_, d);
        }
        else if constexpr (arrival == Arrival::Sum)
            for (auto g = f_.groups_at[d]; g < f_.groups_at[d + 1]; ++g)
                amr::detail::fold_group(plan_, g, access_, ld_);
        else if constexpr (arrival == Arrival::Assign)
        {
            for (auto k = f_.into_at[d]; k < f_.into_at[d + 1]; ++k)
                if (release_) // the source's values as they were at its done
                {
                    std::byte const* at = plan_.sources[f_.into[k]];
                    amr::unpack_piece<arrival>(region, pieces[f_.into[k]], access_, ld_, at);
                }
                else
                    amr::detail::assign_piece(pieces[f_.into[k]], access_, ld_);
            received();
        }
        else if constexpr (arrival == Arrival::Max)
        {
            received();
            for (auto k = f_.into_at[d]; k < f_.into_at[d + 1]; ++k)
            {
                std::byte const* at = plan_.sources[f_.into[k]];
                amr::unpack_piece<arrival>(region, pieces[f_.into[k]], access_, ld_, at);
            }
        }
    }

    // the moves on sibling threads ended (noexcept: destructors call it)
    void wait_moves_() noexcept
    {
        if (moving_ == 0)
            return;
        try
        {
            core::ThreadPool::INSTANCE().sibling_wait();
        }
        catch (...)
        {
        }
        moving_ = 0;
    }

    // until plan.from entry j's message is here (simulate_latency: and due)
    void wait_(std::size_t const j)
    {
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::wait"); // for the peer's message
        if (!latency_)
            return; // receive_message waits
        if (!f_.due[j])
        {
            f_.probed[j] = *comm::probe(plan_.from[j].first, outbox_.tag(), /*wait=*/true, comm_);
            f_.due[j]    = due_of_(j);
        }
        std::this_thread::sleep_until(*f_.due[j]);
    }

    MKN_KUL_FN_SIG_RET Clock::time_point due_of_(std::size_t const j) const
    {
        auto const s = latency_(plan_.from[j].first, f_.probed[j]);
        return Clock::now()
               + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s));
    }

    void receive_(std::size_t const j)
    {
        auto const peer = plan_.from[j].first;
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::recv"); // the message out of the transport
        comm::receive_message(peer, outbox_.tag(), plan_.received[peer], comm_);
        f_.received[j] = 1;
        ch_->received(peer);
        if (!moves_() and !release_)
            return;

        // each piece's values in the message, in plan order, then their destinations nearer
        auto const& buffer  = plan_.received[peer];
        std::byte const* at = buffer.data();
        for (auto const i : plan_.from[j].second)
        {
            auto bytes = plan_.pieces[i].bytes;
            if constexpr (arrival == amr::Arrival::Append) // released: each piece's bytes first
            {
                std::uint64_t n = 0;
                if (at + sizeof(n) > buffer.data() + buffer.size())
                    break;
                std::memcpy(&n, at, sizeof(n));
                at += sizeof(n);
                bytes = static_cast<std::size_t>(n);
            }
            if (at + bytes > buffer.data() + buffer.size())
                break; // checked below
            plan_.sources[i] = at;
            at += bytes;
        }
        if (at != buffer.data() + buffer.size())
            throw std::runtime_error("damn::mpi::copy: rank " + std::to_string(peer)
                                     + "'s message does not match this rank's plan");
        for (auto const i : plan_.from[j].second)
            ready_(plan_.pieces[i].dst);
    }

    amr::CopyOp<region, arrival> op_;
    Access const& access_;
    amr::LevelData<dim, PatchData>& ld_;
    comm::Comm const& comm_;
    std::size_t lane_;
    Outbox& outbox_;
    Outbox::Channel* ch_ = nullptr; // comm's, on outbox_'s lane
    bool finished_       = false;
    bool release_        = false; // release_at_done
    bool exchanging_     = false; // within a device copy's exchange
    std::size_t moving_  = 0;     // moves given to sibling threads, not waited for
    std::mutex move_mutex_;
    std::exception_ptr move_error_ = nullptr; // the first move's that threw
    amr::Plan<dim>& plan_;
    detail::InFlight& f_;
    bool on_device_ = false; // one launch packs every piece: done() and poll() wait for finish()
    std::function<double(int, std::size_t)> latency_{};
};

template<amr::Region region, amr::Arrival arrival, std::size_t dim, typename Access,
         typename PatchData>
void Copy<region, arrival, dim, Access, PatchData>::release_at_done()
{
    if (on_device_)
        throw std::runtime_error("damn::mpi::Copy::release_at_done: host resources only");
    if (std::ranges::find(f_.done, 1) != f_.done.end())
        throw std::runtime_error("damn::mpi::Copy::release_at_done: before any done");
    if (f_.at_in_message.size() != f_.pieces.size()) // once per plan
    {
        f_.at_in_message.assign(f_.pieces.size(), 0);
        f_.message_bytes.assign(f_.ranks.size(), 0);
        for (std::size_t p = 0; p < f_.ranks.size(); ++p)
            for (auto e = f_.pieces_at[p]; e < f_.pieces_at[p + 1]; ++e)
            {
                f_.at_in_message[e] = f_.message_bytes[p];
                f_.message_bytes[p] += plan_.outgoing[f_.pieces[e]].bytes;
            }
    }
    f_.arrived.assign(f_.done.size(), 0);
    if constexpr (arrival == amr::Arrival::Append) // counted down from here, as fields' from open
    {
        f_.local_items.resize(plan_.pieces.size());
        f_.out_items.resize(f_.pieces.size());
        f_.need = f_.needs;
        plan_.sources.assign(plan_.pieces.size(), nullptr);
    }
    else
        for (std::size_t p = 0; p < f_.ranks.size(); ++p)
            plan_.sent[f_.ranks[p]].resize(f_.message_bytes[p]);
    release_ = true;
}

template<amr::Region region, amr::Arrival arrival, std::size_t dim, typename Access,
         typename PatchData>
void Copy<region, arrival, dim, Access, PatchData>::wait(std::size_t const d)
{
    if (!release_)
        throw std::runtime_error("damn::mpi::Copy::wait: after release_at_done only");
    auto const never = [&](std::string const& why) {
        throw std::runtime_error("damn::mpi::Copy::wait: patch " + std::to_string(d) + " " + why);
    };
    if (!can_wait(d))
        never(d >= f_.done.size() ? "is not local"
              : !f_.done[d]       ? "is not done"
                                  : "has a local source not done");
    while (!ready(d))
    {
        poll();
        if (ready(d))
            break;
        bool received = false; // a message d waits for, waited for
        for (std::size_t j = 0; j < plan_.from.size() and !received; ++j)
            if (!f_.received[j])
                for (auto const i : plan_.from[j].second)
                    if (plan_.pieces[i].dst == d)
                    {
                        wait_(j);
                        receive_(j);
                        received = true;
                        break;
                    }
        if (!received)
            throw std::logic_error("damn::mpi::Copy::wait: patch " + std::to_string(d)
                                   + " waits for nothing left to receive");
    }
    write_(d);
}

template<amr::Region region, amr::Arrival arrival, std::size_t dim, typename Access,
         typename PatchData>
bool Copy<region, arrival, dim, Access, PatchData>::can_wait(std::size_t const d) const
{
    if (!release_ or d >= f_.done.size() or !f_.done[d])
        return false;
    for (auto k = f_.into_at[d]; k < f_.into_at[d + 1]; ++k)
        if (!f_.done[plan_.pieces[f_.into[k]].src.local])
            return false;
    return true;
}

// access: amr::by_name, or accessors one per pair
template<amr::Region region, amr::Arrival arrival, std::size_t dim, typename Access,
         typename PatchData>
void copy(amr::CopyOp<region, arrival> const op, amr::Neighbours<dim>& n,
          std::vector<amr::ResourcePair> const& pairs, Access const& access,
          amr::LevelData<dim, PatchData>& ld, comm::Comm const& comm = comm::world())
{
    Copy{op, n, pairs, access, ld, comm}.finish();
}

template<amr::Region region, amr::Arrival arrival, std::size_t dim, typename PatchData>
void copy(amr::CopyOp<region, arrival> const op, amr::Neighbours<dim>& n,
          std::vector<amr::ResourcePair> const& pairs, amr::LevelData<dim, PatchData>& ld,
          comm::Comm const& comm = comm::world())
{
    copy(op, n, pairs, amr::by_name, ld, comm);
}

// fields: the same name on both sides
template<amr::Region region, amr::Arrival arrival, std::size_t dim, typename PatchData>
void copy(amr::CopyOp<region, arrival> const op, amr::Neighbours<dim>& n,
          std::vector<std::string> const& names, amr::LevelData<dim, PatchData>& ld,
          comm::Comm const& comm = comm::world())
{
    copy(op, n, amr::same_names(names), ld, comm);
}

} // namespace damn::mpi

#endif // DAMN_MPI_COPY_HPP
