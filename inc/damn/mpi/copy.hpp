#ifndef DAMN_MPI_COPY_HPP
#define DAMN_MPI_COPY_HPP

// damn::amr copies between patches of any rank, collective: doc/mpi/copy.md
// every source is read (1, 2) before anything is written (3, 4), so sums and maxes use the
// values from before the copy. Device resources take a device path: doc/mpi/copy.md
// damn::mpi::Copy spreads the steps over the level's work: doc/mpi/copy.md#in-flight

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/logger.hpp"

#include "damn/amr/copy.hpp"
#include "damn/amr/neighbours.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/exchange.hpp"
#include "damn/mpi/copy_dao.hpp"
#include "damn/mpi/outbox.hpp"

#include <algorithm>
#include <chrono>
#include <compare>
#include <cstddef>
#include <cstdint>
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
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::amr
{
template<std::size_t dim, typename PatchData>
struct LevelData;
} // namespace damn::amr

namespace damn::mpi
{
// a copy in flight while the level's work runs: doc/mpi/copy.md#in-flight
// comm calls from one thread (Threads::funneled)
// DAO: its CopyDAO type, the spec
template<typename DAO>
class Copy
{
public:
    static constexpr auto region  = DAO::region;
    static constexpr auto arrival = DAO::arrival;
    static constexpr auto dim     = DAO::dim;
    using Access                  = DAO::Access_t;
    using PatchData               = DAO::PatchData_t;

    explicit Copy(DAO const& in)
        : impl_{in}
    {
    }

    // the DAO's members as plain arguments, in order
    Copy(auto&& first, auto&&... args)
        requires(not std::is_same_v<std::decay_t<decltype(first)>, DAO>
                 and not std::is_same_v<std::decay_t<decltype(first)>, Copy>)
        : Copy(DAO{std::forward<decltype(first)>(first), std::forward<decltype(args)>(args)...})
    {
    }

    Copy(Copy const&)            = delete;
    Copy& operator=(Copy const&) = delete;

    // a dispatch order for the work before the copy (ThreadPool::PatchHooks::order)
    MKN_KUL_FN_SIG_RET std::span<std::size_t const> remote_first() const
    {
        return impl_.f_.remote_first;
    }

    // local patch i's sources are final
    void done(std::size_t const i) { impl_.done(i); }

    // benchmarks on one node, where messages arrive at once: doc/mpi/copy.md#in-flight
    void simulate_latency(std::function<double(int, std::size_t)> latency)
    {
        impl_.simulate_latency(std::move(latency));
    }

    // receives what has arrived, writes nothing
    void poll() { impl_.poll(); }

    void finish()
    {
        impl_.finish();
        impl_.finished_ = true;
    }

private:
    struct Impl; // the copy's state and steps: defined below

    Impl impl_;
};

// from the DAO's members as plain arguments
template<typename... Args>
Copy(Args&&...) -> Copy<decltype(CopyDAO{std::declval<Args>()...})>;

template<amr::Region region, amr::Arrival arrival, std::size_t dim, typename Access,
         typename PatchData>
void copy(CopyDAO<region, arrival, dim, Access, PatchData> const& in)
{
    Copy{in}.finish();
}
DAMN_DAO_FN(, copy, CopyDAO)

template<amr::Region region, amr::Arrival arrival, std::size_t dim, typename PatchData>
void copy(CopyByNameDAO<region, arrival, dim, PatchData> const& in)
{
    copy(in.op, in.n, in.pairs, amr::by_name, in.ld, in.comm);
}
DAMN_DAO_FN(, copy, CopyByNameDAO)

} // namespace damn::mpi


namespace damn::mpi::detail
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
#endif // DAMN_HAVE_GPU

// one damn::mpi::Copy per rank at a time: its messages matched by peer and copy_tag (#57)
inline bool copy_in_flight = false;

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

    plan.in_flight = made;
    return f;
}

} // namespace damn::mpi::detail


namespace damn::mpi
{
// Copy's state and steps
template<typename DAO>
struct Copy<DAO>::Impl
{
    using Clock = std::chrono::steady_clock;

    explicit Impl(DAO const& in);
    Impl(Impl const&)            = delete;
    Impl& operator=(Impl const&) = delete;
    // unfinished (an exception): its sends parked in the outbox, so the next copies reuse no
    //  buffer MPI still reads; messages left pending break the lane until a reset
    ~Impl();

    void done(std::size_t i);
    void simulate_latency(std::function<double(int, std::size_t)> latency);
    void poll();
    void finish();
#if DAMN_HAVE_GPU
    void fields_on_device(amr::detail::DeviceTable<dim>& table);
#endif
#if DAMN_HAVE_GPU && DAMN_HAVE_THRUST
    void items_on_device(amr::detail::ItemTable<dim>& table);
#endif
    void abandon() noexcept;
    void counted(auto const& table, Outbox::Kind kind);
    void send(std::size_t p);
    void pack(std::size_t p);
    void post(std::size_t p);
    MKN_KUL_FN_SIG_RET bool moves() const;
    void mark_done(std::size_t i);
    void ready(std::size_t d);
    void move(std::size_t d);
    void wait_moves() noexcept;
    void wait(std::size_t j);
    MKN_KUL_FN_SIG_RET Clock::time_point due_of(std::size_t j) const;
    void receive(std::size_t j);

    amr::CopyOp<region, arrival> op_;
    Access const& access_;
    amr::LevelData<dim, PatchData>& ld_;
    comm::Comm const& comm_;
    Outbox& outbox_      = outbox();
    Outbox::Channel* ch_ = nullptr; // comm's, on outbox_'s lane
    bool finished_       = false;
    bool exchanging_     = false; // within a device copy's exchange
    std::size_t moving_  = 0;     // moves given to sibling threads, not waited for
    std::mutex move_mutex_;
    std::exception_ptr move_error_ = nullptr; // the first move's that threw
    amr::Plan<dim>& plan_;
    detail::InFlight& f_;
    bool on_device_ = false; // one launch packs every piece: done() and poll() wait for finish()
    std::function<double(int, std::size_t)> latency_{};
};

template<typename DAO>
Copy<DAO>::Impl::Impl(DAO const& in)
    : op_{in.op}
    , access_{in.access}
    , ld_{in.ld}
    , comm_{in.comm}
    , plan_{(amr::check_access(in.access, in.pairs.size()),
             amr::plan_for(region, in.n, in.ld, in.pairs))}
    , f_{detail::in_flight(plan_, in.ld.patches.size())}
{
    // before the plan's per copy state is reset: another Copy may be on the same plan
    if (detail::copy_in_flight)
        throw std::runtime_error("damn::mpi::Copy: another copy is in flight");

    // on the device or not, from the resources' sides (a host and device mix throws here); the
    //  table, the resources' addresses, made by finish(), after the work (a plan's first use)
#if DAMN_HAVE_GPU
    if constexpr (region != amr::Region::Leaving)
        on_device_ = plan_.device ? amr::detail::device_table(plan_, access_, ld_).usable
                                  : amr::detail::plan_sides(plan_, access_, ld_).device > 0;
#endif
#if DAMN_HAVE_GPU && DAMN_HAVE_THRUST
    if constexpr (region == amr::Region::Leaving)
        on_device_ = plan_.device ? amr::detail::item_table(plan_, access_, ld_).usable
                                  : amr::detail::item_plan_sides(plan_, access_, ld_).device > 0;
#endif

#if DAMN_HAVE_GPU
    if (on_device_ and (!f_.ranks.empty() or !plan_.from.empty()))
        detail::check_device_aware(); // before the lane: nothing exchanged
#endif
    f_.waiting = f_.feeders;
    f_.sent.assign(f_.ranks.size(), 0);
    f_.done.assign(ld_.patches.size(), 0);
    f_.received.assign(plan_.from.size(), 0);
    f_.sends.assign(f_.ranks.size(), comm::Request{});
    if (moves())
    {
        f_.need = f_.needs;
        amr::detail::local_sources(plan_); // received ones' set as they come
    }
    // last: a constructor that throws leaves none in flight, nothing on the channel
    ch_                    = &outbox_.open(comm_, f_.ranks.size());
    detail::copy_in_flight = true;
}

template<typename DAO>
Copy<DAO>::Impl::~Impl()
{
    wait_moves(); // none still writing the level
    if (!finished_ and !comm::finalized())
        abandon();
    detail::copy_in_flight = false;
}

template<typename DAO>
void Copy<DAO>::Impl::done(std::size_t const i)
{
    if (on_device_ or i >= f_.done.size() or f_.done[i])
        return;
    mark_done(i);
    for (auto k = f_.feeds_at[i]; k < f_.feeds_at[i + 1]; ++k)
        if (--f_.waiting[f_.feeds[k]] == 0)
            send(f_.feeds[k]);
}

template<typename DAO>
void Copy<DAO>::Impl::simulate_latency(std::function<double(int, std::size_t)> latency)
{
    latency_ = std::move(latency);
    f_.due.assign(plan_.from.size(), std::nullopt);
    f_.probed.assign(plan_.from.size(), 0);
}

template<typename DAO>
void Copy<DAO>::Impl::poll()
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
            if (comm::probe(peer, copy_tag, /*wait=*/false, comm_))
                receive(j);
            continue;
        }
        if (!f_.due[j])
            if (auto const bytes = comm::probe(peer, copy_tag, /*wait=*/false, comm_))
            {
                f_.probed[j] = *bytes;
                f_.due[j]    = due_of(j);
            }
        if (f_.due[j] and Clock::now() >= *f_.due[j])
            receive(j);
    }
}

template<typename DAO>
void Copy<DAO>::Impl::finish()
{
    using namespace amr;
    DAMN_LOG_SCOPE(2, "damn::mpi::copy<" + std::string{name(op_)} + ">");

#if DAMN_HAVE_GPU
    if constexpr (region != Region::Leaving)
        if (on_device_)
        {
            auto& table = amr::detail::device_table(plan_, access_, ld_);
            exchanging_ = true;
            fields_on_device(table);
            exchanging_ = false;
            return counted(table, Outbox::Kind::data);
        }
#endif
#if DAMN_HAVE_GPU && DAMN_HAVE_THRUST
    if constexpr (region == Region::Leaving)
        if (on_device_)
        {
            auto& table = amr::detail::item_table(plan_, access_, ld_);
            exchanging_ = true;
            items_on_device(table);
            exchanging_ = false;
            counted(table, Outbox::Kind::counts);
            return counted(table, Outbox::Kind::data);
        }
#endif

    // 1. send: every message not sent yet packed, then sent (a packing failure sends none)
    {
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::pack_send");
        for (std::size_t p = 0; p < f_.ranks.size(); ++p)
            if (!f_.sent[p])
                pack(p);
        for (std::size_t p = 0; p < f_.ranks.size(); ++p)
            if (!f_.sent[p])
                post(p);
    }

    if constexpr (arrival != Arrival::Append)
    {
        // 2. local moves: each destination's as its sources are final (here, those not done)
        for (std::size_t i = 0; i < f_.done.size(); ++i)
            if (!f_.done[i])
                mark_done(i);

        // 3. receive: each message's pieces moved as their destinations are ready
        for (std::size_t j = 0; j < plan_.from.size(); ++j)
            if (!f_.received[j])
            {
                wait(j);
                receive(j);
            }

        // 4. the moves run elsewhere ended
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::moves");
        wait_moves();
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
                wait(j);
                receive(j);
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

#if DAMN_HAVE_GPU
// the device path: field messages' sizes are the plan's, so receives are posted first
template<typename DAO>
void Copy<DAO>::Impl::fields_on_device(amr::detail::DeviceTable<dim>& table)
{
    if (!table.to.empty() or !table.from.empty())
        detail::check_device_aware();
    auto const value = sizeof(double);

    core::ScratchVector<comm::Request> recvs;
    recvs.resize(table.from.size());
    for (std::size_t k = 0; k < table.from.size(); ++k)
    {
        auto const& peer = table.from[k];
        recvs[k]
            = comm::receive(detail::bytes_of(table.recv.data() + peer.begin, peer.count * value),
                            peer.rank, copy_tag, comm_);
    }

    core::ScratchVector<comm::Request> sends;
    sends.resize(table.to.size());
    {
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::pack_send");
        amr::pack_on_device(table); // done when it returns: the launch waits
        for (std::size_t k = 0; k < table.to.size(); ++k)
        {
            auto const& peer = table.to[k];
            sends[k]
                = comm::send(detail::bytes_of(table.send.data() + peer.begin, peer.count * value),
                             peer.rank, copy_tag, comm_);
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
            throw std::runtime_error("damn::mpi::copy: rank " + std::to_string(table.from[k].rank)
                                     + "'s message does not match this rank's plan");
    }

    {
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::finish");
        amr::finish_on_device<arrival>(plan_, table, ld_);
    }
    DAMN_LOG_SCOPE(2, "damn::mpi::copy::sends"); // until the peers have received them
    comm::wait_all(sends);
}
#endif // DAMN_HAVE_GPU

#if DAMN_HAVE_GPU && DAMN_HAVE_THRUST
// leaving items on the device: per peer a counts message (host, its size the plan's), then
//  its blocks (device), received at the place the counts give
template<typename DAO>
void Copy<DAO>::Impl::items_on_device(amr::detail::ItemTable<dim>& table)
{
    if (!table.to.empty() or !table.from.empty())
        detail::check_device_aware();
    auto const words = sizeof(std::uint64_t);

    core::ScratchVector<comm::Request> counts;
    counts.resize(table.from.size());
    for (std::size_t k = 0; k < table.from.size(); ++k)
    {
        auto& peer = table.from[k];
        counts[k]  = comm::receive(detail::bytes_of(peer.header.data(), peer.header.size() * words),
                                   peer.rank, copy_counts_tag, comm_);
    }

    core::ScratchVector<comm::Request> sends;
    sends.resize(2 * table.to.size());
    {
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::pack_send");
        amr::pack_items_on_device(plan_, access_, ld_, table); // done when it returns
        auto const* const send = reinterpret_cast<std::byte const*>(table.send.data());
        for (std::size_t k = 0; k < table.to.size(); ++k)
        {
            auto const& peer = table.to[k];
            sends[2 * k]
                = comm::send(detail::bytes_of(peer.header.data(), peer.header.size() * words),
                             peer.rank, copy_counts_tag, comm_);
            sends[2 * k + 1] = comm::send(detail::bytes_of(send + peer.begin, peer.bytes),
                                          peer.rank, copy_tag, comm_);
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
        peer.bytes = amr::detail::received_bytes(plan_, table, k);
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
        recvs[k]         = comm::receive(detail::bytes_of(recv + peer.begin, peer.bytes), peer.rank,
                                         copy_tag, comm_);
    }
    {
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::wait"); // for the peers' items
        comm::wait_all(recvs, received);
    }
    for (std::size_t k = 0; k < table.from.size(); ++k)
    {
        if (received[k] != table.from[k].bytes or !amr::place_received(plan_, table, k))
            throw std::runtime_error("damn::mpi::copy: rank " + std::to_string(table.from[k].rank)
                                     + "'s items do not match its counts");
    }

    {
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::finish");
        amr::unpack_items_on_device(plan_, access_, ld_, table);
        amr::detail::appended(plan_, access_, ld_); // local and received items in, each once
    }
    DAMN_LOG_SCOPE(2, "damn::mpi::copy::sends"); // until the peers have received them
    comm::wait_all(sends);
}
#endif // DAMN_HAVE_GPU && DAMN_HAVE_THRUST

// the sends posted parked (room kept by open: no allocation); a peer not sent to, or a
//  message not received, breaks the lane: its next copies would match them
template<typename DAO>
void Copy<DAO>::Impl::abandon() noexcept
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
template<typename DAO>
void Copy<DAO>::Impl::counted(auto const& table, Outbox::Kind const kind)
{
    for (auto const& peer : table.to)
        ch_->posted(peer.rank, kind);
    for (auto const& peer : table.from)
        ch_->received(peer.rank, kind);
}

// peer p's message (done(): its sources final)
template<typename DAO>
void Copy<DAO>::Impl::send(std::size_t const p)
{
    if (f_.sent[p])
        return;
    pack(p);
    post(p);
}

template<typename DAO>
void Copy<DAO>::Impl::pack(std::size_t const p)
{
    auto& buffer = plan_.sent[f_.ranks[p]];
    buffer.clear();
    for (auto k = f_.pieces_at[p]; k < f_.pieces_at[p + 1]; ++k)
    {
        DAMN_LOG_SCOPE(3, "damn::mpi::copy::pack_send::piece"); // one patch overlap
        amr::pack_piece(region, plan_.outgoing[f_.pieces[k]], access_, ld_, buffer);
    }
}

template<typename DAO>
void Copy<DAO>::Impl::post(std::size_t const p)
{
    f_.sends[p] = comm::send(plan_.sent[f_.ranks[p]], f_.ranks[p], copy_tag, comm_);
    f_.sent[p]  = 1;
    ch_->posted(f_.ranks[p]);
    if (moves()) // the patches it read may change now
        for (auto k = f_.fed_by_at[p]; k < f_.fed_by_at[p + 1]; ++k)
            ready(f_.fed_by[k]);
}

// local moves: host fields (items: all at finish)
template<typename DAO>
bool Copy<DAO>::Impl::moves() const
{
    return arrival != amr::Arrival::Append and !on_device_;
}

// patch i's sources final: its local pieces packed (sums, maxes: before its own fold), then
//  it and the destinations it feeds a step nearer their moves
template<typename DAO>
void Copy<DAO>::Impl::mark_done(std::size_t const i)
{
    f_.done[i] = 1;
    if (!moves())
        return;
    if constexpr (arrival == amr::Arrival::Sum or arrival == amr::Arrival::Max)
        for (auto k = f_.out_at[i]; k < f_.out_at[i + 1]; ++k)
            amr::detail::pack_local_piece(plan_, plan_.pieces[f_.out[k]], access_, ld_);
    ready(i);
    for (auto k = f_.out_at[i]; k < f_.out_at[i + 1]; ++k)
        ready(plan_.pieces[f_.out[k]].dst);
}

// one of d's needs met: its moves run when none are left
template<typename DAO>
void Copy<DAO>::Impl::ready(std::size_t const d)
{
    if (--f_.need[d] != 0 or !f_.moving[d])
        return;
    auto& pool = core::ThreadPool::INSTANCE();
    moving_ += pool.siblings() > 0;
    pool.sibling_task([this, d]() noexcept {
        try
        {
            move(d);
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
template<typename DAO>
void Copy<DAO>::Impl::move(std::size_t const d)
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
    if constexpr (arrival == Arrival::Sum)
        for (auto g = f_.groups_at[d]; g < f_.groups_at[d + 1]; ++g)
            amr::detail::fold_group(plan_, g, access_, ld_);
    else if constexpr (arrival == Arrival::Assign)
    {
        for (auto k = f_.into_at[d]; k < f_.into_at[d + 1]; ++k)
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
template<typename DAO>
void Copy<DAO>::Impl::wait_moves() noexcept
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
template<typename DAO>
void Copy<DAO>::Impl::wait(std::size_t const j)
{
    DAMN_LOG_SCOPE(2, "damn::mpi::copy::wait"); // for the peer's message
    if (!latency_)
        return; // receive_message waits
    if (!f_.due[j])
    {
        f_.probed[j] = *comm::probe(plan_.from[j].first, copy_tag, /*wait=*/true, comm_);
        f_.due[j]    = due_of(j);
    }
    std::this_thread::sleep_until(*f_.due[j]);
}

template<typename DAO>
auto Copy<DAO>::Impl::due_of(std::size_t const j) const -> Clock::time_point
{
    auto const s = latency_(plan_.from[j].first, f_.probed[j]);
    return Clock::now()
           + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s));
}

template<typename DAO>
void Copy<DAO>::Impl::receive(std::size_t const j)
{
    auto const peer = plan_.from[j].first;
    DAMN_LOG_SCOPE(2, "damn::mpi::copy::recv"); // the message out of the transport
    comm::receive_message(peer, copy_tag, plan_.received[peer], comm_);
    f_.received[j] = 1;
    ch_->received(peer);
    if (!moves())
        return;

    // each piece's values in the message, in plan order, then their destinations nearer
    auto const& buffer  = plan_.received[peer];
    std::byte const* at = buffer.data();
    for (auto const i : plan_.from[j].second)
    {
        if (at + plan_.pieces[i].bytes > buffer.data() + buffer.size())
            break; // checked below
        plan_.sources[i] = at;
        at += plan_.pieces[i].bytes;
    }
    if (at != buffer.data() + buffer.size())
        throw std::runtime_error("damn::mpi::copy: rank " + std::to_string(peer)
                                 + "'s message does not match this rank's plan");
    for (auto const i : plan_.from[j].second)
        ready(plan_.pieces[i].dst);
}

} // namespace damn::mpi

#endif // DAMN_MPI_COPY_HPP
