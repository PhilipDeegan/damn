#ifndef DAMN_MPI_COPY_HPP
#define DAMN_MPI_COPY_HPP

// damn::amr copies between patches of any rank, collective: doc/mpi/copy.md
// every source is read (1, 2) before anything is written (3, 4), so sums and maxes use the
// values from before the copy. Device resources take a device path: doc/mpi/copy.md
// damn::mpi::Copy spreads the steps over the level's work: doc/mpi/copy.md#in-flight

#include "damn/core/def.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/scratch.hpp"

#include "damn/amr/copy.hpp"
#include "damn/amr/copy_dao.hpp"
#include "damn/amr/neighbours.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/exchange.hpp"
#include "damn/mpi/copy_dao.hpp"
#include "damn/mpi/outbox.hpp"

#include "mkn/kul/dao/fn.hpp"
#include "mkn/kul/limits.hpp"

#include <algorithm>
#include <array>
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
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace damn::mpi
{
// a copy in flight while the level's work runs: doc/mpi/copy.md#in-flight
// comm calls from one thread (Threads::funneled). The DAO's lane: one Copy in flight per lane, a
//  plan of its own (amr::plan_for's slot) and tags
// DAO: its CopyDAO type, the spec
template<typename DAO>
class Copy
{
public:
    static constexpr auto region  = DAO::region;
    static constexpr auto arrival = DAO::arrival;
    static constexpr auto dim     = DAO::dim;

    explicit Copy(DAO const& in)
        : impl_{in}
    {
    }

    // the DAO's members as plain arguments, in order
    MKN_KUL_DAO_ELISION_BEGIN
    Copy(auto&& first, auto&&... args)
        requires(not std::is_same_v<std::decay_t<decltype(first)>, DAO>
                 and not std::is_same_v<std::decay_t<decltype(first)>, Copy>)
        : Copy(DAO{std::forward<decltype(first)>(first), std::forward<decltype(args)>(args)...})
    {
    }
    MKN_KUL_DAO_ELISION_END

    Copy(Copy const&)            = delete;
    Copy& operator=(Copy const&) = delete;

    // a dispatch order for the work before the copy (ThreadPool::PatchHooks::order)
    MKN_KUL_FN_SIG_RET std::span<std::size_t const> remote_first() const
    {
        return impl_.f_.remote_first;
    }

    // done(i) packs patch i's values for every piece it feeds, then i is the caller's again
    //  (else i is the copy's until finish), and a destination is written by wait (or finish)
    //  alone: host resources, before any done (doc/mpi/copy.md#released)
    void release_at_done() { impl_.release_at_done(); }

    // local patch i's sources are final
    void done(std::size_t const i) { impl_.done(i); }

    // release_at_done: every value local patch d waits for in (wait(d) does not wait)
    MKN_KUL_FN_SIG_RET bool ready(std::size_t const d) const { return impl_.arrived(d); }
    // release_at_done: until ready(d), receiving what d waits for, then d written (once); throws
    //  unless can_wait(d) (it would never be ready)
    void wait(std::size_t const d) { impl_.wait_for(d); }
    // release_at_done: d local and done, and its local sources too
    MKN_KUL_FN_SIG_RET bool can_wait(std::size_t const d) const { return impl_.can_wait(d); }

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

// copy(op, n, pairs, ld[, access[, comm[, lane]]]), or (an amr copy's DAO[, comm[, lane]])
template<typename Copy_t>
void copy(CopyDAO<Copy_t> const& in)
{
    Copy{in}.finish();
}
MKN_KUL_DAO_FN(void, copy, CopyDAO)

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

// device buffers handed over as they are: a transport that does not read them on the device
//  would read them on the host
inline void check_device_aware()
{
    if (!comm::takes_device_buffers())
        throw std::runtime_error("damn::mpi::copy: device resources need a GPU aware MPI");
}

// one damn::mpi::Copy per lane at a time: its messages matched by peer and the lane's tags (#57)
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
    // per plan.from entry: its receive, posted before the work (fields: sizes are the plan's),
    //  so a peer's send completes whatever this rank is doing (a large message waits for its
    //  receive)
    std::vector<comm::Request> recvs{};
    // finish without siblings: destinations ready, moved by the compute pools in chunks
    //  (reserved per patch: the chunks' spans stay valid)
    std::vector<std::size_t> fanned{};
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

    void release_at_done();
    void done(std::size_t i);
    MKN_KUL_FN_SIG_RET bool arrived(std::size_t d) const;
    void wait_for(std::size_t d);
    MKN_KUL_FN_SIG_RET bool can_wait(std::size_t d) const;
    void simulate_latency(std::function<double(int, std::size_t)> latency);
    void poll();
    void finish();
#if DAMN_HAVE_MKN_GPU
    void fields_on_device(amr::detail::DeviceTable<dim>& table);
    void items_on_device(amr::detail::ItemTable<dim>& table);
#endif
    void abandon() noexcept;
    void counted(auto const& table, Outbox::Kind kind);
    void release_done(std::size_t i);
    void write(std::size_t d);
    void send(std::size_t p);
    void pack(std::size_t p);
    void post(std::size_t p);
    MKN_KUL_FN_SIG_RET bool moves() const;
    void mark_done(std::size_t i);
    void ready(std::size_t d);
    void move(std::size_t d);
    void wait_moves() noexcept;
    void fan_out(bool all);
    void wait(std::size_t j);
    MKN_KUL_FN_SIG_RET Clock::time_point due_of(std::size_t j) const;
    void post_receives();
    void receive(std::size_t j, std::optional<std::size_t> got = std::nullopt);

    typename DAO::Copy_t copy_; // op, route, resources
    typename DAO::Copy_t::Resources_t::LevelData_t& ld_ = copy_.res.ld;
    comm::Comm const& comm_;
    std::size_t lane_;
    Outbox& outbox_;
    Outbox::Channel* ch_ = nullptr; // comm's, on outbox_'s lane
    bool finished_       = false;
    bool release_        = false; // release_at_done
    bool exchanging_     = false; // within a device copy's exchange
    bool receiving_      = false; // post_receives: each message by its request, not probed
    bool fanning_        = false; // finish: ready destinations to f_.fanned, not moved here
    std::size_t fanned_  = 0;     // f_.fanned's handed to the pools
    std::size_t chunk_   = 1;     // destinations a pool task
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
    : copy_{in.copy}
    , comm_{in.comm}
    , lane_{static_cast<std::size_t>(in.lane)}
    , outbox_{outbox(in.lane)}
    , plan_{amr::plan_for(copy_, lane_)}
    , f_{detail::in_flight(plan_, ld_.patches.size())}
{
    // before the plan's per copy state is reset: another Copy may be on the same plan
    if (detail::copy_in_flight[lane_])
        throw std::runtime_error("damn::mpi::Copy: another copy is in flight on its lane");

    // on the device or not, from the resources' sides (a host and device mix throws here); the
    //  table, the resources' addresses, made by finish(), after the work (a plan's first use)
    DAMN_WITH_MKN_GPU({
        if constexpr (region != amr::Region::Leaving)
            on_device_ = plan_.device ? amr::detail::device_table(copy_.res, plan_).usable
                                      : amr::detail::plan_sides(copy_.res, plan_).device > 0;
        else
            on_device_ = plan_.device ? amr::detail::item_table(copy_.res, plan_).usable
                                      : amr::detail::item_plan_sides(copy_.res, plan_).device > 0;
    })
    if (on_device_ and (!f_.ranks.empty() or !plan_.from.empty()))
        detail::check_device_aware(); // before the lane: nothing exchanged
    f_.waiting = f_.feeders;
    f_.sent.assign(f_.ranks.size(), 0);
    f_.done.assign(ld_.patches.size(), 0);
    f_.received.assign(plan_.from.size(), 0);
    f_.sends.assign(f_.ranks.size(), comm::Request{});
    for (std::size_t d = 0; d < ld_.patches.size(); ++d)
        f_.written[d].store(0, std::memory_order_relaxed);
    if (moves())
    {
        f_.need = f_.needs;
        amr::detail::local_sources(plan_); // received ones' set as they come
    }
    // last: a constructor that throws leaves none in flight, nothing on the channel
    ch_                           = &outbox_.open(comm_, f_.ranks.size());
    detail::copy_in_flight[lane_] = true;
}

template<typename DAO>
Copy<DAO>::Impl::~Impl()
{
    wait_moves(); // none still writing the level
    if (!finished_ and !comm::finalized())
        abandon();
    detail::copy_in_flight[lane_] = false;
}

template<typename DAO>
void Copy<DAO>::Impl::done(std::size_t const i)
{
    post_receives();
    if (on_device_ or i >= f_.done.size() or f_.done[i])
        return;
    if (release_)
        return release_done(i);
    mark_done(i);
    for (auto k = f_.feeds_at[i]; k < f_.feeds_at[i + 1]; ++k)
        if (--f_.waiting[f_.feeds[k]] == 0)
            send(f_.feeds[k]);
}

template<typename DAO>
void Copy<DAO>::Impl::release_at_done()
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

template<typename DAO>
bool Copy<DAO>::Impl::arrived(std::size_t const d) const
{
    return release_ and d < f_.arrived.size() and f_.arrived[d] != 0;
}

template<typename DAO>
void Copy<DAO>::Impl::wait_for(std::size_t const d)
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
    while (!arrived(d))
    {
        poll();
        if (arrived(d))
            break;
        bool received = false; // a message d waits for, waited for
        for (std::size_t j = 0; j < plan_.from.size() and !received; ++j)
            if (!f_.received[j])
                for (auto const i : plan_.from[j].second)
                    if (plan_.pieces[i].dst == d)
                    {
                        wait(j);
                        receive(j);
                        received = true;
                        break;
                    }
        if (!received)
            throw std::logic_error("damn::mpi::Copy::wait: patch " + std::to_string(d)
                                   + " waits for nothing left to receive");
    }
    write(d);
}

template<typename DAO>
bool Copy<DAO>::Impl::can_wait(std::size_t const d) const
{
    if (!release_ or d >= f_.done.size() or !f_.done[d])
        return false;
    for (auto k = f_.into_at[d]; k < f_.into_at[d + 1]; ++k)
        if (!f_.done[plan_.pieces[f_.into[k]].src.local])
            return false;
    return true;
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
    post_receives();
    for (std::size_t j = 0; j < plan_.from.size(); ++j)
    {
        if (f_.received[j])
            continue;
        if (receiving_)
        {
            if (auto const got = comm::test(f_.recvs[j]))
                receive(j, got);
            continue;
        }
        auto const peer = plan_.from[j].first;
        if (!latency_)
        {
            if (comm::probe(peer, outbox_.tag(), /*wait=*/false, comm_))
                receive(j);
            continue;
        }
        if (!f_.due[j])
            if (auto const bytes = comm::probe(peer, outbox_.tag(), /*wait=*/false, comm_))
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
    DAMN_LOG_SCOPE(2, "damn::mpi::copy<" + std::string{name(copy_.op)} + ">");

    DAMN_WITH_MKN_GPU({
        if constexpr (region != Region::Leaving)
            if (on_device_)
            {
                auto& table = amr::detail::device_table(copy_.res, plan_);
                exchanging_ = true;
                fields_on_device(table);
                exchanging_ = false;
                counted(table, Outbox::Kind::data);
                return;
            }
        if constexpr (region == Region::Leaving)
            if (on_device_)
            {
                auto& table = amr::detail::item_table(copy_.res, plan_);
                exchanging_ = true;
                items_on_device(table);
                exchanging_ = false;
                counted(table, Outbox::Kind::counts);
                counted(table, Outbox::Kind::data);
                return;
            }
    })

    post_receives();
    if (release_) // every patch not done, done (each message sent once full), all received,
    {             //  every destination not written by wait written
        for (std::size_t i = 0; i < f_.done.size(); ++i)
            if (!f_.done[i])
                release_done(i);
        for (std::size_t j = 0; j < plan_.from.size(); ++j)
            if (!f_.received[j])
            {
                wait(j);
                receive(j);
            }
        for (std::size_t d = 0; d < f_.done.size(); ++d)
            write(d);
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::sends");
        comm::wait_all(f_.sends);
        return;
    }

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
        // the patches' work done: with no siblings the compute pools move the destinations, this
        //  thread packs, polls and receives
        auto& pool         = core::ThreadPool::INSTANCE();
        auto const workers = core::ThreadPool::n_pools * core::ThreadPool::threads_per_pool;
        fanning_           = pool.running() and pool.siblings() == 0 and workers > 1;
        if (fanning_)
        {
            f_.fanned.clear();
            f_.fanned.reserve(f_.done.size());
            fanned_ = 0;
            chunk_  = mkn::kul::max_of<std::size_t>(1, f_.done.size() / (4 * workers));
        }

        // 2. local moves: each destination's as its sources are final (here, those not done)
        for (std::size_t i = 0; i < f_.done.size(); ++i)
            if (!f_.done[i])
            {
                mark_done(i);
                if (receiving_) // MPI moves a large message only within its calls
                    poll();
                fan_out(false);
            }
        fan_out(true);

        // 3. receive: each message's pieces moved as their destinations are ready
        for (std::size_t j = 0; j < plan_.from.size(); ++j)
            if (!f_.received[j])
            {
                wait(j);
                receive(j);
                fan_out(true);
            }
        fanning_ = false;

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
            amr::detail::append_items(copy_.res, plan_);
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
                amr::unpack_piece(copy_, plan_.pieces[i], at);
            if (at != buffer.data() + buffer.size())
                throw std::runtime_error("damn::mpi::copy: rank " + std::to_string(peer)
                                         + "'s message does not match this rank's plan");
        }
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::finish");
        amr::detail::appended(copy_.res, plan_);
    }
    DAMN_LOG_SCOPE(2, "damn::mpi::copy::sends"); // until the peers have received them
    comm::wait_all(f_.sends);
}

#if DAMN_HAVE_MKN_GPU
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
                            peer.rank, outbox_.tag(), comm_);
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
                             peer.rank, outbox_.tag(), comm_);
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
                                   peer.rank, outbox_.tag(Outbox::Kind::counts), comm_);
    }

    core::ScratchVector<comm::Request> sends;
    sends.resize(2 * table.to.size());
    {
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::pack_send");
        amr::pack_items_on_device(copy_.res, plan_, table); // done when it returns
        auto const* const send = reinterpret_cast<std::byte const*>(table.send.data());
        for (std::size_t k = 0; k < table.to.size(); ++k)
        {
            auto const& peer = table.to[k];
            sends[2 * k]
                = comm::send(detail::bytes_of(peer.header.data(), peer.header.size() * words),
                             peer.rank, outbox_.tag(Outbox::Kind::counts), comm_);
            sends[2 * k + 1] = comm::send(detail::bytes_of(send + peer.begin, peer.bytes),
                                          peer.rank, outbox_.tag(), comm_);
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
                                         outbox_.tag(), comm_);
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
        amr::unpack_items_on_device(copy_.res, plan_, table);
        amr::detail::appended(copy_.res, plan_); // local and received items in, each once
    }
    DAMN_LOG_SCOPE(2, "damn::mpi::copy::sends"); // until the peers have received them
    comm::wait_all(sends);
}
#endif // DAMN_HAVE_MKN_GPU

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
        if (!f_.received[j])
        {
            if (receiving_ and !comm::cancel(f_.recvs[j])) // its message taken, then dropped
            {
                ch_->received(plan_.from[j].first);
                continue;
            }
            pending = true; // reset() takes it
        }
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

// release_at_done's done(i): i's values packed into each message it feeds, at their places, a
//  message sent once every feeder packed; i's local pieces packed (mark_done), then every read
//  of i done
template<typename DAO>
void Copy<DAO>::Impl::release_done(std::size_t const i)
{
    thread_local std::vector<std::byte> one; // a piece's values, then at their place
    for (auto k = f_.feeds_at[i]; k < f_.feeds_at[i + 1]; ++k)
    {
        auto const p = f_.feeds[k];
        auto& buffer = plan_.sent[f_.ranks[p]];
        for (auto e = f_.pieces_at[p]; e < f_.pieces_at[p + 1]; ++e)
            if (auto const& piece = plan_.outgoing[f_.pieces[e]]; piece.src.local == i)
            {
                if constexpr (arrival == amr::Arrival::Append) // whole at post
                {
                    f_.out_items[e].clear();
                    amr::pack_piece(copy_, piece, f_.out_items[e]);
                    continue;
                }
                one.clear();
                amr::pack_piece(copy_, piece, one);
                if (one.size() != piece.bytes)
                    throw std::runtime_error("damn::mpi::Copy: a piece's values are not its "
                                             "plan's size");
                std::memcpy(buffer.data() + f_.at_in_message[e], one.data(), one.size());
            }
    }
    mark_done(i);
    for (auto k = f_.feeds_at[i]; k < f_.feeds_at[i + 1]; ++k)
    {
        ready(i); // its values in that message
        if (--f_.waiting[f_.feeds[k]] == 0)
            post(f_.feeds[k]);
    }
}

// release_at_done: d's moves, once, here (its values all in)
template<typename DAO>
void Copy<DAO>::Impl::write(std::size_t const d)
{
    if (f_.written[d].load(std::memory_order_relaxed))
        return;
    if (!f_.arrived[d])
        throw std::logic_error("damn::mpi::Copy: a destination written before its values");
    if (f_.moving[d])
        move(d);
    f_.written[d].store(1, std::memory_order_release);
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
        amr::pack_piece(copy_, plan_.outgoing[f_.pieces[k]], buffer);
    }
}

template<typename DAO>
void Copy<DAO>::Impl::post(std::size_t const p)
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
    if (moves() and !release_) // the patches it read may change now (released: at done)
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
    bool const moving = moves() or release_;
    if (moving)
    {
        if constexpr (arrival == amr::Arrival::Append) // released: its local pieces' items
            for (auto k = f_.out_at[i]; k < f_.out_at[i + 1]; ++k)
            {
                f_.local_items[f_.out[k]].clear();
                amr::pack_piece(copy_, plan_.pieces[f_.out[k]], f_.local_items[f_.out[k]]);
            }
        else if (arrival == amr::Arrival::Sum or arrival == amr::Arrival::Max or release_)
            for (auto k = f_.out_at[i]; k < f_.out_at[i + 1]; ++k)
                amr::detail::pack_local_piece(copy_.res, plan_, plan_.pieces[f_.out[k]]);
    }
    f_.done[i] = 1; // its local pieces packed: an accessor's throw above leaves it not done
    if (!moving)
        return;
    ready(i);
    for (auto k = f_.out_at[i]; k < f_.out_at[i + 1]; ++k)
        ready(plan_.pieces[f_.out[k]].dst);
}

// one of d's needs met: its moves run when none are left
template<typename DAO>
void Copy<DAO>::Impl::ready(std::size_t const d)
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
        move(d);
        return f_.written[d].store(1, std::memory_order_release);
    }
    if (fanning_)
        return f_.fanned.push_back(d);
    auto& pool = core::ThreadPool::INSTANCE();
    moving_ += pool.siblings() > 0;
    pool.sibling_task([this, d]() noexcept {
        try
        {
            move(d);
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
template<typename DAO>
void Copy<DAO>::Impl::move(std::size_t const d)
{
    using amr::Arrival;
    auto const& pieces  = plan_.pieces;
    auto const received = [&] {
        for (auto k = f_.remote_at[d]; k < f_.remote_at[d + 1]; ++k)
        {
            std::byte const* at = plan_.sources[f_.remote[k]];
            amr::unpack_piece(copy_, pieces[f_.remote[k]], at);
        }
    };
    if constexpr (arrival == Arrival::Append) // as finish: local, received, then appended
    {
        for (auto k = f_.into_at[d]; k < f_.into_at[d + 1]; ++k)
        {
            std::byte const* at = f_.local_items[f_.into[k]].data();
            amr::unpack_piece(copy_, pieces[f_.into[k]], at);
        }
        received();
        amr::detail::appended(copy_.res, plan_, d);
    }
    else if constexpr (arrival == Arrival::Sum)
        for (auto g = f_.groups_at[d]; g < f_.groups_at[d + 1]; ++g)
            amr::detail::fold_group(copy_.res, plan_, g);
    else if constexpr (arrival == Arrival::Assign)
    {
        for (auto k = f_.into_at[d]; k < f_.into_at[d + 1]; ++k)
            if (release_) // the source's values as they were at its done
            {
                std::byte const* at = plan_.sources[f_.into[k]];
                amr::unpack_piece(copy_, pieces[f_.into[k]], at);
            }
            else
                amr::detail::assign_piece(copy_.res, pieces[f_.into[k]]);
        received();
    }
    else if constexpr (arrival == Arrival::Max)
    {
        received();
        for (auto k = f_.into_at[d]; k < f_.into_at[d + 1]; ++k)
        {
            std::byte const* at = plan_.sources[f_.into[k]];
            amr::unpack_piece(copy_, pieces[f_.into[k]], at);
        }
    }
}

// the moves on sibling threads ended (noexcept: destructors call it)
// the ready destinations not handed out, to the compute pools a chunk a task once a chunk is
//  ready (all: whatever is ready)
template<typename DAO>
void Copy<DAO>::Impl::fan_out(bool const all)
{
    if (!fanning_)
        return;
    while (f_.fanned.size() - fanned_ >= (all ? 1 : chunk_))
    {
        auto const n = mkn::kul::min_of(chunk_, f_.fanned.size() - fanned_);
        std::span<std::size_t const> const ds{f_.fanned.data() + fanned_, n};
        fanned_ += n;
        core::ThreadPool::INSTANCE().async([this, ds]() noexcept {
            try
            {
                for (auto const d : ds)
                {
                    move(d);
                    f_.written[d].store(1, std::memory_order_release);
                }
            }
            catch (...)
            {
                std::scoped_lock lock{move_mutex_};
                if (!move_error_)
                    move_error_ = std::current_exception();
            }
        });
    }
}

template<typename DAO>
void Copy<DAO>::Impl::wait_moves() noexcept
{
    if (fanned_ > 0)
    {
        try
        {
            core::ThreadPool::INSTANCE().sync(); // the moves catch their own errors
        }
        catch (...)
        {
        }
        fanned_ = 0;
    }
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
        f_.probed[j] = *comm::probe(plan_.from[j].first, outbox_.tag(), /*wait=*/true, comm_);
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

// fields (not on the device, no simulated latency): each peer's message received into its
//  buffer, sized from the plan, before this rank's work
template<typename DAO>
void Copy<DAO>::Impl::post_receives()
{
    if constexpr (arrival != amr::Arrival::Append)
    {
        if (receiving_ or on_device_ or latency_)
            return;
        f_.recvs.resize(plan_.from.size());
        // every buffer sized first: nothing throws once a receive is posted (abandon cancels
        //  them only when receiving_)
        for (auto const& [peer, indices] : plan_.from)
        {
            std::size_t bytes = 0;
            for (auto const i : indices)
                bytes += plan_.pieces[i].bytes;
            plan_.received[peer].resize(bytes);
        }
        for (std::size_t j = 0; j < plan_.from.size(); ++j)
        {
            auto const peer = plan_.from[j].first;
            f_.recvs[j]
                = comm::receive(std::span{plan_.received[peer]}, peer, outbox_.tag(), comm_);
        }
        receiving_ = true;
    }
}

// got: the posted receive's bytes, when poll found it done
template<typename DAO>
void Copy<DAO>::Impl::receive(std::size_t const j, std::optional<std::size_t> const got)
{
    auto const peer     = plan_.from[j].first;
    auto const mismatch = [&] {
        return std::runtime_error("damn::mpi::copy: rank " + std::to_string(peer)
                                  + "'s message does not match this rank's plan");
    };
    {
        DAMN_LOG_SCOPE(2, "damn::mpi::copy::recv"); // the message out of the transport
        if (receiving_)
        {
            if ((got ? *got : comm::wait(f_.recvs[j])) != plan_.received[peer].size())
                throw mismatch();
        }
        else
            comm::receive_message(peer, outbox_.tag(), plan_.received[peer], comm_);
    }
    f_.received[j] = 1;
    ch_->received(peer);
    if (!moves() and !release_)
        return;

    // each piece's values in the message, in plan order, then their destinations nearer
    auto const& buffer  = plan_.received[peer];
    std::byte const* at = buffer.data();
    auto const left = [&] { return static_cast<std::size_t>(buffer.data() + buffer.size() - at); };
    for (auto const i : plan_.from[j].second)
    {
        auto bytes = plan_.pieces[i].bytes;
        if constexpr (arrival == amr::Arrival::Append) // released: each piece's bytes first
        {
            std::uint64_t n = 0;
            if (left() < sizeof(n))
                throw mismatch();
            std::memcpy(&n, at, sizeof(n));
            at += sizeof(n);
            bytes = static_cast<std::size_t>(n);
        }
        if (left() < bytes)
            throw mismatch();
        plan_.sources[i] = at;
        at += bytes;
    }
    if (left() != 0) // the whole message checked before any destination is ready
        throw mismatch();
    for (auto const i : plan_.from[j].second)
        ready(plan_.pieces[i].dst);
}

} // namespace damn::mpi

#endif // DAMN_MPI_COPY_HPP
