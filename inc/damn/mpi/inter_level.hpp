#ifndef DAMN_MPI_INTER_LEVEL_HPP
#define DAMN_MPI_INTER_LEVEL_HPP

// damn::amr::refine and coarsen between patches of any rank, collective: doc/mpi/inter_level.md

#include "damn/core/exec/fan_out.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/scratch.hpp"

#include "damn/amr/copy.hpp"
#include "damn/amr/copy_dao.hpp"
#include "damn/amr/inter_level.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/neighbours.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/exchange.hpp"
#include "damn/comm/mpi/exchange.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace damn::mpi
{
inline constexpr int inter_level_tag = 0xdc; // copy_tag, regrid_tag: each transfer its own

namespace detail
{
    // the plan's per peer buffers sent, into sends (one request per peer)
    inline void send_all(std::map<int, std::vector<std::byte>>& sent, comm::Comm const& comm,
                         core::Scratch<comm::Request>& sends)
    {
        std::size_t at = 0;
        for (auto& [peer, buffer] : sent)
            sends[at++] = comm::send(buffer, peer, inter_level_tag, comm);
    }

    // fn() with sends posted: they are done before it returns or throws (their buffers are the
    //  plan's, reused)
    inline void while_sending(core::Scratch<comm::Request>& sends, auto&& fn)
    {
        try
        {
            fn();
        }
        catch (...)
        {
            comm::wait_all(sends);
            throw;
        }
        comm::wait_all(sends);
    }

    // per peer (the plan's from): its message received
    template<std::size_t dim>
    void receive_messages(amr::LevelPlan<dim>& plan, comm::Comm const& comm)
    {
        DAMN_LOG_SCOPE(2, "damn::mpi::inter_level::wait"); // for the peers' messages
        for (auto const& [peer, _] : plan.from)
            comm::receive_message(peer, inter_level_tag, plan.received[peer], comm);
    }

    // per peer (the plan's from, received): unpack(piece, at) for its pieces in plan order
    template<std::size_t dim>
    void unpack_received(amr::LevelPlan<dim>& plan, auto&& unpack)
    {
        for (auto const& [peer, indices] : plan.from)
        {
            auto& buffer        = plan.received[peer];
            std::byte const* at = buffer.data();
            for (auto const i : indices)
                unpack(plan.pieces[i], at);
            if (at != buffer.data() + buffer.size())
                throw std::runtime_error("damn::mpi::inter_level: rank " + std::to_string(peer)
                                         + "'s message does not match this rank's plan");
        }
    }
} // namespace detail


// access: amr::by_name, or accessors one per pair
template<std::size_t dim, typename Access, typename CoarseLD, typename FineLD>
    requires amr::LevelDataLike<FineLD>
void refine(auto op, amr::LevelRegion const region, amr::LevelMap<dim>& map,
            std::vector<amr::LevelPair> const& pairs, Access const& access, CoarseLD& coarse_ld,
            FineLD& fine_ld, double const alpha = 0, comm::Comm const& comm = comm::world())
{
    using namespace amr;
    DAMN_LOG_SCOPE(2, "damn::mpi::refine");
    if (region == LevelRegion::Coarsened)
        throw std::runtime_error("damn::mpi::refine: not a refine region");
    check_access(access, pairs.size());
    auto& plan = level_plan_for(region, op.stencil, map, pairs, coarse_ld, fine_ld);

    auto const fine_rank = [&](auto const& piece) { return plan.targets[piece.target].fine.rank; };

    // local items on the device where both sides are, first: nothing sent yet
    auto const& on_device
        = amr::detail::refine_items_on_device(plan, access, coarse_ld, fine_ld, op);

    // coarse data to other ranks' fine patches
    for (auto& [_, buffer] : plan.sent)
        buffer.clear();
    for (auto const& piece : plan.pieces)
        if (amr::detail::coarse_is_local(piece) and !amr::detail::fine_is_local(plan, piece))
            pack_coarse_piece(plan, piece, access, coarse_ld, alpha, plan.sent[fine_rank(piece)]);
    core::Scratch<comm::Request> sends{plan.sent.size()}; // until the sends are waited for
    detail::send_all(plan.sent, comm, sends);

    // local, but those done on the device, a task a fine patch; meanwhile the other ranks'
    //  messages received here, unpacked after (their pieces' patches the tasks' too)
    detail::while_sending(sends, [&] {
        auto const& work = amr::detail::fan_out_work(plan);
        core::fan_out(
            work.size(),
            [&](std::size_t const k) {
                amr::detail::refine_local(plan, work[k], on_device, access, coarse_ld, fine_ld, op,
                                          alpha);
            },
            [&] { detail::receive_messages(plan, comm); });
        detail::unpack_received(plan, [&](auto const& piece, auto& at) {
            unpack_coarse_piece(plan, piece, access, fine_ld, op, at);
        });
        core::fan_out(work.size(), [&](std::size_t const k) {
            amr::detail::refined(plan, work[k], access, fine_ld, op);
        });
    });
}

template<std::size_t dim, typename CoarseLD, typename FineLD>
    requires amr::LevelDataLike<FineLD>
void refine(auto op, amr::LevelRegion const region, amr::LevelMap<dim>& map,
            std::vector<amr::LevelPair> const& pairs, CoarseLD& coarse_ld, FineLD& fine_ld,
            double const alpha = 0, comm::Comm const& comm = comm::world())
{
    refine(op, region, map, pairs, amr::by_name, coarse_ld, fine_ld, alpha, comm);
}

template<std::size_t dim, typename Access, typename FineLD, typename CoarseLD>
    requires amr::LevelDataLike<CoarseLD>
void coarsen(auto op, amr::LevelMap<dim>& map, std::vector<amr::LevelPair> const& pairs,
             Access const& access, FineLD& fine_ld, CoarseLD& coarse_ld,
             comm::Comm const& comm = comm::world())
{
    using namespace amr;
    DAMN_LOG_SCOPE(2, "damn::mpi::coarsen");
    check_access(access, pairs.size());
    auto& plan = level_plan_for(LevelRegion::Coarsened, 0, map, pairs, coarse_ld, fine_ld);

    // computed on my fine patches: assigned, or sent to the coarse patch's rank
    for (auto& [_, buffer] : plan.sent)
        buffer.clear();
    for (auto const& piece : plan.pieces) // one per target
    {
        auto const& target = plan.targets[piece.target];
        if (target.fine_local == not_local or amr::detail::coarse_is_local(piece))
            continue; // received below (plan.from), if the coarse patch is mine; local: tasks
        pack_coarsened(plan, target, access, fine_ld, op, plan.sent[piece.coarse.patch.rank]);
    }
    core::Scratch<comm::Request> sends{plan.sent.size()}; // until the sends are waited for
    detail::send_all(plan.sent, comm, sends);

    // the local pieces a task each, meanwhile the other ranks' messages received here, unpacked
    //  after (into the same coarse patches)
    detail::while_sending(sends, [&] {
        std::ignore        = amr::detail::fan_out_work(plan);
        auto const& pieces = plan.local_pieces;
        core::fan_out(
            pieces.size(),
            [&](std::size_t const k) {
                amr::detail::coarsen_local(plan, plan.pieces[pieces[k]], access, fine_ld, coarse_ld,
                                           op);
            },
            [&] { detail::receive_messages(plan, comm); });
        detail::unpack_received(plan, [&](auto const& piece, auto& at) {
            unpack_coarsened(plan, piece, access, coarse_ld, at);
        });
    });
}

template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires amr::LevelDataLike<CoarseLD>
void coarsen(auto op, amr::LevelMap<dim>& map, std::vector<amr::LevelPair> const& pairs,
             FineLD& fine_ld, CoarseLD& coarse_ld, comm::Comm const& comm = comm::world())
{
    coarsen(op, map, pairs, amr::by_name, fine_ld, coarse_ld, comm);
}

} // namespace damn::mpi

#endif // DAMN_MPI_INTER_LEVEL_HPP
