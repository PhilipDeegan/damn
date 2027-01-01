#ifndef DAMN_AMR_INTER_LEVEL_HPP
#define DAMN_AMR_INTER_LEVEL_HPP

// refine and coarsen between two consecutive levels along a LevelMap, the user's operators doing
// the arithmetic: doc/amr/inter_level.md
// sources are never modified; an operator without a call for a resource's kind throws

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/fan_out.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/scratch.hpp"

#include "damn/amr/box_data.hpp"
#include "damn/amr/cell_item_data.hpp"
#include "damn/amr/cell_items.hpp"
#include "damn/amr/copy.hpp"
#include "damn/amr/copy_dao.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/neighbours.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace damn::amr
{
template<std::size_t dim>
struct Patch;

// values on the points of a box, flat in memory order (the last direction fastest), not owned
template<typename T, std::size_t dim>
struct BoxValues
{
    core::Box<int, dim> box{};
    T* data = nullptr;

    // memory order, the last direction contiguous (core::for_each_span's spans): a span of the box
    //  is a run of values, from &(*this)(its start)
    MKN_KUL_FN_SIG_RET std::size_t index(core::Point<int, dim> const& p) const
    {
        std::size_t i = 0;
        for (std::size_t d = 0; d < dim; ++d)
            i = i * static_cast<std::size_t>(box.upper[d] - box.lower[d] + 1)
                + static_cast<std::size_t>(p[d] - box.lower[d]);
        return i;
    }

    MKN_KUL_FN_SIG_RET T& operator()(core::Point<int, dim> const& p) const
    {
        return data[index(p)];
    }
};
} // namespace damn::amr


namespace damn::amr::detail
{
// (1 - alpha) a + alpha b: arithmetic values, or arrays of them element by element
template<typename T>
MKN_KUL_FN_SIG_RET T interpolate(T const& a, T const& b, double alpha);
// doubles: the host's and the device's (device_field_refine.hpp), rounded alike
MKN_KUL_FN_SIG_RET double interpolate(double a, double b, double alpha) DAMN_ALL;
template<typename T, std::size_t N>
MKN_KUL_FN_SIG_RET std::array<T, N> interpolate(std::array<T, N> const& a,
                                                std::array<T, N> const& b, double alpha);

// a pair's side: the coarse resource, the coarse one at the step's end, the fine one
enum class Side : std::uint8_t { coarse, coarse_new, fine };

// fn(pair i's resource of side on data), as access reaches it: false if none (by name)
template<Side side, typename Data, typename Fn>
bool with_side(ByName, Data& data, LevelPair const& pair, std::size_t i, Fn&& fn);
template<Side side, typename Access, typename Data, typename Fn>
    requires(!std::is_same_v<Access, ByName>)
bool with_side(Access const& access, Data& data, LevelPair const& pair, std::size_t i, Fn&& fn);

// items: CellItemData, else BoxData
template<std::size_t dim, bool items, typename CoarseLD, typename FineLD, typename Fn>
void with_any_resource(CoarseLD& coarse_ld, FineLD& fine_ld, std::string const& name, Fn&& fn);

// a level's patch images' boxes for a resource (domain_box, ghost_box), in level order then
//  shift order: computed once a plan pair, not per patch pair
template<std::size_t dim>
struct ImageBoxes
{
    std::vector<core::Box<int, dim>> domain{}, ghost{};
};
template<std::size_t dim>
MKN_KUL_FN_SIG_RET ImageBoxes<dim> image_boxes(std::vector<Patch<dim>> const& patches,
                                               std::vector<core::Point<int, dim>> const& shifts,
                                               auto const& res);
template<std::size_t dim>
MKN_KUL_FN_SIG_RET std::vector<core::Box<int, dim>>
fine_boxes(LevelRegion region, Patch<dim> const& f, auto const& res, ImageBoxes<dim> const& fines);

// refine: coarse points past the coarse level's domains, from coarse patches' ghosts
template<std::size_t dim>
MKN_KUL_FN_SIG_RET std::vector<std::pair<Link<dim>, core::Box<int, dim>>>
coarse_ghost_sources(LevelMap<dim> const& map, Patch<dim> const& f,
                     core::Box<int, dim> const& coarse_box, std::vector<Link<dim>> const& links,
                     ImageBoxes<dim> const& coarses);

template<std::size_t dim>
MKN_KUL_FN_SIG_RET std::size_t aligned(std::size_t bytes);

template<std::size_t dim, typename CoarseLD, typename FineLD>
MKN_KUL_FN_SIG_RET std::unique_ptr<LevelPlan<dim>>
level_plan(LevelRegion region, int stencil, LevelMap<dim> const& map, CoarseLD& coarse_ld,
           FineLD& fine_ld, std::vector<LevelPair> const& pairs);

template<std::size_t dim>
MKN_KUL_FN_SIG_RET bool coarse_is_local(LevelPiece<dim> const& piece);

template<std::size_t dim>
MKN_KUL_FN_SIG_RET bool fine_is_local(LevelPlan<dim> const& plan, LevelPiece<dim> const& piece);

template<std::size_t dim>
void check_local(LevelPlan<dim> const& plan);

// plan.from: refine, my fine targets' pieces of other ranks' coarse patches; coarsen, my
//  coarse patches' pieces of other ranks' fine patches
template<std::size_t dim>
void plan_from(LevelPlan<dim>& plan);

// refine: the plan's item pieces done on the device (device_refine.hpp, GPU builds; none
//  otherwise), per plan piece whether it was
template<std::size_t dim, typename Access, typename CoarseLD, typename FineLD, typename Op>
std::vector<bool> const& refine_items_on_device(LevelPlan<dim>& plan, Access const& access,
                                                CoarseLD& coarse_ld, FineLD& fine_ld, Op& op);

// refine: the whole plan's fields done on the device (device_field_refine.hpp, GPU builds),
//  false (nothing done) if it cannot take them all
template<std::size_t dim, typename Op, typename Access, typename CoarseLD, typename FineLD>
bool refine_fields_on_device(Op& op, LevelPlan<dim>& plan, Access const& access,
                             CoarseLD& coarse_ld, FineLD& fine_ld, double alpha);
// the plan's fanned out work (LevelPlan::by_fine, by_coarse), built on first use
template<std::size_t dim>
std::vector<typename LevelPlan<dim>::FineWork> const& fan_out_work(LevelPlan<dim>& plan);
// coarsen's local pieces (indices in plan.pieces, plan order) grouped: a coarse patch's
//  resource's pieces whose points meet in one group (connected: a writes a point b writes, b one
//  c writes), groups by their first piece. A resource is a pair's coarse name: accessors must
//  not give two names the same storage (doc/amr/inter_level.md)
template<std::size_t dim>
std::vector<std::vector<std::size_t>> coarsened_groups(LevelPlan<dim> const& plan,
                                                       std::vector<std::size_t> const& local);
// a calling thread's bytes of a local piece, kept
MKN_KUL_FN_SIG_RET std::vector<std::byte>& piece_bytes();
// refine, a fine patch's: its targets' scratch cleared, then its local pieces but those on
//  the device
template<std::size_t dim, typename Access, typename CoarseLD, typename FineLD>
void refine_local(LevelPlan<dim>& plan, typename LevelPlan<dim>::FineWork const& work,
                  std::vector<bool> const& on_device, Access const& access, CoarseLD& coarse_ld,
                  FineLD& fine_ld, auto& op, double alpha);
// refine, a fine patch's after every piece: its item targets settled, its fields refined
template<std::size_t dim, typename Access, typename FineLD>
void refined(LevelPlan<dim>& plan, typename LevelPlan<dim>::FineWork const& work,
             Access const& access, FineLD& fine_ld, auto& op);
// coarsen: a piece with both sides here
template<std::size_t dim, typename Access, typename FineLD, typename CoarseLD>
void coarsen_local(LevelPlan<dim> const& plan, LevelPiece<dim> const& piece, Access const& access,
                   FineLD& fine_ld, CoarseLD& coarse_ld, auto& op);
} // namespace damn::amr::detail


namespace damn::amr
{
// made on first use, kept in the LevelMap
template<std::size_t dim, typename CoarseLD, typename FineLD>
LevelPlan<dim>& level_plan_for(LevelRegion const region, int const stencil, LevelMap<dim>& map,
                               std::vector<LevelPair> const& pairs, CoarseLD& coarse_ld,
                               FineLD& fine_ld)
{
    if (coarse_ld.level != map.coarse or coarse_ld.patches != map.local_coarse
        or fine_ld.level != map.fine or fine_ld.patches != map.local_fine)
        throw std::runtime_error("damn::amr::inter_level: the level map is not the level data's"
                                 " (rebuild it after a regrid)");

    auto found = map.plans.find(std::forward_as_tuple(region, pairs, stencil));
    if (found == map.plans.end())
    {
        DAMN_LOG_SCOPE(2, "damn::amr::level_plan_for"); // once per region and resources
        found = map.plans
                    .emplace(typename LevelMap<dim>::PlanKey{region, pairs, stencil},
                             detail::level_plan(region, stencil, map, coarse_ld, fine_ld, pairs))
                    .first;
    }
    return *found->second;
}


// ---------------------------------------------------------------- pieces as bytes

// refine: values in the box's point order, or the number of items then the items
template<std::size_t dim, typename Access, typename CoarseLD>
void pack_coarse_piece(LevelPlan<dim> const& plan, LevelPiece<dim> const& piece,
                       Access const& access, CoarseLD& coarse_ld, double const alpha,
                       std::vector<std::byte>& out)
{
    using detail::Side;
    auto const pi     = plan.targets[piece.target].pair;
    auto const& pair  = plan.pairs[pi];
    auto& coarse_data = coarse_ld.data[piece.coarse.local];
    auto const& cbox  = piece.coarse.patch.box;
    auto const shift  = piece.coarse.shift;

    bool found = detail::with_side<Side::coarse>(
        access, coarse_data, pair, pi, [&](auto const& src) {
            using R = std::decay_t<decltype(src)>;
            if constexpr (CellItemData<R, dim>)
            {
                DAMN_LOG_SCOPE(3, "damn::amr::refine::pack::items");
                cell_items::pack(src, piece.box, shift, out);
            }
            else if constexpr (detail::SpanBoxData<R const, dim>)
            {
                // a row (along the last direction) at a time, in the per point order
                using T       = box_data_value_t<R, dim>;
                auto const sp = box_span(src, cbox);
                auto at       = out.size();
                out.resize(at + static_cast<std::size_t>(piece.box.size()) * sizeof(T));
                auto const rows = [&](auto&& row_fn) {
                    core::for_each_span(piece.box, [&](auto const& p, std::uint32_t const n) {
                        row_fn(p - shift, n, reinterpret_cast<T*>(out.data() + at));
                        at += n * sizeof(T);
                    });
                };
                if (pair.coarse_new.empty() or alpha == 0)
                    return rows([&](auto const& p, std::uint32_t const n, T* to) {
                        std::memcpy(to, detail::row<dim>(sp, p), n * sizeof(T));
                    });
                // at alpha 1 coarse_new only: coarse may not be set yet (0 * NaN is NaN)
                bool const found_new = detail::with_side<Side::coarse_new>(
                    access, coarse_data, pair, pi, [&](auto& nsrc) {
                        if constexpr (std::is_same_v<std::decay_t<decltype(nsrc)>, R>)
                        {
                            auto const nsp = box_span(nsrc, cbox);
                            if (alpha == 1)
                                return rows([&](auto const& p, std::uint32_t const n, T* to) {
                                    std::memcpy(to, detail::row<dim>(nsp, p), n * sizeof(T));
                                });
                            rows([&](auto const& p, std::uint32_t const n, T* to) {
                                auto const* a = detail::row<dim>(sp, p);
                                auto const* b = detail::row<dim>(nsp, p);
                                for (std::uint32_t k = 0; k < n; ++k)
                                {
                                    T const v = detail::interpolate(T{a[k]}, T{b[k]}, alpha);
                                    std::memcpy(to + k, &v, sizeof(T));
                                }
                            });
                        }
                        else
                            throw std::runtime_error("damn::amr::refine: " + pair.coarse_new
                                                     + " is not of " + pair.coarse + "'s kind");
                    });
                if (!found_new)
                    throw std::runtime_error("damn::amr::refine: no resource " + pair.coarse_new);
            }
            else if constexpr (BoxData<R, dim>)
            {
                DAMN_LOG_SCOPE(3, "damn::amr::refine::pack::values");
                using T = box_data_value_t<R, dim>;
                out.reserve(out.size() + piece.bytes);
                if (pair.coarse_new.empty() or alpha == 0)
                {
                    core::for_each_point(piece.box, [&](auto const& p) {
                        detail::write(out, T{value(src, cbox, p - shift)});
                    });
                    return;
                }
                // at alpha 1 coarse_new only: coarse may not be set yet (0 * NaN is NaN)
                bool const found_new = detail::with_side<Side::coarse_new>(
                    access, coarse_data, pair, pi, [&](auto& nsrc) {
                        if constexpr (std::is_same_v<std::decay_t<decltype(nsrc)>, R>)
                        {
                            if (alpha == 1)
                                core::for_each_point(piece.box, [&](auto const& p) {
                                    detail::write(out, T{value(nsrc, cbox, p - shift)});
                                });
                            else
                                core::for_each_point(piece.box, [&](auto const& p) {
                                    detail::write(out, detail::interpolate(
                                                           T{value(src, cbox, p - shift)},
                                                           T{value(nsrc, cbox, p - shift)}, alpha));
                                });
                        }
                        else
                            throw std::runtime_error("damn::amr::refine: " + pair.coarse_new
                                                     + " is not of " + pair.coarse + "'s kind");
                    });
                if (!found_new)
                    throw std::runtime_error("damn::amr::refine: no resource " + pair.coarse_new);
            }
            else
                throw std::runtime_error("damn::amr::refine: " + pair.coarse
                                         + " is neither BoxData nor CellItemData");
        });
    if (!found)
        throw std::runtime_error("damn::amr::refine: no resource " + pair.coarse);
}

// refine: field values into the plan's scratch, items to op; at moves past it
template<std::size_t dim, typename Access, typename FineLD>
void unpack_coarse_piece(LevelPlan<dim>& plan, LevelPiece<dim> const& piece, Access const& access,
                         FineLD& fine_ld, auto& op, std::byte const*& at)
{
    auto const& target = plan.targets[piece.target];
    auto const& pair   = plan.pairs[target.pair];
    auto& fine_data    = fine_ld.data[target.fine_local];

    bool found = detail::with_side<detail::Side::fine>(
        access, fine_data, pair, target.pair, [&](auto& dst) {
            using R = std::decay_t<decltype(dst)>;
            if constexpr (CellItemData<R, dim>)
            {
                using Item = typename R::value_type;
                core::ScratchVector<Item> items; // the coarse items
                cell_items::read(dst, at, items);
                if constexpr (std::invocable<decltype(op)&, R&, core::Box<int, dim> const&,
                                             core::Box<int, dim> const&, std::span<Item const>,
                                             core::Point<int, dim> const&>)
                {
                    DAMN_LOG_SCOPE(3, "damn::amr::refine::split");
                    op(dst, target.fine.box, target.box,
                       std::span<Item const>{items.data(), items.size()}, piece.coarse.shift);
                }
                else
                    throw std::runtime_error("damn::amr::refine: the operator does not refine "
                                             + pair.fine);
            }
            else if constexpr (BoxData<R, dim>)
            {
                using T = box_data_value_t<R, dim>;
                BoxValues<T, dim> coarse{
                    target.coarse_box,
                    reinterpret_cast<T*>(reinterpret_cast<std::byte*>(plan.scratch.data())
                                         + target.offset)};
                core::for_each_point(piece.box,
                                     [&](auto const& p) { coarse(p) = detail::read<T>(at); });
            }
        });
    if (!found)
        throw std::runtime_error("damn::amr::refine: no resource " + pair.fine);
}

// refine: local field targets' coarse values NaN (or value initialized), so fine points
// without coarse data under them (past a non periodic edge) are never stale
template<std::size_t dim, typename Access, typename FineLD>
void clear_scratch(LevelPlan<dim>& plan, Access const& access, FineLD& fine_ld)
{
    for (auto const& target : plan.targets)
        if (target.fine_local != not_local)
            clear_scratch(plan, target, access, fine_ld);
}

template<std::size_t dim, typename Access, typename FineLD>
void clear_scratch(LevelPlan<dim>& plan, LevelTarget<dim> const& target, Access const& access,
                   FineLD& fine_ld)
{
    {
        detail::with_side<detail::Side::fine>(
            access, fine_ld.data[target.fine_local], plan.pairs[target.pair], target.pair,
            [&](auto& dst) {
                using R = std::decay_t<decltype(dst)>;
                if constexpr (BoxData<R, dim>)
                {
                    using T = box_data_value_t<R, dim>;
                    T fill{};
                    if constexpr (std::numeric_limits<T>::has_quiet_NaN)
                        fill = std::numeric_limits<T>::quiet_NaN();
                    auto* at = reinterpret_cast<T*>(
                        reinterpret_cast<std::byte*>(plan.scratch.data()) + target.offset);
                    std::fill(at, at + target.coarse_box.size(), fill);
                }
            });
    }
}

// refine: after every piece, each local fine item target once (cell_items::appended): what
// the
//  operator gave it per piece settled together, not per piece
template<std::size_t dim, typename Access, typename FineLD>
void refined_items(LevelPlan<dim> const& plan, Access const& access, FineLD& fine_ld)
{
    for (auto const& target : plan.targets)
        if (target.fine_local != not_local)
            refined_items(plan, target, access, fine_ld);
}

template<std::size_t dim, typename Access, typename FineLD>
void refined_items(LevelPlan<dim> const& plan, LevelTarget<dim> const& target, Access const& access,
                   FineLD& fine_ld)
{
    {
        detail::with_side<detail::Side::fine>(
            access, fine_ld.data[target.fine_local], plan.pairs[target.pair], target.pair,
            [&](auto& dst) { // device item destinations too: their hook, host path or not
                if constexpr (CellItemData<std::decay_t<decltype(dst)>, dim>
                              or requires { items_appended(dst); })
                    cell_items::appended(dst);
            });
    }
}

template<std::size_t dim, typename Access, typename FineLD>
void refine_fields(LevelPlan<dim>& plan, Access const& access, FineLD& fine_ld, auto& op)
{
    for (auto const& target : plan.targets)
        if (target.fine_local != not_local)
            refine_fields(plan, target, access, fine_ld, op);
}

template<std::size_t dim, typename Access, typename FineLD>
void refine_fields(LevelPlan<dim>& plan, LevelTarget<dim> const& target, Access const& access,
                   FineLD& fine_ld, auto& op)
{
    {
        auto const& pair = plan.pairs[target.pair];
        detail::with_side<detail::Side::fine>(
            access, fine_ld.data[target.fine_local], pair, target.pair, [&](auto& dst) {
                using R = std::decay_t<decltype(dst)>;
                if constexpr (BoxData<R, dim>)
                {
                    using T = box_data_value_t<R, dim>;
                    BoxValues<T const, dim> coarse{
                        target.coarse_box,
                        reinterpret_cast<T const*>(
                            reinterpret_cast<std::byte const*>(plan.scratch.data())
                            + target.offset)};
                    if constexpr (std::invocable<decltype(op)&, R&, core::Box<int, dim> const&,
                                                 core::Box<int, dim> const&,
                                                 decltype(coarse) const&>)
                        op(dst, target.fine.box, target.box, coarse);
                    else
                        throw std::runtime_error("damn::amr::refine: the operator does not refine "
                                                 + pair.fine);
                }
            });
    }
}

template<std::size_t dim, typename Access, typename FineLD>
void pack_coarsened(LevelPlan<dim> const& plan, LevelTarget<dim> const& target,
                    Access const& access, FineLD& fine_ld, auto& op, std::vector<std::byte>& out)
{
    auto const& pair = plan.pairs[target.pair];
    bool found       = detail::with_side<detail::Side::fine>(
        access, fine_ld.data[target.fine_local], pair, target.pair, [&](auto const& src) {
            using R = std::decay_t<decltype(src)>;
            if constexpr (BoxData<R, dim>)
            {
                using T       = box_data_value_t<R, dim>;
                auto const at = out.size();
                out.resize(at + target.coarse_box.size() * sizeof(T));
                // value initialized as a vector's, whatever op leaves unwritten
                core::Scratch<T> values{static_cast<std::size_t>(target.coarse_box.size())};
                std::fill_n(values.data(), values.size(), T{});
                if constexpr (std::invocable<decltype(op)&, R const&, core::Box<int, dim> const&,
                                             BoxValues<T, dim> const&>)
                    op(src, target.fine.box, BoxValues<T, dim>{target.coarse_box, values.data()});
                else
                    throw std::runtime_error("damn::amr::coarsen: the operator does not coarsen "
                                             + pair.fine);
                // in the box's point order
                BoxValues<T const, dim> const computed{target.coarse_box, values.data()};
                auto* to = out.data() + at;
                core::for_each_point(target.coarse_box, [&](auto const& p) {
                    std::memcpy(to, &computed(p), sizeof(T));
                    to += sizeof(T);
                });
            }
            else
                throw std::runtime_error("damn::amr::coarsen: " + pair.fine + " is not BoxData");
        });
    if (!found)
        throw std::runtime_error("damn::amr::coarsen: no resource " + pair.fine);
}

template<std::size_t dim, typename Access, typename CoarseLD>
void unpack_coarsened(LevelPlan<dim> const& plan, LevelPiece<dim> const& piece,
                      Access const& access, CoarseLD& coarse_ld, std::byte const*& at)
{
    auto const pi    = plan.targets[piece.target].pair;
    auto const& pair = plan.pairs[pi];
    auto const& cbox = piece.coarse.patch.box;
    bool found       = detail::with_side<detail::Side::coarse>(
        access, coarse_ld.data[piece.coarse.local], pair, pi, [&](auto& dst) {
            using R = std::decay_t<decltype(dst)>;
            if constexpr (BoxData<R, dim>)
            {
                using T = box_data_value_t<R, dim>;
                core::for_each_point(piece.box, [&](auto const& p) {
                    value(dst, cbox, p - piece.coarse.shift) = detail::read<T>(at);
                });
            }
        });
    if (!found)
        throw std::runtime_error("damn::amr::coarsen: no resource " + pair.coarse);
}


// ---------------------------------------------------------------- one rank

// level data: a LevelData (what an access argument is not)
template<typename T>
concept LevelDataLike = requires(T& t) {
    t.data;
    t.patches;
    t.level;
};

template<std::size_t dim, typename Access, typename CoarseLD, typename FineLD>
    requires LevelDataLike<FineLD>
void refine(auto op, LevelRegion const region, LevelMap<dim>& map,
            std::vector<LevelPair> const& pairs, Access const& access, CoarseLD& coarse_ld,
            FineLD& fine_ld, double const alpha = 0)
{
    DAMN_LOG_SCOPE(2, "damn::amr::refine");
    if (region == LevelRegion::Coarsened)
        throw std::runtime_error("damn::amr::refine: not a refine region");
    check_access(access, pairs.size());
    auto& plan = level_plan_for(region, op.stencil, map, pairs, coarse_ld, fine_ld);
    detail::check_local(plan);
    {
        DAMN_LOG_SCOPE(2, "damn::amr::refine::fields::device");
        if (detail::refine_fields_on_device(op, plan, access, coarse_ld, fine_ld, alpha))
            return;
    }
    auto const& on_device = detail::refine_items_on_device(plan, access, coarse_ld, fine_ld, op);
    auto const& work      = detail::fan_out_work(plan);
    core::fan_out(work.size(), [&](std::size_t const k) {
        detail::refine_local(plan, work[k], on_device, access, coarse_ld, fine_ld, op, alpha);
        detail::refined(plan, work[k], access, fine_ld, op);
    });
}

template<std::size_t dim, typename CoarseLD, typename FineLD>
    requires LevelDataLike<FineLD>
void refine(auto op, LevelRegion const region, LevelMap<dim>& map,
            std::vector<LevelPair> const& pairs, CoarseLD& coarse_ld, FineLD& fine_ld,
            double const alpha = 0)
{
    refine(op, region, map, pairs, by_name, coarse_ld, fine_ld, alpha);
}

template<std::size_t dim, typename Access, typename FineLD, typename CoarseLD>
    requires LevelDataLike<CoarseLD>
void coarsen(auto op, LevelMap<dim>& map, std::vector<LevelPair> const& pairs, Access const& access,
             FineLD& fine_ld, CoarseLD& coarse_ld)
{
    DAMN_LOG_SCOPE(2, "damn::amr::coarsen");
    check_access(access, pairs.size());
    auto& plan = level_plan_for(LevelRegion::Coarsened, 0, map, pairs, coarse_ld, fine_ld);
    detail::check_local(plan);

    std::ignore        = detail::fan_out_work(plan); // the local pieces grouped
    auto const& groups = plan.by_coarse;
    core::fan_out(groups.size(), [&](std::size_t const k) {
        for (auto const i : groups[k])
            detail::coarsen_local(plan, plan.pieces[i], access, fine_ld, coarse_ld, op);
    });
}

template<std::size_t dim, typename FineLD, typename CoarseLD>
    requires LevelDataLike<CoarseLD>
void coarsen(auto op, LevelMap<dim>& map, std::vector<LevelPair> const& pairs, FineLD& fine_ld,
             CoarseLD& coarse_ld)
{
    coarsen(op, map, pairs, by_name, fine_ld, coarse_ld);
}
} // namespace damn::amr


// ---------------------------------------------------------------- detail
namespace damn::amr::detail
{
template<std::size_t dim>
std::vector<typename LevelPlan<dim>::FineWork> const& fan_out_work(LevelPlan<dim>& plan)
{
    if (plan.work_built)
        return plan.by_fine;
    std::vector<std::size_t> at; // fine_local -> by_fine index + 1
    for (std::size_t t = 0; t < plan.targets.size(); ++t)
        if (auto const f = plan.targets[t].fine_local; f != not_local)
        {
            if (at.size() <= f)
                at.resize(f + 1, 0);
            if (at[f] == 0)
            {
                plan.by_fine.emplace_back();
                at[f] = plan.by_fine.size();
            }
            plan.by_fine[at[f] - 1].targets.push_back(t);
        }
    std::vector<std::size_t> local; // coarsen's
    for (std::size_t i = 0; i < plan.pieces.size(); ++i)
    {
        auto const& piece = plan.pieces[i];
        if (!coarse_is_local(piece) or !fine_is_local(plan, piece))
            continue;
        if (plan.region == LevelRegion::Coarsened)
            local.push_back(i);
        else
            plan.by_fine[at[plan.targets[piece.target].fine_local] - 1].pieces.push_back(i);
    }
    if (plan.region == LevelRegion::Coarsened)
        plan.by_coarse = coarsened_groups(plan, local);
    plan.work_built = true;
    return plan.by_fine;
}

template<std::size_t dim>
std::vector<std::vector<std::size_t>> coarsened_groups(LevelPlan<dim> const& plan,
                                                       std::vector<std::size_t> const& local)
{
    // the points a piece writes, in its coarse patch's frame
    auto const written = [&](LevelPiece<dim> const& piece) {
        auto box{piece.box};
        box.lower -= piece.coarse.shift;
        box.upper -= piece.coarse.shift;
        return box;
    };
    // a coarse patch's resource: its pieces (positions in local)
    std::map<std::pair<std::size_t, std::string_view>, std::vector<std::size_t>> by_dst;
    for (std::size_t k = 0; k < local.size(); ++k)
    {
        auto const& piece = plan.pieces[local[k]];
        auto const& name  = plan.pairs[plan.targets[piece.target].pair].coarse;
        by_dst[{piece.coarse.local, name}].push_back(k);
    }
    // pieces meeting joined (union find over positions in local, a root its lowest)
    std::vector<std::size_t> root(local.size());
    for (std::size_t k = 0; k < root.size(); ++k)
        root[k] = k;
    auto const find = [&](std::size_t k) {
        while (root[k] != k)
            k = root[k] = root[root[k]];
        return k;
    };
    for (auto const& [dst, ks] : by_dst)
        for (std::size_t a = 0; a < ks.size(); ++a)
            for (std::size_t b = a + 1; b < ks.size(); ++b)
                if (written(plan.pieces[local[ks[a]]]) * written(plan.pieces[local[ks[b]]]))
                {
                    auto const ra = find(ks[a]), rb = find(ks[b]);
                    root[std::max(ra, rb)] = std::min(ra, rb);
                }
    std::vector<std::vector<std::size_t>> groups;
    std::vector<std::size_t> group_of(local.size()); // root -> groups index
    for (std::size_t k = 0; k < local.size(); ++k)
    {
        auto const r = find(k);
        if (r == k)
        {
            group_of[k] = groups.size();
            groups.emplace_back();
        }
        groups[group_of[r]].push_back(local[k]);
    }
    return groups;
}

inline std::vector<std::byte>& piece_bytes()
{
    static thread_local std::vector<std::byte> bytes;
    return bytes;
}

template<std::size_t dim, typename Access, typename CoarseLD, typename FineLD>
void refine_local(LevelPlan<dim>& plan, typename LevelPlan<dim>::FineWork const& work,
                  std::vector<bool> const& on_device, Access const& access, CoarseLD& coarse_ld,
                  FineLD& fine_ld, auto& op, double const alpha)
{
    for (auto const t : work.targets)
        clear_scratch(plan, plan.targets[t], access, fine_ld);
    auto& bytes = piece_bytes();
    for (auto const i : work.pieces)
    {
        if (i < on_device.size() and on_device[i])
            continue;
        bytes.clear();
        pack_coarse_piece(plan, plan.pieces[i], access, coarse_ld, alpha, bytes);
        std::byte const* at = bytes.data();
        unpack_coarse_piece(plan, plan.pieces[i], access, fine_ld, op, at);
    }
}

template<std::size_t dim, typename Access, typename FineLD>
void refined(LevelPlan<dim>& plan, typename LevelPlan<dim>::FineWork const& work,
             Access const& access, FineLD& fine_ld, auto& op)
{
    for (auto const t : work.targets)
        refined_items(plan, plan.targets[t], access, fine_ld);
    for (auto const t : work.targets)
        refine_fields(plan, plan.targets[t], access, fine_ld, op);
}

template<std::size_t dim, typename Access, typename FineLD, typename CoarseLD>
void coarsen_local(LevelPlan<dim> const& plan, LevelPiece<dim> const& piece, Access const& access,
                   FineLD& fine_ld, CoarseLD& coarse_ld, auto& op)
{
    auto& bytes = piece_bytes();
    bytes.clear();
    pack_coarsened(plan, plan.targets[piece.target], access, fine_ld, op, bytes);
    std::byte const* at = bytes.data();
    unpack_coarsened(plan, piece, access, coarse_ld, at);
}

template<Side side>
MKN_KUL_FN_SIG_RET std::string const& side_name(LevelPair const& pair)
    requires(side == Side::coarse)
{
    return pair.coarse;
}
template<Side side>
MKN_KUL_FN_SIG_RET std::string const& side_name(LevelPair const& pair)
    requires(side == Side::coarse_new)
{
    return pair.coarse_new;
}
template<Side side>
MKN_KUL_FN_SIG_RET std::string const& side_name(LevelPair const& pair)
    requires(side == Side::fine)
{
    return pair.fine;
}

template<Side side>
MKN_KUL_FN_SIG_RET decltype(auto) side_of(auto const& accessor, auto& data)
    requires(side == Side::coarse)
{
    return accessor.coarse(data);
}
template<Side side>
MKN_KUL_FN_SIG_RET decltype(auto) side_of(auto const& accessor, auto& data)
    requires(side == Side::coarse_new)
{
    return accessor.coarse_new(data);
}
template<Side side>
MKN_KUL_FN_SIG_RET decltype(auto) side_of(auto const& accessor, auto& data)
    requires(side == Side::fine)
{
    return accessor.fine(data);
}
} // namespace damn::amr::detail


namespace damn::amr
{
template<detail::Side side, typename Data, typename Fn>
bool detail::with_side(ByName, Data& data, LevelPair const& pair, std::size_t, Fn&& fn)
{
    return with_resource(data, side_name<side>(pair), fn);
}

template<detail::Side side, typename Access, typename Data, typename Fn>
    requires(!std::is_same_v<Access, ByName>)
bool detail::with_side(Access const& access, Data& data, LevelPair const&, std::size_t const i,
                       Fn&& fn)
{
    decltype(auto) resource = side_of<side>(access[i], data); // a reference or a handle
    fn(resource);
    return true;
}

template<std::size_t dim, bool items, typename CoarseLD, typename FineLD, typename Fn>
void detail::with_any_resource(CoarseLD& coarse_ld, FineLD& fine_ld, std::string const& name,
                               Fn&& fn)
{
    // a rank without patches of one level still plans the other's sends: the other level's
    //  resources, else a prototype's (two patch data types: the names differ)
    auto const try_in = [&](auto& ld) {
        auto* const any = any_patch_data(ld);
        if (!any)
            return false;
        return with_resource(*any, name, [&](auto const& r) {
            using R = std::decay_t<decltype(r)>;
            if constexpr (items)
            {
                if constexpr (CellItemData<R, dim>)
                    fn(r);
                else
                    throw std::runtime_error("damn::amr::inter_level: " + name
                                             + " is not CellItemData");
            }
            else if constexpr (BoxData<R, dim>)
                fn(r);
            else
                throw std::runtime_error("damn::amr::inter_level: " + name + " is not BoxData");
        });
    };
    // a level with patches first: a prototype's resources may be views of nothing (a tiled
    //  field's untiled temporaries, leased on the patches only)
    auto const with_patches = [&](auto& ld) { return !ld.data.empty() and try_in(ld); };
    if (!with_patches(fine_ld) and !with_patches(coarse_ld) and !try_in(fine_ld)
        and !try_in(coarse_ld))
        throw std::runtime_error("damn::amr::inter_level: no resource " + name);
}

template<std::size_t dim>
detail::ImageBoxes<dim> detail::image_boxes(std::vector<Patch<dim>> const& patches,
                                            std::vector<core::Point<int, dim>> const& shifts,
                                            auto const& res)
{
    ImageBoxes<dim> boxes;
    boxes.domain.reserve(patches.size() * shifts.size());
    boxes.ghost.reserve(patches.size() * shifts.size());
    for (auto const& p : patches)
        for (auto const& s : shifts)
        {
            auto const shifted = core::shift(p.box, s);
            boxes.domain.push_back(domain_box(res, shifted));
            boxes.ghost.push_back(ghost_box(res, shifted));
        }
    return boxes;
}

template<std::size_t dim>
std::vector<core::Box<int, dim>> detail::fine_boxes(LevelRegion const region, Patch<dim> const& f,
                                                    auto const& res, ImageBoxes<dim> const& fines)
{
    if (region == LevelRegion::Interior)
        return {domain_box(res, f.box)};

    // less every fine domain, periodic images included
    std::vector<core::Box<int, dim>> boxes;
    core::for_each_remaining(ghost_box(res, f.box), fines.domain,
                             [&](auto const& piece) { boxes.push_back(piece); });
    return boxes;
}

// the first coarse patch image in level order whose ghosts hold a point: decided from the
// coarse level's geometry, the same on every rank; returned for the images in links only
template<std::size_t dim>
std::vector<std::pair<Link<dim>, core::Box<int, dim>>>
detail::coarse_ghost_sources(LevelMap<dim> const& map, Patch<dim> const& f,
                             core::Box<int, dim> const& coarse_box,
                             std::vector<Link<dim>> const& links, ImageBoxes<dim> const& coarses)
{
    std::vector<core::Box<int, dim>> rest{coarse_box};
    auto const remove = [&](core::Box<int, dim> const& b) {
        std::vector<core::Box<int, dim>> left;
        for (auto const& r : rest)
            for (auto const& piece : r.remove(b))
                left.push_back(piece);
        rest = std::move(left);
    };
    for (auto const& domain : coarses.domain)
        if (!rest.empty() and domain * coarse_box)
            remove(domain);
    if (rest.empty())
        return {};

    std::vector<std::pair<Link<dim>, core::Box<int, dim>>> sources;
    auto const footprint = core::coarsen(core::grow(f.box, map.reach), map.ratio);
    auto const n_shifts  = map.coarse_shifts.size();
    for (std::size_t ci = 0; ci < map.coarse_built_on.size(); ++ci)
        for (std::size_t si = 0; si < n_shifts; ++si)
        {
            auto const& c = map.coarse_built_on[ci];
            auto const& s = map.coarse_shifts[si];
            if (rest.empty() or !(footprint * core::shift(c.box, s)))
                continue;
            auto const& ghosts = coarses.ghost[ci * n_shifts + si];
            std::vector<core::Box<int, dim>> held;
            for (auto const& r : rest)
                if (auto const overlap = r * ghosts)
                    held.push_back(*overlap);
            for (auto const& h : held)
            {
                remove(h);
                for (auto const& link : links)
                    if (link.patch.id == c.id and link.shift == s)
                        sources.emplace_back(link, h);
            }
        }
    return sources; // what is left: past a non periodic edge, NaN from clear_scratch
}

template<std::size_t dim>
std::size_t detail::aligned(std::size_t const bytes)
{
    auto constexpr a = sizeof(std::max_align_t);
    return (bytes + a - 1) / a * a;
}

template<std::size_t dim, typename CoarseLD, typename FineLD>
std::unique_ptr<LevelPlan<dim>>
detail::level_plan(LevelRegion const region, int const stencil, LevelMap<dim> const& map,
                   CoarseLD& coarse_ld, FineLD& fine_ld, std::vector<LevelPair> const& pairs)
{
    auto plan           = std::make_unique<LevelPlan<dim>>();
    plan->region        = region;
    plan->pairs         = pairs;
    std::size_t scratch = 0; // bytes
    if (coarse_ld.data.empty() and fine_ld.data.empty())
        return plan; // nothing of either level here

    // fine patches with a side here, in level order, and their links (all of them for mine,
    //  to my coarse patches for other ranks')
    std::vector<std::pair<Patch<dim>, std::vector<Link<dim>> const*>> fines;
    {
        std::size_t r = 0, l = 0;
        for (auto const& f : map.fine_built_on)
            if (l < map.local_fine.size() and map.local_fine[l] == f)
                fines.emplace_back(f, &map.under[l++]);
            else if (r < map.remote.size() and map.remote[r].first == f)
                fines.emplace_back(f, &map.remote[r++].second);
    }

    // a fine patch's index in the local ones, by id (the last of a repeated id, as a scan
    // had it)
    std::unordered_map<std::uint32_t, std::size_t> local_of;
    for (std::size_t i = 0; i < map.local_fine.size(); ++i)
        local_of[map.local_fine[i].id] = i;

    for (std::size_t pi = 0; pi < pairs.size(); ++pi)
    {
        auto const& pair = pairs[pi];
        bool const items = [&] {
            bool is          = false;
            auto const probe = [&](auto& ld) {
                auto* const any = any_patch_data(ld);
                return any and with_resource(*any, pair.fine, [&](auto const& r) {
                           is = CellItemData<std::decay_t<decltype(r)>, dim>;
                       });
            };
            if (!probe(fine_ld) and !probe(coarse_ld))
                throw std::runtime_error("damn::amr::inter_level: no resource " + pair.fine);
            return is;
        }();
        if (items and region == LevelRegion::Coarsened)
            throw std::runtime_error("damn::amr::coarsen: " + pair.fine + " is not BoxData");

        auto const plan_pair = [&](auto const& fres, auto const& cres) {
            using CR               = std::decay_t<decltype(cres)>;
            std::size_t value_size = 0;
            if constexpr (BoxData<CR, dim>)
                value_size = sizeof(box_data_value_t<CR, dim>);
            // the levels' images' boxes once a pair (their patches' every pair would take
            // them
            //  per pair of patches)
            ImageBoxes<dim> fine_images, coarse_images;
            if (region == LevelRegion::LevelGhosts)
                fine_images = image_boxes(map.fine_built_on, map.fine_shifts, fres);
            if (region != LevelRegion::Coarsened and !items)
                coarse_images = image_boxes(map.coarse_built_on, map.coarse_shifts, cres);

            for (std::size_t fi = 0; fi < fines.size(); ++fi)
            {
                auto const& [f, links]       = fines[fi];
                auto const at                = local_of.find(f.id);
                std::size_t const fine_local = at == local_of.end() ? not_local : at->second;

                // the coarse points reachable from f: what its links cover
                auto const reachable
                    = domain_box(cres, core::coarsen(core::grow(f.box, map.reach), map.ratio));

                if (region == LevelRegion::Coarsened)
                {
                    auto const under = domain_box(cres, core::coarsen(f.box, map.ratio));
                    for (auto const& link : *links)
                        if (auto const box
                            = under * domain_box(cres, core::shift(link.patch.box, link.shift)))
                        {
                            plan->targets.push_back({pi, f, fine_local, {}, *box, 0});
                            plan->pieces.push_back(
                                {plan->targets.size() - 1, link, *box, box->size() * value_size});
                        }
                    continue;
                }

                for (auto const& box : fine_boxes(region, f, fres, fine_images))
                {
                    auto const coarse_box = core::grow(core::coarsen(box, map.ratio), stencil);
                    if (!core::isIn(coarse_box.lower, reachable)
                        or !core::isIn(coarse_box.upper, reachable))
                        throw std::runtime_error(
                            "damn::amr::refine: " + pair.fine
                            + " needs coarse data past the level map's reach of "
                            + std::to_string(map.reach));

                    std::size_t offset = 0;
                    if (!items and fine_local != not_local)
                    {
                        offset = scratch;
                        scratch += aligned<dim>(coarse_box.size() * value_size);
                    }
                    plan->targets.push_back({pi, f, fine_local, box, coarse_box, offset});
                    for (auto const& link : *links)
                    {
                        auto const src = domain_box(cres, core::shift(link.patch.box, link.shift));
                        if (auto const overlap = coarse_box * src)
                            plan->pieces.push_back({plan->targets.size() - 1, link, *overlap,
                                                    overlap->size() * value_size});
                    }
                    if (!items)
                        for (auto const& [link, overlap] :
                             coarse_ghost_sources(map, f, coarse_box, *links, coarse_images))
                            plan->pieces.push_back({plan->targets.size() - 1, link, overlap,
                                                    overlap.size() * value_size});
                }
            }
        };

        if (items)
            with_any_resource<dim, true>(coarse_ld, fine_ld, pair.fine, [&](auto const& fres) {
                with_any_resource<dim, true>(coarse_ld, fine_ld, pair.coarse,
                                             [&](auto const& cres) { plan_pair(fres, cres); });
            });
        else
            with_any_resource<dim, false>(coarse_ld, fine_ld, pair.fine, [&](auto const& fres) {
                with_any_resource<dim, false>(coarse_ld, fine_ld, pair.coarse,
                                              [&](auto const& cres) { plan_pair(fres, cres); });
            });
    }

    plan->scratch.resize(scratch / sizeof(std::max_align_t));
    plan_from(*plan);
    return plan;
}

template<std::size_t dim>
void detail::plan_from(LevelPlan<dim>& plan)
{
    std::map<int, std::vector<std::size_t>> from;
    for (std::size_t i = 0; i < plan.pieces.size(); ++i)
    {
        auto const& piece = plan.pieces[i];
        if (plan.region == LevelRegion::Coarsened)
        {
            if (!fine_is_local(plan, piece) and coarse_is_local(piece))
                from[plan.targets[piece.target].fine.rank].push_back(i);
        }
        else if (fine_is_local(plan, piece) and !coarse_is_local(piece))
            from[piece.coarse.patch.rank].push_back(i);
    }
    plan.from.assign(from.begin(), from.end());
}

template<std::size_t dim>
bool detail::coarse_is_local(LevelPiece<dim> const& piece)
{
    return piece.coarse.local != not_local;
}

template<std::size_t dim>
bool detail::fine_is_local(LevelPlan<dim> const& plan, LevelPiece<dim> const& piece)
{
    return plan.targets[piece.target].fine_local != not_local;
}

template<std::size_t dim>
void detail::check_local(LevelPlan<dim> const& plan)
{
    for (auto const& piece : plan.pieces)
        if (!coarse_is_local(piece) or !fine_is_local(plan, piece))
            throw std::runtime_error("damn::amr::inter_level: patches of other ranks, "
                                     "damn::mpi's refine/coarsen");
}

#if !DAMN_HAVE_MKN_GPU
template<std::size_t dim, typename Access, typename CoarseLD, typename FineLD, typename Op>
std::vector<bool> const& detail::refine_items_on_device(LevelPlan<dim>&, Access const&, CoarseLD&,
                                                        FineLD&, Op&)
{
    static std::vector<bool> const none;
    return none;
}

template<std::size_t dim, typename Op, typename Access, typename CoarseLD, typename FineLD>
bool detail::refine_fields_on_device(Op&, LevelPlan<dim>&, Access const&, CoarseLD&, FineLD&,
                                     double)
{
    return false;
}
#endif

template<typename T>
T detail::interpolate(T const& a, T const& b, double const alpha)
{
    return T((1 - alpha) * a + alpha * b);
}

// alpha b fused with the rounded (1 - alpha) a, explicitly: a compiler contracting the
// plain sum
//  (clang's device code does by default, a host build may not) gives another last bit
inline double detail::interpolate(double const a, double const b, double const alpha) DAMN_ALL
{
    return std::fma(alpha, b, (1 - alpha) * a);
}

template<typename T, std::size_t N>
std::array<T, N> detail::interpolate(std::array<T, N> const& a, std::array<T, N> const& b,
                                     double const alpha)
{
    std::array<T, N> out;
    for (std::size_t i = 0; i < N; ++i)
        out[i] = interpolate(a[i], b[i], alpha);
    return out;
}
} // namespace damn::amr

#include "damn/amr/device_field_refine.hpp" // IWYU pragma: export
#include "damn/amr/device_refine.hpp"       // IWYU pragma: export

#endif // DAMN_AMR_INTER_LEVEL_HPP
