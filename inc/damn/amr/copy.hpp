#ifndef DAMN_AMR_COPY_HPP
#define DAMN_AMR_COPY_HPP

// copies between a level's patches along Neighbours' links: doc/amr/copy.md
// sources are never modified (cleared or overwritten)

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/fan_out.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/scratch.hpp"

#include "damn/amr/box_data.hpp"
#include "damn/amr/cell_item_data.hpp"
#include "damn/amr/cell_items.hpp"
#include "damn/amr/copy_dao.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/amr/topology.hpp"

#include "mkn/kul/dao/fn.hpp"
#include "mkn/kul/limits.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace damn::amr
{
template<std::size_t dim>
struct Patch;

// a copy's name, for scopes
template<Region region, Arrival arrival>
MKN_KUL_FN_SIG_RET constexpr std::string_view name(CopyOp<region, arrival>)
{
    if constexpr (region == Region::Ghosts)
        return "fill_ghosts";
    else if constexpr (region == Region::Leaving)
        return "gather_leaving";
    else if constexpr (arrival == Arrival::Sum)
        return "sum_borders";
    else
        return "max_borders";
}

// on one rank: throws if any piece comes from, or must go to, another rank (damn::mpi::copy)
//  copy(op, n, pairs, ld[, access])
template<typename Op_t, typename Route_t, typename Resources_t>
void copy(CopyDAO<Op_t, Route_t, Resources_t> const& in);
MKN_KUL_DAO_FN(void, copy, CopyDAO)

// the copy's plan: made on first use, kept in the Neighbours; slot: a plan of its own for the
//  same copy (mpi::Copy's lanes). Throws unless one accessor per pair
template<typename Op_t, typename Route_t, typename Resources_t>
Plan<Route_t::dim>& plan_for(CopyDAO<Op_t, Route_t, Resources_t> const& in, std::size_t slot = 0);
MKN_KUL_DAO_FN([[nodiscard]] decltype(auto), plan_for, CopyDAO)

// throws unless access is by name or one accessor per resource pair
template<typename Access>
void check_access(Access const& access, std::size_t pairs);

// a piece's data from its (local) source, appended to out: field values in the box's point
//  order, or the number of items then the items
template<typename Op_t, typename Route_t, typename Resources_t>
void pack_piece(CopyDAO<Op_t, Route_t, Resources_t> const& in, Piece<Route_t::dim> const& piece,
                std::vector<std::byte>& out);

// a piece's data, packed by pack_piece on another rank, into its (local) destination; at moves
//  past it
template<typename Op_t, typename Route_t, typename Resources_t>
void unpack_piece(CopyDAO<Op_t, Route_t, Resources_t> const& in, Piece<Route_t::dim> const& piece,
                  std::byte const*& at);

// device_copy.hpp / device_items.hpp (with mkn.gpu): false (nothing done) for host resources
template<Arrival arrival, typename Resources_t>
bool copy_on_device(Resources_t const& res, Plan<Resources_t::dim>& plan);
template<typename Resources_t>
bool items_on_device(Resources_t const& res, Plan<Resources_t::dim>& plan);

} // namespace damn::amr


// a function of a copy's node takes its CopyDAO (Copy_t), Route or Resources (Resources_t)
namespace damn::amr::detail
{
// fn(resource) of patch_data's name, a CellItemData (items) or a BoxData, else throws
template<std::size_t dim, bool items>
void with_resource_of_kind(auto& patch_data, std::string const& name, auto&& fn);

template<std::size_t dim>
void with_box_data(auto& patch_data, std::string const& name, auto&& fn);

template<std::size_t dim>
void with_cell_item_data(auto& patch_data, std::string const& name, auto&& fn);

template<std::size_t dim>
MKN_KUL_FN_SIG_RET bool contains(core::Box<int, dim> const& outer,
                                 core::Box<int, dim> const& inner);

// a patch pieces go to: local, its LevelData index, else not_local (another rank's)
template<std::size_t dim>
struct Destination
{
    Patch<dim> const& patch;
    std::size_t local;
    std::vector<Link<dim>> const& links;
};

// fn(resource, destination, k) for the destination resource of pair k (items: CellItemData,
//  else BoxData) on each local patch, then on each other rank's patch near mine (with data[0]'s
//  resource). Throws if a local resource's ghost box reaches past the neighbours' reach
template<bool items, typename Copy_t>
void each_destination(Copy_t const& in, auto&& fn);

// the pieces of leaving items (Region::Leaving): CellItemData
template<typename Copy_t>
MKN_KUL_FN_SIG_RET Plan<Copy_t::dim> item_plan(Copy_t const& in);

// the pieces of ghosts or borders: BoxData; local borders through the plan's buffer
template<typename Copy_t>
MKN_KUL_FN_SIG_RET Plan<Copy_t::dim> box_plan(Copy_t const& in);

template<std::size_t dim>
MKN_KUL_FN_SIG_RET bool is_local(Piece<dim> const& piece);

// throws if the plan has pieces to or from another rank
template<std::size_t dim>
void check_local(Plan<dim> const& plan);

template<typename T>
MKN_KUL_FN_SIG_RET T read(std::byte const*& at);

template<typename T>
void write(std::vector<std::byte>& out, T const& v);

// values a C ordered array over a box: copied span by span (a run along the last direction,
//  contiguous), not point by point, in the same point order: the same sums
template<typename R, std::size_t dim>
concept SpanBoxData
    = BoxData<std::remove_cvref_t<R>, dim> and requires(R& r, core::Box<int, dim> const& box) {
          { box_span(r, box).box } -> std::convertible_to<core::Box<int, dim>>;
          requires std::same_as<
              std::remove_cv_t<std::remove_pointer_t<decltype(box_span(r, box).ptr)>>,
              box_data_value_t<std::remove_cvref_t<R>, dim>>;
      };

// the first value of the span starting at p (amr index space) of a resource's box_span
template<std::size_t dim>
MKN_KUL_FN_SIG_RET auto* row(auto const& span, core::Point<int, dim> const& p);

// fn(a piece's source / destination resource), as the resources' access reaches it; one of
//  the other kind (items: CellItemData, else BoxData) throws
template<bool items, typename Resources_t>
void src_of(Resources_t const& res, Piece<Resources_t::dim> const& piece, auto&& fn);
template<bool items, typename Resources_t>
void dst_of(Resources_t const& res, Piece<Resources_t::dim> const& piece, auto&& fn);

// src_of (dst false) or dst_of
template<bool items, bool dst, typename Resources_t>
void resource_of(Resources_t const& res, Piece<Resources_t::dim> const& piece, auto&& fn);

template<typename Resources_t>
void assign(Resources_t const& res, Plan<Resources_t::dim> const& plan);

// one local piece: its source's values into its destination
template<typename Resources_t>
void assign_piece(Resources_t const& res, Piece<Resources_t::dim> const& piece);

// false: host resources, the host path's to do
template<typename Copy_t>
bool on_device(Copy_t const& in, Plan<Copy_t::dim>& plan);

template<typename Resources_t>
void append_items(Resources_t const& res, Plan<Resources_t::dim> const& plan);

// after a copy appended to them: each destination resource once (cell_items::appended);
//  only: those of that local patch alone
template<typename Resources_t>
void appended(Resources_t const& res, Plan<Resources_t::dim> const& plan,
              std::size_t only = not_local);

// sums and maxes: every local source read into the buffer, then (unpack) written
template<typename Resources_t>
void pack_local(Resources_t const& res, Plan<Resources_t::dim>& plan);

// one local piece's source values into the plan's buffer
template<typename Resources_t>
void pack_local_piece(Resources_t const& res, Plan<Resources_t::dim>& plan,
                      Piece<Resources_t::dim> const& piece);

template<typename Copy_t>
void unpack_local(Copy_t const& in, Plan<Copy_t::dim>& plan);

// what follows from a new plan's pieces alone (Plan's from, appended, fold_order, fold_groups)
template<std::size_t dim>
void finish_plan(Plan<dim>& plan);

// plan.sources: where each piece's packed values are (by its index in plan.pieces): local ones
//  in the plan's buffer, other ranks' null (set by damn::mpi::copy)
template<std::size_t dim>
void local_sources(Plan<dim>& plan);

// the same bits on every patch holding a point: contributions added in the lexicographic order
//  of their patch's image, translation invariant: doc/amr/copy.md
template<typename Resources_t>
void fold_sums(Resources_t const& res, Plan<Resources_t::dim> const& plan);

// fold_sums' group g alone: one destination's resource
template<typename Resources_t>
void fold_group(Resources_t const& res, Plan<Resources_t::dim> const& plan, std::size_t g);

} // namespace damn::amr::detail


namespace damn::amr
{
template<typename Op_t, typename Route_t, typename Resources_t>
void copy(CopyDAO<Op_t, Route_t, Resources_t> const& in)
{
    constexpr auto arrival = Op_t::arrival;
    DAMN_LOG_SCOPE(2, "damn::amr::copy<" + std::string{name(in.op)} + ">");
    auto& plan = plan_for(in);
    detail::check_local(plan);
    auto const& res = in.res;

    if constexpr (arrival == Arrival::Assign)
    {
        if (!detail::on_device(in, plan))
            detail::assign(res, plan);
    }
    else if constexpr (arrival == Arrival::Append)
    {
        if (!detail::on_device(in, plan))
            detail::append_items(res, plan);
        detail::appended(res, plan);
    }
    else if (!detail::on_device(in, plan))
    {
        detail::pack_local(res, plan);
        if constexpr (arrival == Arrival::Sum)
        {
            detail::local_sources(plan);
            detail::fold_sums(res, plan);
        }
        else
            detail::unpack_local(in, plan);
    }
}

template<typename Op_t, typename Route_t, typename Resources_t>
Plan<Route_t::dim>& plan_for(CopyDAO<Op_t, Route_t, Resources_t> const& in, std::size_t const slot)
{
    constexpr auto region = Op_t::region;
    auto& n               = in.route.n;
    auto const& pairs     = in.route.pairs;
    auto const& ld        = in.res.ld;
    check_access(in.res.access, pairs.size());
    if (ld.level != n.level or ld.patches != n.local)
        throw std::runtime_error("damn::amr::copy: the neighbours are not the level data's"
                                 " (rebuild them after a regrid)");

    auto found = n.plans.find(std::forward_as_tuple(region, pairs, slot));
    if (found == n.plans.end())
    {
        DAMN_LOG_SCOPE(2, "damn::amr::plan_for"); // once per region and resources
        auto plan = [&]() {
            if constexpr (region == Region::Leaving)
                return detail::item_plan(in);
            else
                return detail::box_plan(in);
        };
        found
            = n.plans
                  .emplace(typename Neighbours<Route_t::dim>::PlanKey{region, pairs, slot}, plan())
                  .first;
        detail::finish_plan(found->second);
    }
    return found->second;
}

template<typename Access>
void check_access(Access const& access, std::size_t const pairs)
{
    if constexpr (!std::is_same_v<Access, ByName>)
        if (std::size(access) != pairs)
            throw std::runtime_error("damn::amr::copy: one accessor per resource pair");
}

template<typename Op_t, typename Route_t, typename Resources_t>
void pack_piece(CopyDAO<Op_t, Route_t, Resources_t> const& in, Piece<Route_t::dim> const& piece,
                std::vector<std::byte>& out)
{
    constexpr auto dim = Route_t::dim;
    if constexpr (Op_t::region == Region::Leaving)
        detail::src_of<true>(in.res, piece, [&](auto const& src) {
            cell_items::pack(src, piece.box, piece.src.shift, out);
        });
    else
        detail::src_of<false>(in.res, piece, [&](auto const& src) {
            using T = box_data_value_t<std::remove_cvref_t<decltype(src)>, dim>;
            if constexpr (detail::SpanBoxData<decltype(src), dim>)
            {
                auto const s = box_span(src, piece.src.patch.box);
                auto at      = out.size();
                out.resize(at + static_cast<std::size_t>(piece.box.size()) * sizeof(T));
                core::for_each_span(piece.box, [&](auto const& p, std::uint32_t const n) {
                    std::memcpy(out.data() + at, detail::row<dim>(s, p - piece.src.shift),
                                n * sizeof(T));
                    at += n * sizeof(T);
                });
            }
            else
            {
                out.reserve(out.size() + piece.bytes);
                core::for_each_point(piece.box, [&](auto const& p) {
                    detail::write(out, T{value(src, piece.src.patch.box, p - piece.src.shift)});
                });
            }
        });
}

template<typename Op_t, typename Route_t, typename Resources_t>
void unpack_piece(CopyDAO<Op_t, Route_t, Resources_t> const& in, Piece<Route_t::dim> const& piece,
                  std::byte const*& at)
{
    constexpr auto dim     = Route_t::dim;
    constexpr auto arrival = Op_t::arrival;
    if constexpr (Op_t::region == Region::Leaving)
        detail::dst_of<true>(in.res, piece,
                             [&](auto& dst) { cell_items::unpack(dst, at, piece.src.shift); });
    else
        detail::dst_of<false>(in.res, piece, [&](auto& dst) {
            using T             = box_data_value_t<std::remove_cvref_t<decltype(dst)>, dim>;
            auto const& dst_box = in.res.ld.patches[piece.dst].box;
            if constexpr (detail::SpanBoxData<decltype(dst), dim>)
            {
                auto const d = box_span(dst, dst_box);
                core::for_each_span(piece.box, [&](auto const& p, std::uint32_t const n) {
                    T* const out = detail::row<dim>(d, p);
                    if constexpr (arrival == Arrival::Assign)
                        std::memcpy(out, at, n * sizeof(T));
                    else
                        for (std::uint32_t i = 0; i < n; ++i)
                        {
                            T v;
                            std::memcpy(&v, at + i * sizeof(T), sizeof(T));
                            if constexpr (arrival == Arrival::Sum)
                                out[i] += v;
                            else
                                out[i] = mkn::kul::max_of(out[i], v);
                        }
                    at += n * sizeof(T);
                });
            }
            else
                core::for_each_point(piece.box, [&](auto const& p) {
                    auto const v = detail::read<T>(at);
                    auto& d      = value(dst, dst_box, p);
                    if constexpr (arrival == Arrival::Sum)
                        d += v;
                    else if constexpr (arrival == Arrival::Max)
                        d = mkn::kul::max_of(d, v);
                    else
                        d = v;
                });
        });
}

} // namespace damn::amr


namespace damn::amr::detail
{
template<std::size_t dim, bool items>
void with_resource_of_kind(auto& patch_data, std::string const& name, auto&& fn)
{
    bool const found = with_resource(patch_data, name, [&](auto& resource) {
        using R = std::decay_t<decltype(resource)>;
        if constexpr (items)
        {
            if constexpr (CellItemData<R, dim>)
                fn(resource);
            else
                throw std::runtime_error("damn::amr::copy: " + name + " is not CellItemData");
        }
        else
        {
            if constexpr (BoxData<R, dim>)
                fn(resource);
            else
                throw std::runtime_error("damn::amr::copy: " + name + " is not BoxData");
        }
    });
    if (!found)
        throw std::runtime_error("damn::amr::copy: no resource " + name);
}

template<std::size_t dim>
void with_box_data(auto& patch_data, std::string const& name, auto&& fn)
{
    with_resource_of_kind<dim, false>(patch_data, name, fn);
}

template<std::size_t dim>
void with_cell_item_data(auto& patch_data, std::string const& name, auto&& fn)
{
    with_resource_of_kind<dim, true>(patch_data, name, fn);
}

template<bool items, typename Resources_t>
void src_of(Resources_t const& res, Piece<Resources_t::dim> const& piece, auto&& fn)
{
    resource_of<items, false>(res, piece, fn);
}

template<bool items, typename Resources_t>
void dst_of(Resources_t const& res, Piece<Resources_t::dim> const& piece, auto&& fn)
{
    resource_of<items, true>(res, piece, fn);
}

template<bool items, bool dst, typename Resources_t>
void resource_of(Resources_t const& res, Piece<Resources_t::dim> const& piece, auto&& fn)
{
    constexpr auto dim = Resources_t::dim;
    auto& patch_data   = res.ld.data[dst ? piece.dst : piece.src.local];
    if constexpr (std::is_same_v<typename Resources_t::Access_t, ByName>)
        with_resource_of_kind<dim, items>(patch_data, dst ? piece.names.dst : piece.names.src, fn);
    else
    {
        auto const& accessor    = res.access[piece.pair];
        decltype(auto) resource = [&]() -> decltype(auto) { // a reference or a handle
            if constexpr (dst)
                return accessor.dst(patch_data);
            else
                return accessor.src(patch_data);
        }();
        using R = std::decay_t<decltype(resource)>;
        // as by name: a resource of the other kind throws
        if constexpr (items ? CellItemData<R, dim> : BoxData<R, dim>)
            fn(resource);
        else
            throw std::runtime_error(std::string{"damn::amr::copy: an accessor's resource is not "}
                                     + (items ? "CellItemData" : "BoxData"));
    }
}

template<std::size_t dim>
bool contains(core::Box<int, dim> const& outer, core::Box<int, dim> const& inner)
{
    auto const overlap = outer * inner;
    return overlap and *overlap == inner;
}

template<bool items, typename Copy_t>
void each_destination(Copy_t const& in, auto&& fn)
{
    constexpr auto dim = Copy_t::dim;
    auto const& n      = in.route.n;
    auto const& pairs  = in.route.pairs;
    auto& ld           = in.res.ld;
    for (std::uint32_t k = 0; k < pairs.size(); ++k)
    {
        auto const& dst_name = pairs[k].dst;
        for (std::size_t d = 0; d < n.local.size(); ++d)
            with_resource_of_kind<dim, items>(ld.data[d], dst_name, [&](auto const& res) {
                auto const& box = n.local[d].box;
                if (!contains(core::grow(box, n.reach), ghost_box(res, box)))
                    throw std::runtime_error("damn::amr::copy: " + dst_name
                                             + " reaches past the neighbours' reach of "
                                             + std::to_string(n.reach));
                fn(res, Destination<dim>{n.local[d], d, n.of[d]}, k);
            });
        if (!n.remote.empty())
            with_resource_of_kind<dim, items>(ld.data[0], dst_name, [&](auto const& res) {
                for (auto const& [dst, links] : n.remote)
                    fn(res, Destination<dim>{dst, not_local, links}, k);
            });
    }
}

// another rank's destinations take a local patch's resource: boxes only depend on the patch box
template<typename Copy_t>
Plan<Copy_t::dim> item_plan(Copy_t const& in)
{
    Plan<Copy_t::dim> plan{Region::Leaving};
    each_destination<true>(in, [&](auto const& res, auto const& dst, std::uint32_t const k) {
        auto& out             = dst.local == not_local ? plan.outgoing : plan.pieces;
        auto const dst_domain = domain_box(res, dst.patch.box);
        for (auto const& link : dst.links)
        {
            if (dst.local == not_local and link.local == not_local)
                continue; // another rank's patch to another rank's: not mine to send
            if (auto const overlap
                = dst_domain * core::shift(ghost_box(res, link.patch.box), link.shift))
                out.push_back(
                    {dst.local, link, in.route.pairs[k], *overlap, 0, 0, dst.patch.rank, k});
        }
    });
    return plan;
}

template<typename Copy_t>
Plan<Copy_t::dim> box_plan(Copy_t const& in)
{
    constexpr auto dim    = Copy_t::dim;
    constexpr auto region = Copy_t::region;
    Plan<dim> plan{region};
    std::size_t buffered = 0; // local borders' buffer

    each_destination<false>(in, [&](auto const& res, auto const& dst, std::uint32_t const k) {
        using T               = box_data_value_t<decltype(res), dim>;
        auto& out             = dst.local == not_local ? plan.outgoing : plan.pieces;
        auto const dst_ghost  = ghost_box(res, dst.patch.box);
        auto const dst_domain = domain_box(res, dst.patch.box);
        // Ghosts: a primal node on a patch border is a domain point of each patch sharing it
        //  (and of its periodic image); the first link covering a ghost point fills it, so one
        //  piece writes it, and every rank plans the same one (links are in level order)
        std::vector<core::Box<int, dim>> covered;

        for (auto const& link : dst.links)
        {
            auto const src_box = region == Region::Ghosts ? domain_box(res, link.patch.box)
                                                          : ghost_box(res, link.patch.box);
            auto const overlap = dst_ghost * core::shift(src_box, link.shift);
            if (!overlap)
                continue;
            bool const mine = dst.local != not_local or link.local != not_local;

            auto const add = [&](auto const& box) {
                auto const bytes = static_cast<std::size_t>(box.size()) * sizeof(T);
                out.push_back(
                    {dst.local, link, in.route.pairs[k], box, 0, bytes, dst.patch.rank, k});
                // local pieces' values through the buffer: sums and maxes always, ghosts in
                //  a copy releasing its sources when done (mpi::Copy)
                if (dst.local != not_local and link.local != not_local)
                {
                    out.back().offset = buffered;
                    buffered += bytes;
                }
            };
            if (region == Region::Ghosts) // never into dst's own domain, nor twice
            {
                if (mine)
                    for (auto const& box : overlap->remove(dst_domain))
                        core::for_each_remaining(box, covered, add);
                covered.push_back(*overlap);
            }
            else if (mine)
                add(*overlap);
        }
    });

    plan.buffer.resize(buffered);
    return plan;
}

template<std::size_t dim>
bool is_local(Piece<dim> const& piece)
{
    return piece.dst != not_local and piece.src.local != not_local;
}

template<std::size_t dim>
void check_local(Plan<dim> const& plan)
{
    auto const throw_for = [](Piece<dim> const& piece) {
        throw std::runtime_error("damn::amr::copy: patch " + std::to_string(piece.src.patch.id)
                                 + " is " + std::string{to_string(piece.src.distance)}
                                 + ", copies between ranks are damn::mpi::copy's");
    };
    for (auto const& piece : plan.pieces)
        if (!is_local(piece))
            throw_for(piece);
    if (!plan.outgoing.empty())
        throw_for(plan.outgoing.front());
}

template<typename T>
T read(std::byte const*& at)
{
    T v;
    std::memcpy(&v, at, sizeof(T));
    at += sizeof(T);
    return v;
}

template<typename T>
void write(std::vector<std::byte>& out, T const& v)
{
    static_assert(std::is_trivially_copyable_v<T>);
    auto const at = out.size();
    out.resize(at + sizeof(T));
    std::memcpy(out.data() + at, &v, sizeof(T));
}

template<std::size_t dim>
auto* row(auto const& span, core::Point<int, dim> const& p)
{
    auto const shape = span.box.shape();
    std::size_t flat = 0;
    for (std::size_t d = 0; d < dim; ++d)
        flat = flat * static_cast<std::size_t>(shape[d])
               + static_cast<std::size_t>(p[d] - span.box.lower[d]);
    return span.ptr + flat;
}

template<typename Resources_t>
void assign(Resources_t const& res, Plan<Resources_t::dim> const& plan)
{
    core::fan_out(plan.by_dst.size(), [&](std::size_t const k) {
        for (auto const i : plan.by_dst[k])
            assign_piece(res, plan.pieces[i]);
    });
}

template<typename Resources_t>
void assign_piece(Resources_t const& res, Piece<Resources_t::dim> const& piece)
{
    constexpr auto dim = Resources_t::dim;
    src_of<false>(res, piece, [&](auto const& src) {
        auto const& dst_box = res.ld.patches[piece.dst].box;
        auto const points   = [&](auto& dst) {
            core::for_each_point(piece.box, [&](auto const& p) {
                value(dst, dst_box, p) = value(src, piece.src.patch.box, p - piece.src.shift);
            });
        };
        // each side's kind tested where its type is known: an expression of src alone under a
        //  test of dst is not dependent once src's lambda is instantiated, and clang looks it
        //  up then
        if constexpr (SpanBoxData<decltype(src), dim>)
        {
            auto const s = box_span(src, piece.src.patch.box);
            dst_of<false>(res, piece, [&](auto& dst) {
                if constexpr (SpanBoxData<decltype(dst), dim>)
                {
                    using T      = box_data_value_t<std::remove_cvref_t<decltype(dst)>, dim>;
                    auto const d = box_span(dst, dst_box);
                    core::for_each_span(piece.box, [&](auto const& p, std::uint32_t const n) {
                        std::memcpy(row<dim>(d, p), row<dim>(s, p - piece.src.shift),
                                    n * sizeof(T));
                    });
                }
                else
                    points(dst);
            });
        }
        else
            dst_of<false>(res, piece, points);
    });
}

template<typename Copy_t>
bool on_device([[maybe_unused]] Copy_t const& in,
               [[maybe_unused]] Plan<Copy_t::dim>& plan) // used with mkn.gpu only
{
    if constexpr (!CompileOptions::WithGpu)
        return false;
    else if constexpr (Copy_t::arrival == Arrival::Append)
        return amr::items_on_device(in.res, plan);
    else
        return amr::copy_on_device<Copy_t::arrival>(in.res, plan);
}

template<typename Resources_t>
void pack_local(Resources_t const& res, Plan<Resources_t::dim>& plan)
{
    // each piece its own bytes of the buffer
    core::fan_out(plan.by_dst.size(), [&](std::size_t const k) {
        for (auto const i : plan.by_dst[k])
            pack_local_piece(res, plan, plan.pieces[i]);
    });
}

template<typename Resources_t>
void pack_local_piece(Resources_t const& res, Plan<Resources_t::dim>& plan,
                      Piece<Resources_t::dim> const& piece)
{
    constexpr auto dim = Resources_t::dim;
    src_of<false>(res, piece, [&](auto const& src) {
        using T  = box_data_value_t<std::remove_cvref_t<decltype(src)>, dim>;
        auto* at = plan.buffer.data() + piece.offset;
        if constexpr (SpanBoxData<decltype(src), dim>)
        {
            auto const s = box_span(src, piece.src.patch.box);
            core::for_each_span(piece.box, [&](auto const& p, std::uint32_t const n) {
                std::memcpy(at, row<dim>(s, p - piece.src.shift), n * sizeof(T));
                at += n * sizeof(T);
            });
        }
        else
            core::for_each_point(piece.box, [&](auto const& p) {
                T const v{value(src, piece.src.patch.box, p - piece.src.shift)};
                std::memcpy(at, &v, sizeof(T));
                at += sizeof(T);
            });
    });
}

template<typename Copy_t>
void unpack_local(Copy_t const& in, Plan<Copy_t::dim>& plan)
{
    core::fan_out(plan.by_dst.size(), [&](std::size_t const k) {
        for (auto const i : plan.by_dst[k])
        {
            std::byte const* at = plan.buffer.data() + plan.pieces[i].offset;
            unpack_piece(in, plan.pieces[i], at);
        }
    });
}

template<std::size_t dim>
void finish_plan(Plan<dim>& plan)
{
    auto const& pieces = plan.pieces;

    {
        std::vector<std::size_t> at; // a destination's by_dst index + 1
        for (std::size_t i = 0; i < pieces.size(); ++i)
        {
            if (!is_local(pieces[i]))
                continue;
            auto const d = pieces[i].dst;
            if (at.size() <= d)
                at.resize(d + 1, 0);
            if (at[d] == 0)
            {
                plan.by_dst.emplace_back();
                at[d] = plan.by_dst.size();
            }
            plan.by_dst[at[d] - 1].push_back(i);
        }
        std::set<std::pair<std::size_t, std::string_view>> dsts;
        for (auto const& p : pieces)
            if (is_local(p))
                dsts.emplace(p.dst, p.names.dst);
        plan.appends_in_order = std::ranges::any_of(pieces, [&](auto const& p) {
            return is_local(p) and p.src.local != p.dst
                   and dsts.contains({p.src.local, p.names.src});
        });
    }

    std::map<int, std::vector<std::size_t>> from;
    for (std::size_t i = 0; i < pieces.size(); ++i)
        if (pieces[i].src.local == not_local)
            from[pieces[i].src.patch.rank].push_back(i);
    plan.from.assign(from.begin(), from.end());

    if (plan.region == Region::Leaving)
        for (std::size_t i = 0; i < pieces.size(); ++i)
            if (std::none_of(plan.appended.begin(), plan.appended.end(), [&](auto const j) {
                    return pieces[j].dst == pieces[i].dst
                           and pieces[j].names.dst == pieces[i].names.dst;
                }))
                plan.appended.push_back(i);

    plan.fold_at.assign(1, 0); // fold_order is by destination first: its groups consecutive
    if (plan.region != Region::Borders)
        return;
    auto const image = [&](std::size_t const i) {
        return core::shift(pieces[i].src.patch.box, pieces[i].src.shift);
    };
    auto& order = plan.fold_order;
    order.resize(pieces.size());
    for (std::size_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::sort(order.begin(), order.end(), [&](auto const i, auto const j) {
        if (pieces[i].dst != pieces[j].dst)
            return pieces[i].dst < pieces[j].dst;
        if (pieces[i].names != pieces[j].names)
            return pieces[i].names < pieces[j].names;
        return core::lexicographic_less(image(i), image(j));
    });
    for (std::size_t begin = 0; begin < order.size();)
    {
        auto& group = plan.fold_groups.emplace_back();
        group.begin = begin;
        group.end   = begin + 1;
        while (group.end < order.size() and pieces[order[group.end]].dst == pieces[order[begin]].dst
               and pieces[order[group.end]].names == pieces[order[begin]].names)
            ++group.end;
        for (auto k = group.begin; k < group.end; ++k) // each point once: what earlier pieces miss
        {
            // by index: covered grows as parts are found, only those before them cut
            core::for_each_remaining(
                pieces[order[k]].box, std::views::iota(std::size_t{0}, group.covered.size()),
                [&](auto const& part) {
                    group.covered.push_back(part);
                    group.points += static_cast<std::size_t>(part.size());
                },
                [&](std::size_t const i) { return group.covered[i]; });
        }
        begin = group.end;
    }
    for (std::size_t g = 0; g < plan.fold_groups.size(); ++g)
        if (g == 0
            or pieces[order[plan.fold_groups[g].begin]].dst
                   != pieces[order[plan.fold_groups[g - 1].begin]].dst)
            plan.fold_at.push_back(g + 1);
        else
            plan.fold_at.back() = g + 1;
}

template<std::size_t dim>
void local_sources(Plan<dim>& plan)
{
    plan.sources.assign(plan.pieces.size(), nullptr);
    for (std::size_t i = 0; i < plan.pieces.size(); ++i)
        if (is_local(plan.pieces[i]))
            plan.sources[i] = plan.buffer.data() + plan.pieces[i].offset;
}

template<typename Resources_t>
void fold_sums(Resources_t const& res, Plan<Resources_t::dim> const& plan)
{
    core::fan_out(plan.fold_at.size() - 1, [&](std::size_t const k) {
        for (auto g = plan.fold_at[k]; g < plan.fold_at[k + 1]; ++g)
            fold_group(res, plan, g);
    });
}

template<typename Resources_t>
void fold_group(Resources_t const& res, Plan<Resources_t::dim> const& plan, std::size_t const g)
{
    constexpr auto dim = Resources_t::dim;
    auto const& pieces = plan.pieces;
    auto const& order  = plan.fold_order;
    auto const image   = [&](std::size_t const i) {
        return core::shift(pieces[i].src.patch.box, pieces[i].src.shift);
    };

    auto const& group   = plan.fold_groups[g];
    auto const& first   = pieces[order[group.begin]];
    auto const& dst_box = res.ld.patches[first.dst].box;
    dst_of<false>(res, first, [&](auto& dst) {
        using T = box_data_value_t<std::remove_cvref_t<decltype(dst)>, dim>;

        // fn(values, n) span by span, or point by point: the same operations, same order
        auto const each = [&](auto const& box, auto&& fn) {
            if constexpr (SpanBoxData<decltype(dst), dim>)
            {
                auto const d = box_span(dst, dst_box);
                core::for_each_span(
                    box, [&](auto const& p, std::uint32_t const n) { fn(row<dim>(d, p), n); });
            }
            else
                core::for_each_point(
                    box, [&](auto const& p) { fn(&value(dst, dst_box, p), std::uint32_t{1}); });
        };

        // the summed points: the destination's own values kept, then zeroed
        core::Scratch<T> own{group.points};
        std::size_t o = 0;
        for (auto const& box : group.covered)
            each(box, [&](T* const v, std::uint32_t const n) {
                std::copy_n(v, n, own.data() + o);
                std::fill_n(v, n, T{0});
                o += n;
            });
        auto const add_own = [&]() {
            std::size_t at = 0;
            for (auto const& box : group.covered)
                each(box, [&](T* const v, std::uint32_t const n) {
                    for (std::uint32_t j = 0; j < n; ++j)
                        v[j] += own[at + j];
                    at += n;
                });
        };

        // the contributions in image order, the destination's own at its place
        bool own_added = false;
        for (auto k = group.begin; k < group.end; ++k)
        {
            auto const i = order[k];
            if (!own_added and core::lexicographic_less(dst_box, image(i)))
            {
                add_own();
                own_added = true;
            }
            if (!plan.sources[i])
                throw std::runtime_error("damn::amr::copy: a border sum piece not received");
            std::byte const* at = plan.sources[i];
            each(pieces[i].box, [&](T* const v, std::uint32_t const n) {
                for (std::uint32_t j = 0; j < n; ++j)
                    v[j] += read<T>(at);
            });
        }
        if (!own_added)
            add_own();
    });
}

template<typename Resources_t>
void append_items(Resources_t const& res, Plan<Resources_t::dim> const& plan)
{
    auto const into = [&](std::size_t const k) {
        for (auto const i : plan.by_dst[k])
        {
            auto const& piece = plan.pieces[i];
            src_of<true>(res, piece, [&](auto const& src) {
                dst_of<true>(res, piece, [&](auto& dst) {
                    cell_items::append_from(dst, src, piece.box, piece.src.shift);
                });
            });
        }
    };
    if (plan.appends_in_order)
        for (std::size_t k = 0; k < plan.by_dst.size(); ++k)
            into(k);
    else
        core::fan_out(plan.by_dst.size(), into);
}

template<typename Resources_t>
void appended(Resources_t const& res, Plan<Resources_t::dim> const& plan, std::size_t const only)
{
    constexpr auto dim = Resources_t::dim;
    auto& ld           = res.ld;
    auto const mine
        = [&](std::size_t const i) { return only == not_local or plan.pieces[i].dst == only; };
    if constexpr (!std::is_same_v<typename Resources_t::Access_t, ByName>)
    { // one accessor type: its destinations together (cell_items::appended_together)
        using Got = decltype(res.access[0].dst(ld.data[0])); // a reference or a handle
        using D   = std::conditional_t<std::is_lvalue_reference_v<Got>,
                                       std::reference_wrapper<std::remove_reference_t<Got>>,
                                       std::remove_cvref_t<Got>>;
        // as dst_of: a resource of the other kind throws (a cached device plan with no
        //  arrivals reaches here unchecked)
        if constexpr (!CellItemData<std::remove_cvref_t<std::unwrap_reference_t<D>>, dim>)
        {
            if (!plan.appended.empty())
                throw std::runtime_error(
                    "damn::amr::copy: an accessor's resource is not CellItemData");
        }
        else
        {
            std::vector<D> dsts;
            dsts.reserve(plan.appended.size());
            for (auto const i : plan.appended)
                if (mine(i))
                    dsts.push_back(
                        res.access[plan.pieces[i].pair].dst(ld.data[plan.pieces[i].dst]));
            cell_items::appended_together(std::span<D>{dsts});
        }
    }
    else
        for (auto const i : plan.appended)
            if (mine(i))
                dst_of<true>(res, plan.pieces[i], [&](auto& dst) { cell_items::appended(dst); });
}

} // namespace damn::amr::detail

// after the detail functions it uses (src_of, dst_of, is_local)
#include "damn/amr/device_copy.hpp"  // IWYU pragma: export
#include "damn/amr/device_items.hpp" // IWYU pragma: export

#endif // DAMN_AMR_COPY_HPP
