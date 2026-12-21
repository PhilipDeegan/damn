#ifndef DAMN_AMR_DEVICE_FIELD_REFINE_HPP
#define DAMN_AMR_DEVICE_FIELD_REFINE_HPP

// refine of fields on the device: the coarse values gathered into device scratch by a kernel, the
//  operator handed them there, the host touching no field value: doc/amr/inter_level.md (On the
//  device). Included by inter_level.hpp, after its definitions

#include "damn/core/def/damn_config.hpp"

#if DAMN_HAVE_MKN_GPU

#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/scratch.hpp"

#include "damn/amr/box_data.hpp"
#include "damn/amr/device_copy.hpp"
#include "damn/amr/inter_level.hpp" // IWYU pragma: keep (declares what this defines; detail::Side)
#include "damn/amr/neighbours.hpp"

#include "mkn/kul/limits.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

namespace damn::amr
{
template<std::size_t dim>
struct LevelPlan;

// an operator refining device resource R from coarse values in device memory: per target
//  op.device_target(fine resource, fine patch box, box, coarse values) gives what its points need
//  (plain data), Op::refine_point(that, fine point) sets one on the device
template<typename Op, typename R, std::size_t dim>
concept RefinesFieldOnDevice = requires(Op& op, R& r, core::Box<int, dim> const& box,
                                        BoxValues<double const, dim> const& coarse) {
    { op.device_target(r, box, box, coarse) };
    requires std::is_trivially_copyable_v<decltype(op.device_target(r, box, box, coarse))>;
    requires std::equality_comparable<decltype(op.device_target(r, box, box, coarse))>;
};

namespace detail
{
    // a local piece: its coarse points (fine patch frame, coarse index space) from the coarse
    //  resource (and the one at the step's end, time interpolated pairs) into its target's
    //  coarse values (at, in the scratch)
    template<std::size_t dim>
    struct DeviceFieldPiece
    {
        double const* src     = nullptr;
        double const* src_new = nullptr; // none: the pair is not interpolated in time
        core::Box<int, dim> src_box{}, new_box{};
        std::size_t at = 0; // the target's coarse values in the scratch (doubles)
        core::Box<int, dim> out_box{};
        core::Box<int, dim> box{};
        core::Point<int, dim> shift{};
        std::size_t first = 0; // its first point in its wave's launch
        std::size_t wave  = 0; // after every earlier piece of its target it overlaps

        bool operator==(DeviceFieldPiece const&) const = default;
    };

    // a target's points in a pair's launch
    template<typename Target, std::size_t dim>
    struct DeviceFieldTarget
    {
        Target target;
        core::Box<int, dim> box{}; // the fine points
        std::size_t first = 0;     // its first point in the launch

        bool operator==(DeviceFieldTarget const&) const = default;
    };

    // a pair's targets (of the operator's target type) as last given to the device, and as now
    template<typename Target, std::size_t dim>
    struct DeviceFieldBatch
    {
        std::vector<DeviceFieldTarget<Target, dim>> host, now;
        core::gpu::Vec_t<DeviceFieldTarget<Target, dim>> device;
    };

    // per plan (made on first use, kept in it)
    template<std::size_t dim>
    struct DeviceFieldTable
    {
        bool usable = false; // false: the host path
        // the pieces by wave (plan order within one), and per wave its pieces [begin, end) and
        //  points: overlapping pieces of a target in plan order, the host path's last one wins
        core::gpu::Vec_t<DeviceFieldPiece<dim>> pieces;
        struct Wave
        {
            std::size_t begin, end, points;
        };
        std::vector<Wave> waves;
        std::vector<DeviceFieldPiece<dim>> host, now; // as last given to the device, as now
        // per pair its batch, made by the first operator of its target type
        std::vector<std::shared_ptr<void>> batches;
        std::vector<std::type_info const*> batch_types;
    };

    template<typename R, std::size_t dim>
    bool constexpr device_field_v = DeviceSource<R, dim> and DeviceDestination<R, dim>;

    template<std::size_t dim>
    bool overlap(core::Box<int, dim> const& a, core::Box<int, dim> const& b)
    {
        for (std::size_t d = 0; d < dim; ++d)
            if (a.upper[d] < b.lower[d] or b.upper[d] < a.lower[d])
                return false;
        return true;
    }

    // whether op refines every local target of the plan on the device (a plan is not an
    //  operator's: another may use it)
    template<std::size_t dim, typename Op, typename Access, typename FineLD>
    bool takes_fields_on_device(LevelPlan<dim> const& plan, Access const& access, FineLD& fine_ld)
    {
        bool all = true;
        for (auto const& target : plan.targets)
            if (target.fine_local != not_local)
                with_side<Side::fine>(access, fine_ld.data[target.fine_local],
                                      plan.pairs[target.pair], target.pair, [&](auto& dst) {
                                          using R = std::decay_t<decltype(dst)>;
                                          if constexpr (!RefinesFieldOnDevice<Op, R, dim>)
                                              all = false;
                                      });
        return all;
    }

    // the pieces as the resources are now (their data may move between calls), by wave; false: a
    //  side the device path cannot take (items, host resources, a value not a double, a piece or
    //  target not mine)
    template<std::size_t dim, typename Access, typename CoarseLD, typename FineLD>
    bool device_field_pieces(LevelPlan<dim> const& plan, Access const& access, CoarseLD& coarse_ld,
                             FineLD& fine_ld, double const alpha,
                             std::vector<DeviceFieldPiece<dim>>& out)
    {
        out.clear();
        for (auto const& target : plan.targets)
        {
            bool fine_ok = target.fine_local != not_local;
            if (fine_ok
                and !with_side<Side::fine>(access, fine_ld.data[target.fine_local],
                                           plan.pairs[target.pair], target.pair, [&](auto& dst) {
                                               using R = std::decay_t<decltype(dst)>;
                                               if constexpr (BoxData<R, dim>)
                                                   fine_ok = device_field_v<R, dim>;
                                               else
                                                   fine_ok = false;
                                           }))
                throw std::runtime_error("damn::amr::refine: no resource "
                                         + plan.pairs[target.pair].fine); // as the host path
            if (!fine_ok)
                return false;
        }
        for (auto const& piece : plan.pieces)
        {
            auto const& target = plan.targets[piece.target];
            auto const& pair   = plan.pairs[target.pair];
            if (!coarse_is_local(piece) or target.fine_local == not_local)
                return false;
            DeviceFieldPiece<dim> p{.at      = target.offset / sizeof(double),
                                    .out_box = target.coarse_box,
                                    .box     = piece.box,
                                    .shift   = piece.coarse.shift};
            auto& coarse_data = coarse_ld.data[piece.coarse.local];
            auto const& cbox  = piece.coarse.patch.box;
            bool ok           = false;
            with_side<Side::coarse>(access, coarse_data, pair, target.pair, [&](auto& src) {
                using R = std::decay_t<decltype(src)>;
                if constexpr (DeviceSource<R, dim>)
                {
                    auto const s = box_span(src, cbox);
                    p.src = s.ptr, p.src_box = s.box, ok = true;
                }
            });
            if (ok and alpha != 0 and !pair.coarse_new.empty()) // alpha 0: the host reads no new
            {
                ok = false;
                with_side<Side::coarse_new>(access, coarse_data, pair, target.pair, [&](auto& src) {
                    using R = std::decay_t<decltype(src)>;
                    if constexpr (DeviceSource<R, dim>)
                    {
                        auto const s = box_span(src, cbox);
                        p.src_new = s.ptr, p.new_box = s.box, ok = true;
                    }
                });
            }
            if (!ok)
                return false;
            for (auto const& q : out)
                if (q.at == p.at and overlap(q.box, p.box))
                    p.wave = mkn::kul::max_of(p.wave, q.wave + 1);
            out.push_back(p);
        }
        // by wave, stable: plan order within one; each piece's first point in its wave
        std::stable_sort(out.begin(), out.end(),
                         [](auto const& a, auto const& b) { return a.wave < b.wave; });
        std::size_t at = 0;
        for (std::size_t i = 0; i < out.size(); ++i)
        {
            if (i > 0 and out[i].wave != out[i - 1].wave)
                at = 0;
            out[i].first = at;
            at += out[i].box.size();
        }
        return true;
    }

    // a wave's pieces' points, a thread per point: the coarse value (blended in time as the host
    //  path's interpolate) into its target's coarse values
    template<std::size_t dim>
    void gather_wave(DeviceFieldPiece<dim> const* const pieces, std::size_t const n,
                     std::size_t const points, double* const scratch, double const alpha)
    {
        if (points == 0)
            return;
        kernel::launch(points, [=] DAMN_ALL() {
            auto const i   = kernel::idx();
            auto const& pc = pieces[piece_of(pieces, n, i)];
            auto const p   = point_in(pc.box, i - pc.first);
            core::Point<int, dim> q;
            for (std::size_t d = 0; d < dim; ++d)
                q[d] = p[d] - pc.shift[d];
            double v;
            if (!pc.src_new or alpha == 0)
                v = pc.src[flat_in(pc.src_box, q)];
            else if (alpha == 1)
                v = pc.src_new[flat_in(pc.new_box, q)];
            else
                v = interpolate(pc.src[flat_in(pc.src_box, q)], pc.src_new[flat_in(pc.new_box, q)],
                                alpha);
            scratch[pc.at + flat_in(pc.out_box, p)] = v;
        });
    }

    // pair pi's targets (fine resources R, op's device_target) in one launch over their points
    template<std::size_t dim, typename R, typename Op, typename Access, typename FineLD>
    void refine_pair_batch(Op& op, LevelPlan<dim> const& plan, DeviceFieldTable<dim>& table,
                           std::size_t const pi, Access const& access, FineLD& fine_ld,
                           double const* const scratch)
    {
        using Target
            = decltype(op.device_target(std::declval<R&>(), core::Box<int, dim>{},
                                        core::Box<int, dim>{}, BoxValues<double const, dim>{}));
        using Batch = DeviceFieldBatch<Target, dim>;
        if (table.batch_types[pi] != &typeid(Batch))
        {
            table.batches[pi]     = std::make_shared<Batch>();
            table.batch_types[pi] = &typeid(Batch);
        }
        auto& batch      = *static_cast<Batch*>(table.batches[pi].get());
        auto const& pair = plan.pairs[pi];

        batch.now.clear();
        std::size_t total = 0;
        for (auto const& target : plan.targets)
        {
            if (target.pair != pi)
                continue;
            with_side<Side::fine>(
                access, fine_ld.data[target.fine_local], pair, pi, [&](auto& dst) {
                    if constexpr (std::is_same_v<std::decay_t<decltype(dst)>, R>)
                    {
                        BoxValues<double const, dim> const coarse{
                            target.coarse_box, scratch + target.offset / sizeof(double)};
                        batch.now.push_back(
                            {op.device_target(dst, target.fine.box, target.box, coarse), target.box,
                             total});
                        total += target.box.size();
                    }
                    else
                        throw std::logic_error("damn::amr::refine: a pair's fine resources of two "
                                               "types");
                });
        }
        if (batch.now != batch.host) // the resources' data moved (or the first): given again
        {
            batch.host = batch.now;
            batch.device.assign(batch.host.begin(), batch.host.end());
        }
        if (total == 0)
            return;
        auto const* const items = batch.device.data();
        std::size_t const n     = batch.device.size();
        kernel::launch(total, [=] DAMN_ALL() {
            auto const i  = kernel::idx();
            auto const& b = items[piece_of(items, n, i)];
            Op::refine_point(b.target, point_in(b.box, i - b.first));
        });
    }

    // pair pi's local targets refined by op on the device (the pair's fine resources one type:
    //  its first target's)
    template<std::size_t dim, typename Op, typename Access, typename FineLD>
    void refine_pair_on_device(Op& op, LevelPlan<dim> const& plan, DeviceFieldTable<dim>& table,
                               std::size_t const pi, Access const& access, FineLD& fine_ld,
                               double const* const scratch)
    {
        auto const first = std::find_if(plan.targets.begin(), plan.targets.end(),
                                        [&](auto const& t) { return t.pair == pi; });
        if (first == plan.targets.end())
            return;
        with_side<Side::fine>(
            access, fine_ld.data[first->fine_local], plan.pairs[pi], pi, [&](auto& dst) {
                using R = std::decay_t<decltype(dst)>;
                if constexpr (RefinesFieldOnDevice<Op, R, dim>)
                    refine_pair_batch<dim, R>(op, plan, table, pi, access, fine_ld, scratch);
            });
    }

    template<std::size_t dim>
    DeviceFieldTable<dim>& device_field_table(LevelPlan<dim>& plan, auto& make)
    {
        if (!plan.device_fields)
            plan.device_fields = make();
        return *static_cast<DeviceFieldTable<dim>*>(plan.device_fields.get());
    }
} // namespace detail


template<std::size_t dim, typename Op, typename Access, typename CoarseLD, typename FineLD>
bool detail::refine_fields_on_device(Op& op, LevelPlan<dim>& plan, Access const& access,
                                     CoarseLD& coarse_ld, FineLD& fine_ld, double const alpha)
{
    if (!takes_fields_on_device<dim, Op>(plan, access, fine_ld))
        return false;
    auto make = [&] {
        auto table    = std::make_shared<DeviceFieldTable<dim>>();
        table->usable = device_field_pieces(plan, access, coarse_ld, fine_ld, alpha, table->host);
        if (table->usable)
        {
            table->pieces.assign(table->host.begin(), table->host.end());
            auto const& h = table->host;
            for (std::size_t i = 0; i < h.size(); ++i)
            {
                if (i == 0 or h[i].wave != h[i - 1].wave)
                    table->waves.push_back({i, i, 0});
                table->waves.back().end = i + 1;
                table->waves.back().points += h[i].box.size();
            }
        }
        return table;
    };
    auto& table = device_field_table(plan, make);
    if (!table.usable)
        return false;
    // the resources' data may have moved: the pieces given again if so
    if (!device_field_pieces(plan, access, coarse_ld, fine_ld, alpha, table.now))
        throw std::logic_error("damn::amr::refine: a device plan's sides changed");
    if (table.now != table.host)
    {
        table.host = table.now;
        table.pieces.assign(table.host.begin(), table.host.end());
    }

    // the coarse values: the thread's scratch (the launches are synchronous: done before it goes),
    //  cleared (points without coarse data stay NaN, as the host path's), gathered in waves
    auto const n = plan.scratch.size() * sizeof(std::max_align_t) / sizeof(double);
    core::Scratch<double, AllocationSpec{Allocators::device, false}> values{n};
    auto* const scratch = values.data();
    if (n)
        kernel::launch(n, [=] DAMN_ALL() {
            scratch[kernel::idx()] = std::numeric_limits<double>::quiet_NaN();
        });
    for (auto const& wave : table.waves)
        gather_wave(table.pieces.data() + wave.begin, wave.end - wave.begin, wave.points, scratch,
                    alpha);

    table.batches.resize(plan.pairs.size());
    table.batch_types.resize(plan.pairs.size(), nullptr);
    for (std::size_t pi = 0; pi < plan.pairs.size(); ++pi)
        refine_pair_on_device(op, plan, table, pi, access, fine_ld, scratch);
    return true;
}

} // namespace damn::amr

#endif // DAMN_HAVE_MKN_GPU

#endif /* DAMN_AMR_DEVICE_FIELD_REFINE_HPP */
