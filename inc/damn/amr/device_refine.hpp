#ifndef DAMN_AMR_DEVICE_REFINE_HPP
#define DAMN_AMR_DEVICE_REFINE_HPP

// refine of items on the device: a plan's local item pieces whose coarse resource is a device
//  item source, whose fine one a device item destination the operator refines from a
//  DeviceItemBlock, are packed together on the device (the copy's pack), then the operator gets
//  each piece's block: doc/amr/device_items.md

#include "damn/core/def/damn_config.hpp"

#if DAMN_HAVE_MKN_GPU

#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/scratch.hpp"

#include "damn/amr/device_copy.hpp"
#include "damn/amr/device_items.hpp"
#include "damn/amr/inter_level.hpp" // IWYU pragma: keep (declares what this defines; detail::Side)

#include "mkn/gpu.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::amr
{
template<std::size_t dim>
struct LevelPlan;

// a piece's coarse items packed on the device: per cell of box (C order, the fine patch's frame:
//  shifted) its first item (offsets, box.size() + 1 of them), then the items' columns
template<std::size_t dim>
struct DeviceItemBlock
{
    core::Box<int, dim> box{};
    std::uint32_t const* offsets = nullptr;
    std::array<std::byte const*, max_item_columns> columns{};
    ItemColumns layout{};
    std::size_t items = 0;

    // item j's cell (on the device): the last with a first item <= j
    core::Point<int, dim> cell(std::size_t const j) const DAMN_ALL
    {
        auto const c = detail::last_at_most(0, box.size(), j,
                                            [&](auto const k) { return std::size_t{offsets[k]}; });
        return detail::point_in(box, c);
    }
    // item j's value in column c
    template<typename T>
    T value(std::size_t const c, std::size_t const j) const DAMN_ALL
    {
        T v;
        __builtin_memcpy(&v, columns[c] + j * sizeof(T), sizeof(T));
        return v;
    }
};

// an operator refining resource R from a piece's DeviceItemBlock: op(dst, fine patch box, fine
//  cells to fill, block)
template<typename Op, typename R, std::size_t dim>
concept RefinesFromDevice = std::invocable<Op&, R&, core::Box<int, dim> const&,
                                           core::Box<int, dim> const&, DeviceItemBlock<dim> const&>;

// a destination refined on the device: an item destination first (a field operator is not asked
//  about blocks: a deduced return type would instantiate its body)
template<typename Op, typename R, std::size_t dim>
concept RefinedOnDevice = DeviceItemDestination<R, dim> and RefinesFromDevice<Op, R, dim>;
} // namespace damn::amr


namespace damn::amr::detail
{
// per plan (made on first use, kept in it): its pieces refined on the device (chosen per
//  call: a plan's accessors and operators may change), their pack
template<std::size_t dim>
struct RefineItemTable
{
    std::vector<bool> on_device{};   // per plan piece
    std::vector<std::size_t> pieces; // those on the device, plan order
    core::gpu::Vec_t<PackPiece<dim>> pack;
    core::gpu::Vec_t<std::uint64_t> counts, scan, totals;
    std::vector<std::uint64_t> totals_host{};
    std::vector<std::size_t> at{}; // per pack piece its block in blocks (bytes)
};

template<std::size_t dim, typename Access, typename CoarseLD, typename FineLD, typename Op>
RefineItemTable<dim>& refine_item_table(LevelPlan<dim>& plan, Access const& access,
                                        CoarseLD& coarse_ld, FineLD& fine_ld, Op const& op);
} // namespace damn::amr::detail


namespace damn::amr
{
template<std::size_t dim, typename Access, typename CoarseLD, typename FineLD, typename Op>
std::vector<bool> const& detail::refine_items_on_device(LevelPlan<dim>& plan, Access const& access,
                                                        CoarseLD& coarse_ld, FineLD& fine_ld,
                                                        Op& op)
{
    auto& t = refine_item_table(plan, access, coarse_ld, fine_ld, op);
    if (t.pieces.empty())
        return t.on_device;

    auto& pack = t.pack;
    pack.clear();
    std::size_t cells = 0;
    SourceItems<dim> sources;
    for (auto const i : t.pieces)
    {
        auto const& piece  = plan.pieces[i];
        auto const& target = plan.targets[piece.target];
        with_side<Side::coarse>(access, coarse_ld.data[piece.coarse.local], plan.pairs[target.pair],
                                target.pair, [&](auto const& src) {
                                    using R = std::decay_t<decltype(src)>;
                                    if constexpr (DeviceItemSource<R, dim>)
                                    {
                                        auto const& items
                                            = sources(piece.coarse.local, target.pair, src);
                                        pack.push_back({items.cells,
                                                        piece.box,
                                                        piece.coarse.shift,
                                                        cells,
                                                        0,
                                                        items.columns,
                                                        items.runs,
                                                        {},
                                                        items.layout,
                                                        nullptr});
                                        cells += piece.box.size();
                                    }
                                });
    }
    auto const items = count_items(pack, cells, t.counts, t.scan, t.totals, t.totals_host);

    t.at.resize(pack.size());
    std::size_t bytes = 0;
    for (std::size_t k = 0; k < pack.size(); ++k)
    {
        t.at[k] = bytes;
        bytes += item_block(pack[k].box.size(), t.totals_host[k], pack[k].layout).bytes;
    }
    // the pack (8 byte words): the thread's scratch, not the plan's (one refine's at a time)
    core::Scratch<std::uint64_t, AllocationSpec{Allocators::device, false}> blocks{bytes / 8};
    auto* const base = reinterpret_cast<std::byte*>(blocks.data());
    for (std::size_t k = 0; k < pack.size(); ++k)
    {
        auto const block = item_block(pack[k].box.size(), t.totals_host[k], pack[k].layout);
        pack[k].offsets  = reinterpret_cast<std::uint32_t*>(base + t.at[k]);
        for (std::size_t c = 0; c < pack[k].layout.n; ++c)
            pack[k].dst[c] = base + t.at[k] + block.columns[c];
    }
    pack_pieces(pack, cells, items, t.counts, t.scan);

    for (std::size_t k = 0; k < t.pieces.size(); ++k)
    {
        auto const& piece  = plan.pieces[t.pieces[k]];
        auto const& target = plan.targets[piece.target];
        DeviceItemBlock<dim> block{
            piece.box, pack[k].offsets, {}, pack[k].layout, t.totals_host[k]};
        for (std::size_t c = 0; c < block.layout.n; ++c)
            block.columns[c] = pack[k].dst[c];
        with_side<Side::fine>(access, fine_ld.data[target.fine_local], plan.pairs[target.pair],
                              target.pair, [&](auto& dst) {
                                  using R = std::decay_t<decltype(dst)>;
                                  if constexpr (RefinedOnDevice<Op, R, dim>)
                                  {
                                      DAMN_LOG_SCOPE(3, "damn::amr::refine::split::device");
                                      op(dst, target.fine.box, target.box, std::as_const(block));
                                  }
                              });
    }
    DAMN_WITH_MKN_GPU(mkn::gpu::sync()); // the operators' kernels read blocks: done before it goes
    return t.on_device;
}

template<std::size_t dim, typename Access, typename CoarseLD, typename FineLD, typename Op>
detail::RefineItemTable<dim>& detail::refine_item_table(LevelPlan<dim>& plan, Access const& access,
                                                        CoarseLD& coarse_ld, FineLD& fine_ld,
                                                        Op const& /*op*/)
{
    if (!plan.device)
        plan.device = std::make_shared<RefineItemTable<dim>>();
    auto* const table = static_cast<RefineItemTable<dim>*>(plan.device.get());
    table->on_device.assign(plan.pieces.size(), false); // kept: no allocation once grown
    table->pieces.clear();
    for (std::size_t i = 0; i < plan.pieces.size(); ++i)
    {
        auto const& piece = plan.pieces[i];
        if (!coarse_is_local(piece) or !fine_is_local(plan, piece))
            continue; // step one: local pieces only
        auto const& target = plan.targets[piece.target];
        auto const& pair   = plan.pairs[target.pair];
        bool src = false, dst = false;
        with_side<Side::coarse>(
            access, coarse_ld.data[piece.coarse.local], pair, target.pair,
            [&](auto const& r) { src = DeviceItemSource<std::decay_t<decltype(r)>, dim>; });
        with_side<Side::fine>(access, fine_ld.data[target.fine_local], pair, target.pair,
                              [&](auto& r) {
                                  using R = std::decay_t<decltype(r)>;
                                  dst     = RefinedOnDevice<Op, R, dim>;
                              });
        if (src and dst)
        {
            table->on_device[i] = true;
            table->pieces.push_back(i);
        }
    }
    return *table;
}
} // namespace damn::amr

#endif // DAMN_HAVE_MKN_GPU

#endif /* DAMN_AMR_DEVICE_REFINE_HPP */
