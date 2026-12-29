#ifndef DAMN_CORE_EXEC_FIELD_TRANSFORM_HPP
#define DAMN_CORE_EXEC_FIELD_TRANSFORM_HPP

// where field transformers run (field_transform::on_patch / on_tile; over a level's sets:
//  damn/amr/level_transform.hpp). A transformer gives what one region needs (t.item(layout,
//  views...): plain views, derived operands, a box per component) and its point operation
//  (t.kernel(run): run(k), k(item, component, point) device copyable); how the regions' items run
//  (host loops, or one device launch) is decided here only

#include "damn/core/data/grid/field_tiles.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/fan_out.hpp"
#include "damn/core/exec/kernels/region_chunks.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/memory/allocators.hpp"

#include <chrono>
#include <cstddef>
#include <deque>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::core
{
template<typename NdArrayImpl, typename PhysicalQuantity>
class Grid;
} // namespace damn::core


namespace damn::core::field_transform
{
template<typename F>
bool constexpr tiled_v = damn::core::is_field_tile_set_v<std::remove_cvref_t<F>>
                         or damn::core::has_tiled_field_type_c<F>;

template<typename F>
auto constexpr alloc_mode_of()
{
    using F_t = std::remove_cvref_t<F>;
    if constexpr (requires { F_t::alloc_mode; })
        return F_t::alloc_mode;
    else
        return F_t::field_type::alloc_mode;
}

// an untiled field is one region, a tiled one a region per tile
template<typename F>
std::size_t regions(F const& f)
{
    if constexpr (tiled_v<F>)
        return tile_count(f);
    else
        return 1;
}

template<typename F>
auto const& region_layout(auto const& layout, F const& f, std::size_t const ti)
{
    if constexpr (tiled_v<F>)
        return tile_layout(f, ti);
    else
        return layout;
}

// an owning grid: its field view (*grid) carries the quantity, its array base does not
template<typename T>
struct is_grid : std::false_type
{
};
template<typename Array, typename Qty>
struct is_grid<damn::core::Grid<Array, Qty>> : std::true_type
{
};
template<typename F>
concept grid_c = is_grid<std::remove_cvref_t<F>>::value;

template<typename F>
auto region_view(F&& f, std::size_t const ti)
{
    if constexpr (tiled_v<F>)
        return tile_at(std::forward<F>(f), ti);
    else if constexpr (grid_c<F>)
        return untiled_view(*f);
    else
        return untiled_view(std::forward<F>(f));
}

// the layout a region's item holds: a tiled field's tile layout, not the one passed in
template<typename T, typename Layout, typename F0, typename... F>
using item_t = decltype(std::declval<T const&>().item(
    region_layout(std::declval<Layout const&>(), std::declval<F0&>(), 0),
    region_view(std::declval<F0&>(), 0), region_view(std::declval<F&>(), 0)...));

// GPU_UNIFIED without a device (mkn.gpu's CPU backend) is host memory: the host loops
template<auto alloc>
bool constexpr on_device_v = DAMN_HAVE_GPU and alloc == damn::AllocatorMode::GPU_UNIFIED;

#if DAMN_HAVE_GPU
template<auto alloc, typename Item>
using item_list_t
    = std::conditional_t<on_device_v<alloc>, damn::core::gpu::Vec_t<Item>, std::vector<Item>>;
#else
template<auto, typename Item>
using item_list_t = std::vector<Item>;
#endif

// the thread's lists for this item type, one per active call (a call re-entered on its thread:
//  nested pools), kept between runs: no allocation once warm
template<auto alloc, typename Item>
struct ItemLists
{
    std::deque<item_list_t<alloc, Item>> lists;
    std::size_t depth = 0;
};

// a call's list, its own until it ends, cleared
template<auto alloc, typename Item>
class ItemList
{
public:
    explicit ItemList(ItemLists<alloc, Item>& lists)
        : lists_{lists}
    {
        if (lists_.depth == lists_.lists.size())
            lists_.lists.emplace_back();
        items = &lists_.lists[lists_.depth++];
        items->clear();
    }
    ItemList(ItemList const&)            = delete;
    ItemList& operator=(ItemList const&) = delete;
    ~ItemList() { --lists_.depth; }

    item_list_t<alloc, Item>* items;

private:
    ItemLists<alloc, Item>& lists_;
};

template<auto alloc, typename Item>
ItemList<alloc, Item> item_list()
{
    static thread_local ItemLists<alloc, Item> lists;
    return ItemList<alloc, Item>{lists};
}

// a patch's regions' items appended, the first field deciding the regions
template<typename T, typename Layout, typename F0, typename... F>
void append_items(T const& t, Layout const& layout, auto& items, F0&& f0, F&&... fields)
{
    for (std::size_t ti = 0; ti < regions(f0); ++ti)
        items.push_back(
            t.item(region_layout(layout, f0, ti), region_view(f0, ti), region_view(fields, ti)...));
}

// every item's every component box: host loops (the items as damn::core::fan_out's tasks:
//  each writes its own region), or one device launch
template<auto alloc, typename T>
void run(T const& t, auto& items)
{
    t.kernel([&](auto const k) {
        if constexpr (on_device_v<alloc>)
            damn::core::run_region_chunks(
                items,
                [=] DAMN_ALL(auto& item, auto const c, auto const& ijk) { k(item, c, ijk); });
        else
            damn::core::fan_out(items.size(), [&](std::size_t const i) {
                auto& item = items[i];
                for (std::size_t c = 0; c < item.boxes.size(); ++c)
                    damn::core::for_each_point(item.boxes[c],
                                               [&](auto const& ijk) { k(item, c, ijk); });
            });
    });
}
// run, each item's seconds added to seconds[slot_of[i]] (the decomposition log's busy time):
//  on the host item by item; one device launch has no time per item, it only runs
template<auto alloc, typename T>
void run_timed(T const& t, auto& items, std::span<std::size_t const> const slot_of,
               std::span<double> const seconds)
    requires(!on_device_v<alloc>)
{
    // per item first: items of a patch share its slot, and run as tasks
    auto const seconds_list = item_list<damn::AllocatorMode::CPU, double>();
    auto& item_seconds      = *seconds_list.items;
    item_seconds.assign(items.size(), 0.);
    damn::core::fan_out(items.size(), [&](std::size_t const i) {
        auto const t0 = std::chrono::steady_clock::now();
        t.kernel([&](auto const k) {
            auto& item = items[i];
            for (std::size_t c = 0; c < item.boxes.size(); ++c)
                damn::core::for_each_point(item.boxes[c],
                                           [&](auto const& ijk) { k(item, c, ijk); });
        });
        item_seconds[i]
            = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    });
    for (std::size_t i = 0; i < items.size(); ++i)
        seconds[slot_of[i]] += item_seconds[i];
}
template<auto alloc, typename T>
void run_timed(T const& t, auto& items, std::span<std::size_t const> const, std::span<double> const)
    requires(on_device_v<alloc>)
{
    run<alloc>(t, items);
}

// t over one patch: its every region, the first field deciding the regions
template<typename T, typename Layout, typename F0, typename... F>
void on_patch(T const& t, Layout const& layout, F0&& f0, F&&... fields)
{
    auto constexpr alloc = alloc_mode_of<F0>();
    auto const list      = item_list<
        alloc, item_t<T, Layout, std::remove_reference_t<F0>, std::remove_reference_t<F>...>>();
    auto& items = *list.items;
    append_items(t, layout, items, f0, fields...);
    run<alloc>(t, items);
}

// t over tile ti of tiled fields (a tile per thread: the caller's)
template<typename T, typename F0, typename... F>
void on_tile(T const& t, std::size_t const ti, F0&& f0, F&&... fields)
{
    auto constexpr alloc = alloc_mode_of<F0>();
    using Layout         = std::decay_t<decltype(tile_layout(f0, 0))>;
    auto const list      = item_list<
        alloc, item_t<T, Layout, std::remove_reference_t<F0>, std::remove_reference_t<F>...>>();
    auto& items = *list.items;
    items.push_back(t.item(tile_layout(f0, ti), region_view(f0, ti), region_view(fields, ti)...));
    run<alloc>(t, items);
}
} // namespace damn::core::field_transform

#endif /* DAMN_CORE_EXEC_FIELD_TRANSFORM_HPP */
