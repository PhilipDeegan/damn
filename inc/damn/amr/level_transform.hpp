#ifndef DAMN_AMR_LEVEL_TRANSFORM_HPP
#define DAMN_AMR_LEVEL_TRANSFORM_HPP

// field transformers (damn/core/exec/field_transform.hpp) over a level's sets: every patch's every
//  tile (untiled: the patch) one region, its operands' views made from their centerings' layouts
//  (LevelSets::spans), no patch's views: doc/amr/level_sets.md

#include "damn/core/data/grid/field.hpp"
#include "damn/core/data/grid/level_fields.hpp"
#include "damn/core/data/grid/tensorfield.hpp"
#include "damn/core/exec/field_transform.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/span.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace damn::amr::level_transform
{
// an operand: a field of the sets by its name, a vector's components name_x, name_y, name_z
struct Scalar
{
    std::string name;
};
struct Vector
{
    std::string name;
};
} // namespace damn::amr::level_transform


namespace damn::amr::level_transform::detail
{
// a level timing its patches' work (a decomposition log's busy time): whether it is timing, and
//  seconds[i] its patch i's work; other levels none
template<typename Level>
concept busy_timed = requires(Level& level, std::span<double const> const seconds) {
    { level.timing() } -> std::convertible_to<bool>;
    level.busy(seconds);
};
bool timing(busy_timed auto& level)
{
    return level.timing();
}
bool timing(auto&)
{
    return false;
}
void report_busy(busy_timed auto& level, std::span<double const> const seconds)
{
    if (!seconds.empty())
        level.busy(seconds);
}
void report_busy(auto&, std::span<double const> const) {}

template<typename Sets>
using View_t = damn::core::basic::Field<damn::core::FieldOpts<typename Sets::Scalar_t, double>{
    Sets::dimension, Sets::alloc_mode}>;

// a quantity's centering: a client's quantities' by ADL (damn/core/geometry/centering.hpp)
template<std::size_t dim, typename Qty>
constexpr auto centering_of(Qty const& qty)
{
    using damn::core::centering;
    return centering<dim>(qty);
}

// a field resolved once per run: its values as its centering's layout, its quantity
template<typename Sets>
struct Field
{
    Sets::Spans spans;
    Sets::Scalar_t qty;
    Sets::Centerings centering;

    Field(Sets& sets, std::string const& name)
        : spans{sets.spans(name)}
        , qty{sets.specs()[sets.where(name).set].fields[sets.where(name).field].qty}
        , centering{detail::centering_of<Sets::dimension>(qty)}
    {
    }

    // its view on the patch at slot's tile t, of that tile's layout
    auto view(Sets const& sets, std::size_t const slot, std::size_t const t,
              auto const& layout) const
    {
        auto const span = Sets::Resolver::span(spans, sets.node(slot, centering), t);
        return View_t<Sets>{qty, span.data(), alloc_shape(layout, qty)};
    }
};

template<typename Sets>
auto resolve(Sets& sets, Scalar const& s)
{
    return Field<Sets>{sets, s.name};
}
template<typename Sets>
auto resolve(Sets& sets, Vector const& v)
{
    return std::array{Field<Sets>{sets, v.name + "_x"}, Field<Sets>{sets, v.name + "_y"},
                      Field<Sets>{sets, v.name + "_z"}};
}

template<typename Sets>
auto view(Sets const& sets, Field<Sets> const& f, std::size_t const slot, std::size_t const t,
          auto const& layout)
{
    return f.view(sets, slot, t, layout);
}
template<typename Sets>
auto view(Sets const& sets, std::array<Field<Sets>, 3> const& v, std::size_t const slot,
          std::size_t const t, auto const& layout)
{
    using Component_t = View_t<Sets>;
    return damn::core::basic::VecField<Component_t>{std::array{v[0].view(sets, slot, t, layout),
                                                               v[1].view(sets, slot, t, layout),
                                                               v[2].view(sets, slot, t, layout)}};
}

// what t's item is on a tile of these fields
template<typename T, typename Sets, typename Layout, typename... Fields>
using item_t = decltype(std::declval<T const&>().item(
    std::declval<Layout const&>(), view(std::declval<Sets const&>(), std::declval<Fields const&>(),
                                        0, 0, std::declval<Layout const&>())...));
} // namespace damn::amr::level_transform::detail


namespace damn::amr::level_transform
{
// t over every tile of every patch of the level's sets, operands its fields (Scalar, Vector) in
//  its item's order; layout_of(slot): the patch at slot's layout, null for a slot that is not the
//  level's patch. Device memory: one launch for the level; host memory: the items in turn
template<typename T, typename Sets>
void on_sets(T const& t, Sets& sets, auto&& layout_of, std::span<double> const slot_seconds,
             auto const&... operands)
{
    auto const fields = std::make_tuple(detail::resolve(sets, operands)...);
    using Layout_t    = std::remove_cvref_t<decltype(*layout_of(std::size_t{0}))>;
    using Item_t = detail::item_t<T, Sets, Layout_t, decltype(detail::resolve(sets, operands))...>;

    auto const list = damn::core::field_transform::item_list<Sets::alloc_mode, Item_t>();
    auto const slots
        = damn::core::field_transform::item_list<damn::AllocatorMode::CPU, std::size_t>();
    auto& items   = *list.items;
    auto& slot_of = *slots.items; // each item's slot, timed
    for (std::size_t slot = 0; slot < sets.slots(); ++slot)
    {
        auto const* const patch_layout = layout_of(slot);
        if (!patch_layout)
            continue;
        auto const& tiles = sets.tiles(slot);
        for (std::size_t i = 0; i < tiles.size(); ++i)
        {
            auto const layout = Sets::Resolver::tile_layout(*patch_layout, tiles[i]);
            std::apply(
                [&](auto const&... f) {
                    items.push_back(t.item(layout, detail::view(sets, f, slot, i, layout)...));
                },
                fields);
            slot_of.push_back(slot);
        }
    }
    if (slot_seconds.empty())
        damn::core::field_transform::run<Sets::alloc_mode>(t, items);
    else
        damn::core::field_transform::run_timed<Sets::alloc_mode>(t, items, slot_of, slot_seconds);
}
} // namespace damn::amr::level_transform


namespace damn::amr::level_transform::detail
{
// a patch's view as an operand: a vector's (components [0..2]) or a scalar's
template<typename View>
using operand_t = std::conditional_t<requires(View& v) { v[0].name(); }, Vector, Scalar>;

// a field the patch has no view of, by its set field name
Scalar operand(auto const&, Scalar const& field)
{
    return field;
}
auto operand(auto const& patch, auto const& view)
{
    if constexpr (std::is_same_v<operand_t<std::remove_cvref_t<decltype(view)>>, Vector>)
        return Vector{patch.vector_field(view)};
    else
        return Scalar{patch.set_field(view.name())};
}

template<typename Tuple>
struct operands;

template<typename... Views>
struct operands<std::tuple<Views...>>
{
    using type = std::tuple<operand_t<std::remove_cvref_t<Views>>...>;
};
} // namespace damn::amr::level_transform::detail


namespace damn::amr::level_transform
{
// t over every tile of a level's patches, fields_of(patch) their fields as
//  field_transform::on_level's (a tuple of references, or Scalar{set field}: the same fields on
//  every patch): their sets' fields by name, the views made from the sets' layouts; per sets
//  (one, but a regrid's patches made apart until settled)
template<typename Patch, typename T>
void on_level(T const& t, auto& level, auto&& fields_of)
{
    using Sets_t   = Patch::Sets_t;
    using Operands = detail::operands<decltype(fields_of(std::declval<Patch&>()))>::type;
    // per sets: by slot, its patch's layout and its index in the level
    struct Slots
    {
        Sets_t* sets;
        std::vector<typename Patch::Layout_t const*> layouts;
        std::vector<std::size_t> patch;
    };
    std::vector<Slots> by_sets;
    std::optional<Operands> operands;
    std::size_t n_patches = 0;
    level.per_patch([&](auto& patch) {
        if (!operands)
            operands.emplace(std::apply(
                [&](auto&&... view) { return Operands{detail::operand(patch, view)...}; },
                fields_of(patch)));
        auto* const sets = patch.binding_.sets.get();
        auto it          = std::ranges::find(by_sets, sets, &Slots::sets);
        if (it == by_sets.end())
            it = by_sets.insert(by_sets.end(),
                                {sets, decltype(Slots::layouts)(sets->slots(), nullptr),
                                 std::vector<std::size_t>(sets->slots(), 0)});
        it->layouts[patch.binding_.index] = &patch.layout;
        it->patch[patch.binding_.index]   = n_patches++;
    });
    // the decomposition log's busy time, a level timing it: each patch's share of the items
    auto const busy_list
        = damn::core::field_transform::item_list<damn::AllocatorMode::CPU, double>();
    auto const seconds_list
        = damn::core::field_transform::item_list<damn::AllocatorMode::CPU, double>();
    auto& busy         = *busy_list.items;
    auto& slot_seconds = *seconds_list.items;
    busy.assign(detail::timing(level) ? n_patches : 0, 0.);
    for (auto const& by : by_sets)
    {
        slot_seconds.assign(busy.empty() ? 0 : by.sets->slots(), 0.);
        std::apply(
            [&](auto const&... op) {
                on_sets(
                    t, *by.sets, [&](std::size_t const slot) { return by.layouts[slot]; },
                    std::span<double>{slot_seconds}, op...);
            },
            *operands);
        for (std::size_t slot = 0; slot < slot_seconds.size(); ++slot)
            if (by.layouts[slot])
                busy[by.patch[slot]] += slot_seconds[slot];
    }
    detail::report_busy(level, busy);
}

// fn(patch, region) once per sets object of the level: patch, one of its (for the views' names,
//  every patch's alike), region(view) the sets' region of the view's field as LevelFields (one
//  buffer: the capacity, the free space between patches included, as no patch reads it). A
//  cluster sharing its sets with other patches: once per patch, region(view) its slice
template<typename Patch>
void per_sets(auto& level, auto const& fn)
{
    using Sets_t = Patch::Sets_t;
    if (level.shares_sets) // per patch slices, each its own: the patches on the workers
        return level.per_patch_threaded([&](Patch& patch) {
            auto* const s = patch.binding_.sets.get();
            fn(patch, [s, &patch](auto const& view) {
                auto const r = s->slice(patch.set_field(view.name()), patch.binding_.index);
                damn::core::LevelFields<Sets_t::alloc_mode> fields;
                mkn::kul::Span<double> span{r.data, r.size};
                fields.add(span);
                return fields;
            });
        });
    std::vector<std::pair<Sets_t*, Patch*>> sets;
    level.per_patch([&](auto& patch) {
        auto* const s = patch.binding_.sets.get();
        if (std::ranges::find(sets, s, &std::pair<Sets_t*, Patch*>::first) == sets.end())
            sets.emplace_back(s, &patch);
    });
    for (auto const& [s, patch] : sets)
        fn(*patch, [s, patch](auto const& view) {
            auto const r = s->region(patch->set_field(view.name()));
            damn::core::LevelFields<Sets_t::alloc_mode> fields;
            mkn::kul::Span<double> span{r.data, r.size};
            fields.add(span);
            return fields;
        });
}

// op(values...) at every index of fields_of(patch)'s regions (a tuple of scalar views, one
//  centering: the same layout, their regions zipped), the first written: an elementwise
//  operation over the level's values, one buffer a field (LevelFields: one launch on the
//  device)
template<typename Patch>
void on_regions(auto& level, auto&& fields_of, auto const op)
{
    per_sets<Patch>(level, [&](Patch& patch, auto const& region) {
        std::apply(
            [&](auto const& out, auto const&... in) {
                auto const& sets   = *patch.binding_.sets;
                auto const centred = [&](auto const& view) {
                    return sets.where(patch.set_field(view.name())).centering;
                };
                if (((centred(in) != centred(out)) or ...))
                    throw std::runtime_error("level_transform::on_regions: " + out.name()
                                             + "'s operands not centered alike");
                region(out).transform(op, region(in)...);
            },
            fields_of(patch));
    });
}
} // namespace damn::amr::level_transform

#endif // DAMN_AMR_LEVEL_TRANSFORM_HPP
