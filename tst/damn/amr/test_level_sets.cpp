#include "damn/core/data/grid/field.hpp"
#include "damn/core/data/grid/grid.hpp"
#include "damn/core/data/grid/grid_tiles.hpp"
#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/data/ndarray/ndarray_vector.hpp"
#include "damn/core/data/tiles/tile_padding.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/memory/allocators.hpp"

#include "damn/amr/cartesian/yee.hpp"
#include "damn/amr/level_arena.hpp"
#include "damn/amr/level_sets.hpp"
#include "damn/amr/level_sets_resolver.hpp"
#include "damn/amr/set_spec.hpp"

#include "mkn/kul/math.hpp"
#include "mkn/kul/span.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace client
{
// a client's quantities: B on the faces, E on the edges, a density on the nodes (Yee, 2D)
struct Quantity
{
    enum class Scalar : std::uint8_t { bx, by, bz, ex, ey, ez, rho };
};

template<std::size_t dim>
constexpr damn::core::Centerings<dim> centering(Quantity::Scalar const q)
{
    namespace yee = damn::amr::cartesian::yee;
    using S       = Quantity::Scalar;
    // a direction past the dimension: B's component the cell's, E's the node's
    auto const face
        = [](std::size_t const d) { return d < dim ? yee::face<dim>(d) : yee::cell<dim>(); };
    auto const edge
        = [](std::size_t const d) { return d < dim ? yee::edge<dim>(d) : yee::node<dim>(); };
    switch (q)
    {
        case S::bx: return face(0);
        case S::by: return face(1);
        case S::bz: return face(2);
        case S::ex: return edge(0);
        case S::ey: return edge(1);
        case S::ez: return edge(2);
        default: return yee::node<dim>();
    }
}

// per slot, its patch's values of a client's own (as a model's particle arrays): a vector of T
template<typename T>
struct SlotValues
{
    std::vector<std::optional<std::vector<T>>> slots{};

    void resize(std::size_t const n) { slots.resize(n); }
    void free(std::size_t const slot) { slots.at(slot).reset(); }
    void take(SlotValues& other, std::vector<std::size_t> const& from,
              std::vector<std::size_t> const& to)
    {
        for (std::size_t i = 0; i < from.size(); ++i)
            slots.at(to[i]) = std::exchange(other.slots.at(from[i]), std::nullopt);
    }
};

// SlotValues that cannot hold more than cap slots: its resize past it throws (as an allocation)
struct CappedSlots : SlotValues<int>
{
    std::size_t cap;

    void resize(std::size_t const n)
    {
        if (n > cap)
            throw std::bad_alloc{};
        SlotValues::resize(n);
    }
    void take(CappedSlots& other, std::vector<std::size_t> const& from,
              std::vector<std::size_t> const& to)
    {
        SlotValues::take(other, from, to);
    }
};
} // namespace client


namespace damn::amr
{
namespace
{
    using Scalar = client::Quantity::Scalar;
    struct Options
    {
        std::size_t dimension;
        std::uint32_t field_ghost_width;
    };
    using Layout_t = damn::core::PatchLayout<Options{2, 2}>;

    auto constexpr untiled = LevelSetsOptions{.dim = 2};
    using Sets             = LevelSets<untiled, Scalar>;
    using Arena            = Sets::Arena;
    using Set              = SetSpec<Scalar>;

    Layout_t layout(int const x0, int const y0, int const n)
    {
        Layout_t l{};
        l.cells = damn::core::Box<int, 2>{{x0, y0}, {x0 + n - 1, y0 + n - 1}};
        l.dx    = {.1, .1};
        return l;
    }

    Set em()
    {
        return Set{"em", OnRegrid::move}
            .vector("EM_B", {Scalar::bx, Scalar::by, Scalar::bz})
            .vector("EM_E", {Scalar::ex, Scalar::ey, Scalar::ez});
    }
    // sets of several centerings: em, and a density and a current
    std::vector<Set> model()
    {
        return {em(), Set{"moments", OnRegrid::remap}
                          .scalar("rho", Scalar::rho)
                          .vector("J", {Scalar::ex, Scalar::ey, Scalar::ez})};
    }

    std::size_t values(Layout_t const& l, Scalar const qty)
    {
        return mkn::kul::math::product(alloc_shape(l, qty), std::size_t{1});
    }

    bool aligned(double const* p)
    {
        return reinterpret_cast<std::uintptr_t>(p) % (Arena::align * sizeof(double)) == 0;
    }

    // every live slot's slice of every field: as large as the field on its patch, at its
    //  centering's start in the field's region, aligned, within the region, apart from the others
    template<typename S>
    void expect_laid_out(S& sets, std::vector<std::size_t> const& slots, auto const& layout_of)
    {
        for (auto const& set : sets.specs())
            for (auto const& field : set.fields)
            {
                auto const region = sets.region(field.name);
                auto const c      = client::centering<2>(field.qty);
                for (auto const a : slots)
                {
                    auto const s = sets.slice(field.name, a);
                    EXPECT_EQ(s.size, values(layout_of(a), field.qty)) << field.name << " " << a;
                    EXPECT_EQ(s.data, region.data + sets.layout(c).offset(0, sets.node(a, c)));
                    EXPECT_TRUE(aligned(s.data));
                    EXPECT_LE(s.data + s.size, region.data + region.size);
                    for (auto const b : slots)
                        if (b != a)
                        {
                            auto const o = sets.slice(field.name, b);
                            EXPECT_TRUE(s.data + s.size <= o.data or o.data + o.size <= s.data)
                                << field.name << ": " << a << " " << b;
                        }
                }
            }
    }
    template<typename S>
    void expect_laid_out(S& sets, std::vector<Layout_t> const& layouts)
    {
        std::vector<std::size_t> slots;
        for (std::size_t p = 0; p < layouts.size(); ++p)
            slots.push_back(p);
        expect_laid_out(sets, slots, [&](auto const p) { return layouts[p]; });
    }

    // every value of slot's slices set to (or checked against) a value of its own
    double value_of(std::size_t const slot, std::size_t const f, std::size_t const i)
    {
        return slot * 1e6 + f * 1e4 + i;
    }
    template<typename S>
    void fill(S& sets, std::size_t const slot, std::size_t const as)
    {
        for (std::size_t f = 0; auto const& field : sets.specs()[0].fields)
        {
            auto const s = sets.slice(field.name, slot);
            for (std::size_t i = 0; i < s.size; ++i)
                s.data[i] = value_of(as, f, i);
            ++f;
        }
    }
    template<typename S>
    void expect_values(S& sets, std::size_t const slot, std::size_t const as)
    {
        for (std::size_t f = 0; auto const& field : sets.specs()[0].fields)
        {
            auto const s = sets.slice(field.name, slot);
            for (std::size_t i = 0; i < s.size; ++i)
                ASSERT_EQ(s.data[i], value_of(as, f, i)) << slot << " " << f << " " << i;
            ++f;
        }
    }
} // namespace


TEST(LevelSets, a_patch_starts_alike_in_every_field_of_a_centering)
{
    static_assert(std::is_same_v<Sets::Spans, mkn::kul::NestedSpanSet<double, 1>>); // untiled
    Sets sets{model()};
    std::vector const layouts{layout(0, 0, 10), layout(10, 0, 7), layout(0, 10, 13)};
    sets.layout(layouts);
    EXPECT_GT(sets.capacity(), 0u);
    expect_laid_out(sets, layouts);

    // fields of a centering (in 2D: Bx and Ey, Ez and the density, Ex and Jx): their slices the
    //  same distance into their regions, whatever the set
    for (std::size_t p = 0; p < layouts.size(); ++p)
    {
        auto const at = [&](std::string const& name) {
            return sets.slice(name, p).data - sets.region(name).data;
        };
        EXPECT_EQ(at("EM_B_x"), at("EM_E_y"));
        EXPECT_EQ(at("EM_E_z"), at("rho"));
        EXPECT_EQ(at("EM_E_x"), at("J_x"));
    }
}

TEST(LevelSets, a_smaller_level_fits_without_growing)
{
    Sets sets{{em()}};
    sets.layout(std::vector{layout(0, 0, 16), layout(16, 0, 16)});
    auto const capacity = sets.capacity();
    auto const* memory  = sets.region("EM_B_x").data;

    std::vector const smaller{layout(0, 0, 8), layout(8, 0, 8), layout(0, 8, 8)};
    sets.layout(smaller);
    EXPECT_EQ(sets.capacity(), capacity);
    EXPECT_LT(sets.size(), capacity);              // as large as the smaller level's
    EXPECT_EQ(sets.region("EM_B_x").data, memory); // the same memory: nothing allocated
    EXPECT_THROW(std::ignore = sets.arena(0).previous(0), std::runtime_error);
    expect_laid_out(sets, smaller);
}

TEST(LevelSets, a_larger_level_grows_keeping_the_old_memory_until_released)
{
    Sets sets{{em()}};
    sets.layout(std::vector{layout(0, 0, 8)});
    auto const* old               = sets.region("EM_B_x").data;
    sets.region("EM_B_x").data[0] = 42; // a value a regrid would move

    std::vector const larger{layout(0, 0, 16), layout(16, 0, 16)};
    sets.layout(larger);
    EXPECT_EQ(sets.arena(0).previous(0).data, old); // still there for the regrid's moves
    EXPECT_EQ(sets.arena(0).previous(0).data[0], 42);
    expect_laid_out(sets, larger);
    sets.release_previous();
    EXPECT_THROW(std::ignore = sets.arena(0).previous(0), std::runtime_error);
}

TEST(LevelSets, a_freed_slot_s_space_is_placed_into_the_others_staying)
{
    Sets sets{{em()}};
    sets.layout(std::vector{layout(0, 0, 10), layout(10, 0, 10), layout(0, 10, 10)});
    for (std::size_t p = 0; p < 3; ++p)
        fill(sets, p, p);
    auto const* middle = sets.slice("EM_B_x", 1).data;
    auto const* last   = sets.slice("EM_B_x", 2).data;

    sets.free(1);
    EXPECT_FALSE(sets.place(std::vector{layout(0, 0, 40)})); // nowhere large enough
    EXPECT_FALSE(sets.used(1));
    auto const placed = sets.place(std::vector{layout(0, 0, 8)}); // the freed slot's space
    ASSERT_TRUE(placed);
    EXPECT_EQ(*placed, std::vector<std::size_t>{1});
    EXPECT_EQ(sets.slice("EM_B_x", 1).data, middle);
    EXPECT_EQ(sets.slice("EM_B_x", 2).data, last);
    expect_values(sets, 0, 0);
    expect_values(sets, 2, 2);
    std::vector const layouts{layout(0, 0, 10), layout(0, 0, 8), layout(0, 10, 10)};
    expect_laid_out(sets, {0, 1, 2}, [&](auto const p) { return layouts[p]; });

    // every new patch fits the free space or none is placed
    sets.free(0);
    EXPECT_FALSE(sets.place(std::vector{layout(0, 0, 10), layout(0, 0, 10)}));
    EXPECT_FALSE(sets.used(0));
    EXPECT_FALSE(sets.used(3));
}

TEST(LevelSets, a_freed_slot_s_padding_is_free_space_too)
{
    // a patch larger than the freed one, within its aligned size: it fits the freed node and the
    //  padding before the next node. One field: one centering to fit
    auto const freed = layout(10, 0, 10);
    auto const aligned
        = [](std::size_t const n) { return (n + Arena::align - 1) / Arena::align * Arena::align; };
    auto const size = values(freed, Scalar::bz);
    std::optional<Layout_t> larger;
    for (int nx = 1; nx <= 40 and !larger; ++nx)
        for (int ny = 1; ny <= 40 and !larger; ++ny)
        {
            Layout_t l{};
            l.cells = damn::core::Box<int, 2>{{0, 0}, {nx - 1, ny - 1}};
            if (auto const n = values(l, Scalar::bz); n > size and n <= aligned(size))
                larger = l;
        }
    if (!larger) // unaligned builds (Arena::align 1): no padding
        GTEST_SKIP() << "no patch between the freed one's size and its aligned size";

    Sets sets{{Set{"bz", OnRegrid::move}.scalar("Bz", Scalar::bz)}};
    sets.layout(std::vector{layout(0, 0, 10), freed, layout(0, 10, 10)});
    auto const* middle = sets.slice("Bz", 1).data;
    auto const* last   = sets.slice("Bz", 2).data;
    sets.free(1);
    auto const placed = sets.place(std::vector{*larger});
    ASSERT_TRUE(placed);
    EXPECT_EQ(*placed, std::vector<std::size_t>{1});
    EXPECT_EQ(sets.slice("Bz", 1).data, middle);
    EXPECT_EQ(sets.slice("Bz", 2).data, last);
}

TEST(LevelSets, a_regrid_s_patches_taken_in_from_sets_apart)
{
    Sets sets{{em()}}, apart{{em()}};
    sets.layout(std::vector{layout(0, 0, 10), layout(10, 0, 10), layout(0, 10, 10)});
    for (std::size_t p = 0; p < 3; ++p)
        fill(sets, p, p);
    auto const* memory = sets.region("EM_B_x").data;

    // a smaller patch in the space of one gone: no move of the others
    apart.layout(std::vector{layout(0, 0, 9)});
    fill(apart, 0, 5);
    sets.free(1);
    EXPECT_EQ(sets.take(apart, {0}), std::vector<std::size_t>{1}); // the slot freed
    EXPECT_EQ(sets.region("EM_B_x").data, memory);
    expect_values(sets, 0, 0);
    expect_values(sets, 1, 5);
    expect_values(sets, 2, 2);

    // two more than fit: everything packed in memory grown to fit
    apart.layout(std::vector{layout(0, 0, 10), layout(0, 0, 14)});
    fill(apart, 0, 6);
    fill(apart, 1, 7);
    EXPECT_EQ(sets.take(apart, {0, 1}), (std::vector<std::size_t>{3, 4}));
    EXPECT_NE(sets.region("EM_B_x").data, memory);
    for (auto const& [slot, as] : {std::pair{0, 0}, {1, 5}, {2, 2}, {3, 6}, {4, 7}})
        expect_values(sets, slot, as);
    std::vector const layouts{layout(0, 0, 10), layout(0, 0, 9), layout(0, 10, 10),
                              layout(0, 0, 10), layout(0, 0, 14)};
    expect_laid_out(sets, {0, 1, 2, 3, 4}, [&](auto const p) { return layouts[p]; });
}

TEST(LevelSets, packed_in_place_when_the_live_fit)
{
    Sets sets{{em()}}, apart{{em()}};
    sets.layout(
        std::vector{layout(0, 0, 10), layout(10, 0, 10), layout(0, 10, 10), layout(10, 10, 10)});
    for (std::size_t p = 0; p < 4; ++p)
        fill(sets, p, p);
    auto const capacity = sets.capacity();
    auto const* memory  = sets.region("EM_B_x").data;

    // two freed apart, an incoming larger than either's space: 1 and 3 packed down, the
    //  incoming after them, in the same memory
    apart.layout(std::vector{layout(0, 0, 12)});
    fill(apart, 0, 7);
    sets.free(0);
    sets.free(2);
    EXPECT_EQ(sets.take(apart, {0}), std::vector<std::size_t>{0});
    EXPECT_EQ(sets.capacity(), capacity);
    EXPECT_EQ(sets.region("EM_B_x").data, memory);
    EXPECT_EQ(sets.slice("EM_B_x", 1).data, memory); // packed down
    expect_values(sets, 0, 7);
    expect_values(sets, 1, 1);
    expect_values(sets, 3, 3);
    std::vector const layouts{layout(0, 0, 12), layout(0, 0, 10), {}, layout(0, 0, 10)};
    expect_laid_out(sets, {0, 1, 3}, [&](auto const p) { return layouts[p]; });
}

TEST(LevelSets, fields_by_name)
{
    Sets sets{model()};
    std::vector const layouts{layout(0, 0, 10), layout(10, 0, 10)};
    sets.layout(layouts);

    for (auto const* name : {"EM_B_x", "EM_E_z", "J_y", "rho"})
    {
        ASSERT_TRUE(sets.has(name)) << name;
        auto const w     = sets.where(name);
        auto const& spec = sets.specs()[w.set].fields[w.field];
        EXPECT_EQ(spec.name, name);
        for (std::size_t p = 0; p < layouts.size(); ++p)
            EXPECT_EQ(sets.slice(name, p).size, values(layouts[p], spec.qty));
    }
    EXPECT_FALSE(sets.has("EM_B0_x"));
    EXPECT_THROW(std::ignore = sets.where("nothing"), std::runtime_error);
    // a field in two sets is refused
    EXPECT_THROW((Sets{{em(), em()}}), std::runtime_error);
}

TEST(LevelSets, tiled_each_tile_a_span_of_its_patch_s)
{
    using TiledSets = LevelSets<LevelSetsOptions{.dim = 2, .tiled = true}, Scalar>;
    using Grid_t    = damn::core::Grid<damn::core::NdArrayVector<2, double>, Scalar>;
    using Basic_t   = damn::core::basic::Field<damn::core::FieldOpts<Scalar, double>{
        2, damn::AllocatorMode::CPU}>;
    using Tiles_t   = damn::core::GridTileSet<Layout_t, Grid_t, Basic_t>;
    static_assert(std::is_same_v<TiledSets::Spans, mkn::kul::NestedSpanSet<double, 2>>);

    TiledSets sets{{em()}};
    std::vector const layouts{layout(0, 0, 25), layout(25, 0, 16)};
    sets.layout(layouts);
    for (std::size_t p = 0; p < layouts.size(); ++p)
    {
        ASSERT_GT(sets.tiles(p).size(), 1u);
        for (auto const& field : em().fields)
        {
            auto const c      = client::centering<2>(field.qty);
            auto const region = sets.region(field.name);
            auto const slice  = sets.slice(field.name, p);
            EXPECT_EQ(slice.size, Tiles_t::values(layouts[p], field.qty)); // its tile set's
            // each tile its values (ghosts, primal nodes), aligned, after the one before, the
            //  first where the patch starts
            auto const spans = sets.spans(field.name);
            auto const node  = sets.node(p, c);
            EXPECT_EQ(spans.at(node, 0).data(), slice.data);
            double const* end = slice.data;
            for (std::size_t t = 0; t < sets.tiles(p).size(); ++t)
            {
                auto const tile = spans.at(node, t);
                EXPECT_EQ(tile.size(),
                          damn::core::tile_shape(sets.tiles(p)[t], c, Layout_t::ghost_width,
                                                 damn::core::TilePadding{})
                              .values());
                EXPECT_TRUE(aligned(tile.data()));
                EXPECT_GE(tile.data(), end);
                end = tile.data() + tile.size();
                EXPECT_LE(end, slice.data + slice.size);
            }
            EXPECT_GE(slice.data, region.data);
        }
    }
}

TEST(LevelSets, tiled_each_patch_its_own_tiling)
{
    using TiledSets = LevelSets<LevelSetsOptions{.dim = 2, .tiled = true}, Scalar>;
    using Grid_t    = damn::core::Grid<damn::core::NdArrayVector<2, double>, Scalar>;
    using Basic_t   = damn::core::basic::Field<damn::core::FieldOpts<Scalar, double>{
        2, damn::AllocatorMode::CPU}>;
    using Tiles_t   = damn::core::GridTileSet<Layout_t, Grid_t, Basic_t>;
    using damn::core::TilingMode;
    auto const one  = damn::core::TilingSpec::of<TilingMode::count>({.counts = {1, 1, 1}});
    auto const four = damn::core::TilingSpec::of<TilingMode::count>({.counts = {2, 2, 1}});

    std::vector layouts{layout(0, 0, 16), layout(16, 0, 16)};
    layouts[0].tiling = &one;
    layouts[1].tiling = &four;
    TiledSets sets{{Set{"rho", OnRegrid::move}.scalar("rho", Scalar::rho)}};
    sets.layout(layouts);
    EXPECT_EQ(sets.tiles(0).size(), 1u);
    EXPECT_EQ(sets.tiles(1).size(), 4u);
    for (std::size_t p = 0; p < layouts.size(); ++p) // as large as the patch's tile set
        EXPECT_EQ(sets.slice("rho", p).size, Tiles_t::values(layouts[p], Scalar::rho)) << p;
}

TEST(LevelSets, per_patch_stores_slot_for_slot_each_of_its_own_type)
{
    // two stores of their own types beside the fields (a model's particle arrays per species)
    using Ints     = client::SlotValues<int>;
    using Floats   = client::SlotValues<float>;
    using Stored   = LevelSets<untiled, Scalar, Ints, Floats>;
    auto const set = [](Stored& sets, std::size_t const slot, int const v) {
        sets.store<0>().slots.at(slot) = std::vector<int>{v};
        sets.store<1>().slots.at(slot) = std::vector<float>{static_cast<float>(v) + .5f};
    };
    static_assert(Stored::n_stores == 2 and std::is_same_v<Stored::Store_t<1>, Floats>);
    static_assert(Sets::n_stores == 0);

    Stored sets{{em()}, Ints{}, Floats{}}, apart{{em()}, Ints{}, Floats{}};
    sets.layout(std::vector{layout(0, 0, 10), layout(10, 0, 10), layout(0, 10, 10)});
    std::size_t n = 0;
    sets.for_each_store([&](auto const s, auto& store) {
        EXPECT_EQ(s(), n++);
        EXPECT_EQ(store.slots.size(), 3u); // a slot a patch, unmade
    });
    EXPECT_EQ(n, 2u);
    for (std::size_t slot = 0; slot < 3; ++slot)
        set(sets, slot, static_cast<int>(slot));

    // a slot freed: every store's; a patch placed: its slot unmade until it makes its own
    sets.free(2);
    EXPECT_FALSE(sets.store<0>().slots[2] or sets.store<1>().slots[2]);
    auto const placed = sets.place(std::vector{layout(0, 0, 4), layout(0, 0, 4)});
    ASSERT_TRUE(placed);
    EXPECT_EQ(sets.store<1>().slots.size(), 4u);
    EXPECT_EQ(sets.store<0>().slots[0], std::vector<int>{0}); // the others kept

    // a patch taken in from sets apart brings every store's values
    apart.layout(std::vector{layout(0, 0, 8)});
    set(apart, 0, 7);
    sets.free(0);
    EXPECT_EQ(sets.take(apart, {0}), std::vector<std::size_t>{0});
    EXPECT_EQ(sets.store<0>().slots[0], std::vector<int>{7});
    EXPECT_EQ(sets.store<1>().slots[0], std::vector<float>{7.5f});
    EXPECT_FALSE(apart.store<0>().slots[0] or apart.store<1>().slots[0]);
}

TEST(LevelSets, a_relayout_that_throws_leaves_the_sets_as_they_were)
{
    using Capped = LevelSets<untiled, Scalar, client::SlotValues<int>, client::CappedSlots>;
    std::vector const two{layout(0, 0, 8), layout(8, 0, 8)};
    Capped sets{{em()}, {}, client::CappedSlots{{}, 2}};
    sets.layout(two);
    auto const capacity         = sets.capacity();
    auto const* memory          = sets.region("EM_B_x").data;
    auto const expect_as_it_was = [&] {
        EXPECT_EQ(sets.slots(), 2u);
        EXPECT_EQ(sets.capacity(), capacity);
        EXPECT_EQ(sets.region("EM_B_x").data, memory);
        EXPECT_EQ(sets.store<0>().slots.size(), 2u); // the store resized before put back
        EXPECT_EQ(sets.store<1>().slots.size(), 2u);
        expect_laid_out(sets, two);
    };

    EXPECT_THROW(sets.layout(std::vector{layout(0, 0, 16), layout(16, 0, 16), layout(0, 16, 16)}),
                 std::bad_alloc);
    expect_as_it_was();

    Capped apart{{em()}, {}, client::CappedSlots{{}, 1}};
    apart.layout(std::vector{layout(0, 0, 16)});
    apart.store<1>().slots.at(0) = std::vector<int>{7};
    EXPECT_THROW(std::ignore = sets.take(apart, {0}), std::bad_alloc);
    expect_as_it_was();
    EXPECT_EQ(apart.store<1>().slots.at(0), std::vector<int>{7}); // still apart
}

} // namespace damn::amr


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
