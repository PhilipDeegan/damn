// damn builds and works on its own, without plamn

#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/memory/scratch.hpp"
#include "damn/core/vector.hpp"
#include "damn/damn_core.hpp"

#include "tst/damn/core/geometry/test_box_fixtures.hpp"

#include "mkn/kul/dao/fn.hpp"
#include "mkn/kul/limits.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

namespace damn::core
{

TEST(DamnCore, neighbour_boxes_touch_middle)
{
    auto const [middle, neighbours] = get_some_boxes();
    EXPECT_EQ(neighbours.size(), 26u);
    for (auto const& nbr : neighbours)
    {
        EXPECT_FALSE(middle * nbr);
        EXPECT_TRUE(grow(middle, 1) * nbr);
    }
}

TEST(DamnCore, box_remove_is_disjoint_and_ordered)
{
    using Box2     = Box<int, 2>;
    auto const box = [](int x0, int y0, int x1, int y1) {
        return Box2{Point<int, 2>{x0, y0}, Point<int, 2>{x1, y1}};
    };
    auto const pieces = box(0, 0, 9, 9).remove(box(3, 4, 5, 6));
    // x below, x above, then y below, y above narrowed to x 3..5
    std::vector<Box2> const expected{box(0, 0, 2, 9), box(6, 0, 9, 9), box(3, 0, 5, 3),
                                     box(3, 7, 5, 9)};
    EXPECT_EQ(std::vector<Box2>(pieces.begin(), pieces.end()), expected);
    auto const apart = box(0, 0, 1, 1).remove(box(5, 5, 6, 6));
    ASSERT_EQ(apart.size(), 1u);
    EXPECT_EQ(apart[0], box(0, 0, 1, 1));
    EXPECT_TRUE(box(2, 2, 3, 3).remove(box(0, 0, 9, 9)).empty());
}

// a box less cuts one after another: the same pieces, in the same order, as removing each cut
//  from every piece left by the ones before it; every point once
TEST(DamnCore, box_for_each_remaining_is_removing_in_turn)
{
    using Box3     = Box<int, 3>;
    auto const box = [](int x0, int y0, int z0, int x1, int y1, int z1) {
        return Box3{Point<int, 3>{x0, y0, z0}, Point<int, 3>{x1, y1, z1}};
    };
    auto const whole = box(0, 0, 0, 9, 9, 9);
    std::vector<Box3> const cuts{box(2, 2, 2, 4, 4, 4), box(30, 30, 30, 31, 31, 31),
                                 box(3, 0, 3, 7, 5, 8), box(-5, 8, -5, 1, 20, 20),
                                 box(0, 0, 0, 9, 1, 1)};
    std::vector<Box3> in_turn{whole};
    for (auto const& cut : cuts)
    {
        std::vector<Box3> left;
        for (auto const& b : in_turn)
            for (auto const& piece : b.remove(cut))
                left.push_back(piece);
        in_turn = std::move(left);
    }
    std::vector<Box3> pieces;
    EXPECT_TRUE(for_each_remaining(whole, cuts, [&](auto const& p) { pieces.push_back(p); }));
    EXPECT_EQ(pieces, in_turn);

    std::size_t points = 0;
    for_each_point(whole, [&](auto const& p) {
        auto const in = [&](auto const& boxes) {
            return std::count_if(boxes.begin(), boxes.end(),
                                 [&](auto const& b) { return isIn(p, b); });
        };
        EXPECT_EQ(in(pieces), in(cuts) == 0 ? 1 : 0);
        points += in(pieces);
    });
    std::size_t sum = 0;
    for (auto const& p : pieces)
        sum += p.size();
    EXPECT_EQ(points, sum);

    // cuts through a projection, and stopping at the first piece
    std::size_t seen = 0;
    EXPECT_FALSE(for_each_remaining(
        whole, std::vector<std::size_t>{0, 2}, [&](auto const&) { return ++seen < 1; },
        [&](std::size_t const k) { return cuts[k]; }));
    EXPECT_EQ(seen, 1u);
    EXPECT_TRUE(for_each_remaining(box(2, 2, 2, 3, 3, 3), cuts,
                                   [](auto const&) { ADD_FAILURE() << "inside a cut"; }));
}

// a piece through many cuts, one cell off it each (frames past those on the stack): its last
//  cell, the stack's use bounded however many
TEST(DamnCore, box_for_each_remaining_through_many_cuts)
{
    using Box1          = Box<int, 1>;
    int constexpr cells = 100'000;
    std::vector<Box1> cuts;
    for (int i = 0; i < cells; ++i)
        cuts.push_back({Point<int, 1>{i}, Point<int, 1>{i}});
    std::vector<Box1> pieces;
    for_each_remaining(Box1{Point<int, 1>{0}, Point<int, 1>{cells}}, cuts,
                       [&](auto const& p) { pieces.push_back(p); });
    ASSERT_EQ(pieces.size(), 1u);
    EXPECT_EQ(pieces[0], (Box1{Point<int, 1>{cells}, Point<int, 1>{cells}}));
}

TEST(DamnCore, ndarray_vector_shape_and_zero)
{
    NdArrayVector<3, double> arr{std::array<std::uint32_t, 3>{2, 3, 4}};
    EXPECT_EQ(arr.size(), 24u);
    for (auto& v : arr)
        v = 1;
    arr.zero();
    for (auto const& v : arr)
        EXPECT_EQ(v, 0);
}

// each allocation spec: growing past the capacity keeps the values (a regrow: a new buffer, a
//  device copy for device memory), copies between specs and copy construction keep them too
template<typename V>
void check_vector_spec()
{
    V a(4, 1.);
    for (std::size_t i = 0; i < 4; ++i)
        a[i] = static_cast<double>(i);
    a.resize(100);
    EXPECT_EQ(a.size(), 100u);
    a.reserve(1000);
    EXPECT_GE(a.capacity(), 1000u);
    EXPECT_EQ(a.size(), 100u);

    damn::Vector<double> host;
    host.copy_from(a);
    V const b{a};
    V c;
    c.copy_from(host);
    V d(2);
    d = a;
    EXPECT_GE(host.capacity(), a.capacity()); // copies keep the capacity
    EXPECT_GE(b.capacity(), a.capacity());
    EXPECT_GE(d.capacity(), a.capacity());
    EXPECT_EQ(d.size(), a.size());
    for (std::size_t i = 0; i < 4; ++i)
    {
        EXPECT_EQ(a[i], static_cast<double>(i));
        EXPECT_EQ(host[i], static_cast<double>(i));
        EXPECT_EQ(b[i], static_cast<double>(i));
        EXPECT_EQ(c[i], static_cast<double>(i));
        EXPECT_EQ(d[i], static_cast<double>(i));
    }

    a.fill(3.);
    EXPECT_EQ(a[99], 3.);
}

// host copies copy construct (types without a default constructor or copy assignment), as
//  std::vector's copy
struct CopyOnly
{
    explicit CopyOnly(int const i_)
        : i{i_}
    {
    }
    CopyOnly(CopyOnly const&)            = default;
    CopyOnly& operator=(CopyOnly const&) = delete;
    int i;
};

template<typename V>
void check_copies_construct()
{
    V a;
    a.emplace_back(1);
    a.emplace_back(2);
    V const b{a};
    EXPECT_EQ(b.size(), 2u);
    EXPECT_EQ(b[1].i, 2);
}

// also in device memory: element copies on the host, a device copy is for trivially copyable
//  values only
struct NotTrivial : CopyOnly
{
    using CopyOnly::CopyOnly;
    NotTrivial(NotTrivial const& that)
        : CopyOnly{that.i}
    {
    }
};

TEST(DamnCore, vector_copies_construct)
{
    check_copies_construct<damn::Vector<CopyOnly>>();
    check_copies_construct<damn::Vector<NotTrivial>>();
#if DAMN_HAVE_MKN_GPU
    check_copies_construct<damn::Vector<NotTrivial, damn::Allocators::device>>();
#endif
}

// after period uses under its percentile, capacity drops to realloc_to of itself
TEST(DamnCore, minimizing_vector_shrinks)
{
    damn::MinimizingVector<double> m;
    m.get(1000);
    auto const big = m.capacity();
    for (std::size_t i = 0; i < m.period; ++i)
        m.get(10);
    EXPECT_LT(m.capacity(), big);
    EXPECT_EQ(m.size(), 10u);
}

TEST(DamnCore, scratch_gives_its_slot_back_when_it_cannot_grow)
{
    using Slots      = damn::core::detail::ScratchSlots<damn::MinimizingVector<double>>;
    auto const depth = Slots::mine().depth;
    EXPECT_ANY_THROW(damn::core::Scratch<double>{mkn::kul::max_v<std::size_t>});
    EXPECT_EQ(Slots::mine().depth, depth);
    {
        damn::core::Scratch<double> s{8};
        EXPECT_EQ(Slots::mine().depth, depth + 1);
    }
    EXPECT_EQ(Slots::mine().depth, depth);
}

TEST(DamnCore, vector_specs)
{
    check_vector_spec<damn::Vector<double>>();
    check_vector_spec<damn::Vector<double, damn::Allocators::aligned>>();
    check_vector_spec<damn::Vector<double, damn::AllocationSpec{damn::Allocators::cpu, false}>>();
#if DAMN_HAVE_MKN_GPU
    check_vector_spec<damn::Vector<double, damn::Allocators::device>>();
    check_vector_spec<
        damn::Vector<double, damn::AllocationSpec{damn::Allocators::device, false}>>();
#endif
}

// AllocatedBytes counts a buffer's bytes while it lives, also one grown through constructing()
template<damn::AllocationSpec spec>
void check_allocated_bytes()
{
    using Bytes       = damn::AllocatedBytes<spec.type>;
    auto const before = Bytes::get();
    {
        damn::Vector<double, spec> v;
        v.constructing().push_back(1);
        EXPECT_GE(Bytes::get(), before + sizeof(double));
        v.resize(1000);
        EXPECT_GE(Bytes::get(), before + 1000 * sizeof(double));
    }
    EXPECT_EQ(Bytes::get(), before);
}

TEST(DamnCore, allocated_bytes)
{
    check_allocated_bytes<damn::AllocationSpec{damn::Allocators::cpu, false}>();
    check_allocated_bytes<damn::AllocationSpec{damn::Allocators::aligned}>();
    check_allocated_bytes<damn::AllocationSpec{damn::Allocators::aligned, false}>();
#if DAMN_HAVE_MKN_GPU
    check_allocated_bytes<damn::AllocationSpec{damn::Allocators::device}>();
    check_allocated_bytes<damn::AllocationSpec{damn::Allocators::device, false}>();
#endif
}

// regrows (past the capacity: a new buffer, a device copy for managed memory) keep the values,
//  every column at once with resize_columns
template<typename V>
void check_regrows_keep_values()
{
    V a(4), b(4);
    for (std::size_t i = 0; i < 4; ++i)
        a[i] = static_cast<double>(i), b[i] = static_cast<double>(10 + i);
    damn::resize_columns(100, /*copy=*/true, a, b);
    EXPECT_EQ(a.size(), 100u);
    EXPECT_EQ(b.size(), 100u);
    a.reserve(1000);
    EXPECT_GE(a.capacity(), 1000u);
    EXPECT_EQ(a.size(), 100u);
    b.resize(500);
    for (std::size_t i = 0; i < 4; ++i)
    {
        EXPECT_EQ(a[i], static_cast<double>(i));
        EXPECT_EQ(b[i], static_cast<double>(10 + i));
    }
}

TEST(DamnCore, regrows_keep_values)
{
    check_regrows_keep_values<damn::Vector<double>>();
    check_regrows_keep_values<damn::Vector<double, damn::Allocators::aligned>>();
#if DAMN_HAVE_MKN_GPU
    check_regrows_keep_values<
        damn::Vector<double, damn::AllocationSpec{damn::Allocators::device, false}>>();
    check_regrows_keep_values<damn::Vector<double, damn::Allocators::device>>();
#endif
}

// fills of raw memory as its spec: the first n set, the one after untouched (zero: a memset on
//  the device, else a kernel)
template<AllocationSpec spec>
void check_mem_fills()
{
    for (double const val : {0.0, 1.5})
        for (bool const async : {false, true})
        {
            damn::Vector<double, spec> v(101, 7.0);
            if (async)
            {
                mem::fill_async<spec>(v.data(), 100, val);
                DAMN_WITH_MKN_GPU(mkn::gpu::sync());
            }
            else
                mem::fill<spec>(v.data(), 100, val);
            for (std::size_t i = 0; i < 100; ++i)
                EXPECT_EQ(v[i], val);
            EXPECT_EQ(v[100], 7.0);
        }
}

TEST(DamnCore, mem_fills)
{
    check_mem_fills<damn::Allocators::cpu>();
    check_mem_fills<damn::Allocators::aligned>();
#if DAMN_HAVE_MKN_GPU
    check_mem_fills<damn::AllocationSpec{damn::Allocators::device, false}>();
    check_mem_fills<damn::Allocators::device>();
#endif
}

} // namespace damn::core

// DAMN_DEBUG_DO: on unless NDEBUG; DAMN_SUPER_DEBUG_DO: only with -DDAMN_SUPER_DEBUG
TEST(DamnCore, debug_do_switches)
{
    int light = 0, heavy = 0;
    DAMN_DEBUG_DO(++light);
    DAMN_SUPER_DEBUG_DO(++heavy);
    EXPECT_EQ(light, DAMN_DEBUG);
    EXPECT_EQ(heavy, DAMN_SUPER_DEBUG);
}

// MKN_KUL_DAO_FN as damn uses it: the DAO a class template, its template arguments deduced from
//  the arguments, trailing members defaulted, and the DAO itself still accepted
namespace damn::test
{
template<std::size_t dim>
struct Scaled
{
    std::array<int, dim> const& values;
    int factor = 2;
};

template<std::size_t dim>
std::array<int, dim> scaled(Scaled<dim> const& in)
{
    auto out = in.values;
    for (auto& v : out)
        v *= in.factor;
    return out;
}

MKN_KUL_DAO_FN([[nodiscard]] inline decltype(auto), scaled, Scaled)

// no return value: the overload returns void too
template<std::size_t dim>
void scale(Scaled<dim> const& in, std::array<int, dim>& out)
{
    out = scaled(in);
}
template<std::size_t dim>
struct ScaleInto
{
    Scaled<dim> in;
    std::array<int, dim>& out;
};
template<std::size_t dim>
void scale_into(ScaleInto<dim> const& s)
{
    scale(s.in, s.out);
}
MKN_KUL_DAO_FN(inline void, scale_into, ScaleInto)
} // namespace damn::test

TEST(DamnCore, dao_fn_builds_the_dao_from_arguments)
{
    std::array const v{1, 2, 3};
    EXPECT_EQ(damn::test::scaled(v), (std::array{2, 4, 6}));    // factor defaulted, dim 3
    EXPECT_EQ(damn::test::scaled(v, 3), (std::array{3, 6, 9})); // factor given
    EXPECT_EQ(damn::test::scaled(damn::test::Scaled{v, 4}), (std::array{4, 8, 12})); // the DAO
    std::array const w{5, 6};
    EXPECT_EQ(damn::test::scaled(w), (std::array{10, 12})); // dim 2 from the same overload

    std::array<int, 3> out{};
    static_assert(std::is_void_v<decltype(damn::test::scale_into(damn::test::Scaled{v}, out))>);
    damn::test::scale_into(damn::test::Scaled{v, 5}, out);
    EXPECT_EQ(out, (std::array{5, 10, 15}));
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
