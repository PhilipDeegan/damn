// expected values worked out by hand: a 10 x 8 cell patch away from the origin
#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/coordinates.hpp"
#include "damn/core/geometry/point.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace client
{
// a client's quantity, its centering found by ADL
enum class Qty : std::uint8_t { face_x, node };

template<std::size_t dim>
constexpr damn::core::Centerings<dim> centering(Qty const q)
{
    damn::core::Centerings<dim> c{};
    c.fill(q == Qty::node ? damn::core::Centering::primal : damn::core::Centering::dual);
    if (q == Qty::face_x)
        c[0] = damn::core::Centering::primal;
    return c;
}

// a field carrying one
struct FaceField
{
    auto physicalQuantity() const { return Qty::face_x; }
};
} // namespace client


namespace damn::core
{
namespace
{
    auto constexpr P = Centering::primal;
    auto constexpr D = Centering::dual;

    struct Options
    {
        std::size_t dimension;
        std::uint32_t field_ghost_width;
    };
    using Layout_t = PatchLayout<Options{2, 2}>;
    static_assert(IsPatchLayout<Layout_t>);
    static_assert(cell_count(Layout_t{Box<int, 2>{{5, -3}, {14, 4}}, {0.1, 0.2}, {}, 1})
                  == std::array<std::uint32_t, 2>{10, 8});

    template<typename T>
    auto box(std::array<T, 2> const& lower, std::array<T, 2> const& upper)
    {
        return Box<T, 2>{lower, upper};
    }

    template<typename T>
    auto point(std::array<T, 2> const& p)
    {
        return Point<T, 2>{p};
    }
} // namespace

class PatchLayout2D : public ::testing::Test
{
protected:
    Layout_t const L{box<int>({5, -3}, {14, 4}), {0.1, 0.2}, {0.5, -0.6}, 1};
};

TEST_F(PatchLayout2D, centeringFromAQuantityAFieldOrACentering)
{
    EXPECT_EQ(centering(L, client::Qty::face_x), (Centerings<2>{P, D}));
    EXPECT_EQ(centering(L, client::FaceField{}), (Centerings<2>{P, D}));
    EXPECT_EQ(centering(L, client::Qty::node), (Centerings<2>{P, P}));
    EXPECT_EQ(centering(L, Centerings<2>{D, P}), (Centerings<2>{D, P}));
    EXPECT_EQ(components_centering<2>(std::array{client::Qty::face_x, client::Qty::node}),
              (std::array{Centerings<2>{P, D}, Centerings<2>{P, P}}));
}

TEST_F(PatchLayout2D, sizesAndBoxes)
{
    auto const q = client::Qty::face_x;
    EXPECT_EQ(cell_count(L), (std::array<std::uint32_t, 2>{10, 8}));
    EXPECT_EQ(physical_nodes(L, q), (std::array<std::uint32_t, 2>{11, 8}));
    EXPECT_EQ(alloc_shape(L, client::FaceField{}), (std::array<std::uint32_t, 2>{15, 12}));
    EXPECT_EQ(alloc_shape(L, client::Qty::node), (std::array<std::uint32_t, 2>{15, 13}));
    EXPECT_EQ(domain_box(L, q), (box<std::uint32_t>({2, 2}, {12, 9})));
    EXPECT_EQ(ghost_box(L, q), (box<std::uint32_t>({0, 0}, {14, 11})));
    EXPECT_EQ(centered_box(L, q), (box<int>({5, -3}, {15, 4})));
    EXPECT_EQ(centered_ghost_box(L, q), (box<int>({3, -5}, {17, 6})));
}

TEST_F(PatchLayout2D, indexSpaces)
{
    auto const q = client::Qty::face_x;
    EXPECT_EQ(to_local(L, point<int>({5, -3})), (point<std::uint32_t>({2, 2})));
    EXPECT_EQ(to_amr(L, point<std::uint32_t>({14, 11})), (point<int>({17, 6})));
    EXPECT_EQ(to_local(L, centered_ghost_box(L, q)), ghost_box(L, q));

    std::size_t n_points = 0;
    for_each_amr_local(L, centered_box(L, q), [&](auto const& amr, auto const& lcl) {
        EXPECT_EQ(to_local(L, amr), lcl);
        ++n_points;
    });
    EXPECT_EQ(n_points, 11u * 8u);
}

TEST_F(PatchLayout2D, physicalSpace)
{
    auto const x = coordinate(L, client::Qty::face_x, point<int>({3, -2}));
    EXPECT_DOUBLE_EQ(x[0], 0.3);
    EXPECT_DOUBLE_EQ(x[1], -0.3);
    EXPECT_DOUBLE_EQ(cell_center(L, point<int>({3, -2}))[0], 0.35);
    EXPECT_DOUBLE_EQ(cell_volume(L), 0.02);
    EXPECT_DOUBLE_EQ(inverse_mesh_size(L)[1], 5.0);
}

TEST_F(PatchLayout2D, subLayout)
{
    auto const sub = sub_layout(L, box<int>({7, 0}, {9, 3}));
    EXPECT_EQ(sub.cells, (box<int>({7, 0}, {9, 3})));
    EXPECT_EQ(sub.level, 1);
    EXPECT_DOUBLE_EQ(sub.origin[0], 0.7);
    EXPECT_NEAR(sub.origin[1], 0.0, 1e-15);
    EXPECT_EQ(alloc_shape(sub, client::Qty::face_x), (std::array<std::uint32_t, 2>{8, 8}));
}

TEST(PatchLayout, positionsFromTheOrigin)
{
    Layout_t const L{box<int>({0, 0}, {9, 9}), {0.1, 0.1}, {10., 20.}, 0};
    EXPECT_DOUBLE_EQ(coordinate(L, client::Qty::node, point<int>({0, 0}))[0], 10.);
    EXPECT_DOUBLE_EQ(cell_center(L, point<int>({0, 0}))[1], 20.05);
    auto const sub = sub_layout(L, box<int>({2, 0}, {9, 9}));
    EXPECT_DOUBLE_EQ(sub.origin[0], 10.2);
    EXPECT_DOUBLE_EQ(sub_layout(L, L.cells).origin[1], 20.);
    EXPECT_DOUBLE_EQ(coordinate(sub, client::Qty::node, point<int>({2, 0}))[0], 10.2);
}

TEST_F(PatchLayout2D, tilingDefaultsToDamns)
{
    EXPECT_EQ(tiling_of(L).mode, default_tiling().mode);
}

TEST(Coordinates, everyPointOfABoxInOrder)
{
    auto const cv
        = coordinate_vectors(std::array{.5, .25}, box<int>({0, 0}, {1, 2}), Centerings<2>{P, D});
    ASSERT_EQ(cv.size(), 6u);
    EXPECT_EQ(cv.points.front(), (point<int>({0, 0})));
    EXPECT_EQ(cv.points.back(), (point<int>({1, 2})));
    EXPECT_DOUBLE_EQ(cv.xyz[0].back(), .5);
    EXPECT_DOUBLE_EQ(cv.xyz[1].back(), .625); // dual: half a cell up
    EXPECT_EQ(cv.spans()[1].size(), 6u);
}
} // namespace damn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
