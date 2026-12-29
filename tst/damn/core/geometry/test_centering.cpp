// expected values worked out by hand
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/centered_box.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"

#include "damn/amr/cartesian/yee.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace client
{
// a client's quantity and a field carrying it, with only centering.hpp seen
enum class Qty : std::uint8_t { face_x };

template<std::size_t dim>
constexpr damn::core::Centerings<dim> centering(Qty)
{
    damn::core::Centerings<dim> c{};
    c.fill(damn::core::Centering::dual);
    c[0] = damn::core::Centering::primal;
    return c;
}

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

    template<typename T, std::size_t dim>
    auto box(std::array<T, dim> const& lower, std::array<T, dim> const& upper)
    {
        return Box<T, dim>{lower, upper};
    }

    template<typename T, std::size_t dim>
    auto point(std::array<T, dim> const& p)
    {
        return Point<T, dim>{p};
    }

    // n cells, gw ghosts, per direction
    std::uint32_t constexpr n  = 10;
    std::uint32_t constexpr gw = 2;
} // namespace


// local index space: ghosts included, 0 on the first ghost node
// primal: n + 1 domain nodes, dual: n
static_assert(physical_start(gw) == 2);
static_assert(physical_end(P, n, gw) == 12);
static_assert(physical_end(D, n, gw) == 11);
static_assert(ghost_end(P, n, gw) == 14);
static_assert(ghost_end(D, n, gw) == 13);

static_assert(flip(P) == D && flip(D) == P);

// the extents at compile time too
constexpr Box<int, 2> constant_cells{{5, -3}, {14, 4}};
constexpr Centerings<2> constant_c{P, D};
static_assert(physical_nodes(constant_cells, constant_c) == std::array<std::uint32_t, 2>{11, 8});
static_assert(alloc_shape(constant_cells, constant_c, gw) == std::array<std::uint32_t, 2>{15, 12});
static_assert(local_domain_box(constant_cells, constant_c, gw).upper[1] == 9);
static_assert(local_ghost_box(constant_cells, constant_c, gw).upper[0] == 14);
static_assert(centered_ghost_box(constant_cells, constant_c, gw).lower[1] == -5);


TEST(Centering, nodeCountsAndAllocShape1D)
{
    auto const cells = box<int, 1>({0}, {9});
    EXPECT_EQ(physical_nodes(cells, {P}), (std::array<std::uint32_t, 1>{11}));
    EXPECT_EQ(physical_nodes(cells, {D}), (std::array<std::uint32_t, 1>{10}));
    EXPECT_EQ(alloc_shape(cells, {P}, gw), (std::array<std::uint32_t, 1>{15}));
    EXPECT_EQ(alloc_shape(cells, {D}, gw), (std::array<std::uint32_t, 1>{14}));
    EXPECT_EQ(alloc_shape(cells, {P}, 0), (std::array<std::uint32_t, 1>{11}));
}


// a patch away from the origin, a negative lower bound, (primal, dual)
class Centering2D : public ::testing::Test
{
protected:
    Box<int, 2> const cells = box<int, 2>({5, -3}, {14, 4}); // 10 x 8 cells
    Centerings<2> const c{P, D};
};

TEST_F(Centering2D, allocShape)
{
    EXPECT_EQ(physical_nodes(cells, c), (std::array<std::uint32_t, 2>{11, 8}));
    EXPECT_EQ(alloc_shape(cells, c, gw), (std::array<std::uint32_t, 2>{15, 12}));
}

TEST_F(Centering2D, localBoxes)
{
    EXPECT_EQ(local_domain_box(cells, c, gw), (box<std::uint32_t, 2>({2, 2}, {12, 9})));
    EXPECT_EQ(local_ghost_box(cells, c, gw), (box<std::uint32_t, 2>({0, 0}, {14, 11})));
}

TEST_F(Centering2D, amrBoxes)
{
    EXPECT_EQ(centered_box(cells, c), (box<int, 2>({5, -3}, {15, 4})));
    EXPECT_EQ(centered_ghost_box(cells, c, gw), (box<int, 2>({3, -5}, {17, 6})));
}

TEST_F(Centering2D, amrLocalConversions)
{
    EXPECT_EQ(amr_to_local(cells, point<int, 2>({5, -3}), gw), (point<std::uint32_t, 2>({2, 2})));
    EXPECT_EQ(amr_to_local(cells, point<int, 2>({3, -5}), gw), (point<std::uint32_t, 2>({0, 0})));
    EXPECT_EQ(local_to_amr(cells, point<std::uint32_t, 2>({14, 11}), gw), (point<int, 2>({17, 6})));

    // the ghost box is the same box in both index spaces
    EXPECT_EQ(amr_to_local(cells, centered_ghost_box(cells, c, gw), gw),
              local_ghost_box(cells, c, gw));
    EXPECT_EQ(local_to_amr(cells, local_ghost_box(cells, c, gw), gw),
              centered_ghost_box(cells, c, gw));
}

TEST_F(Centering2D, coordinates)
{
    std::array<double, 2> const dx{0.1, 0.2};
    auto const amr = point<int, 2>({3, -2});

    auto const x = coordinate(dx, amr, c); // primal on the node, dual half a cell up
    EXPECT_DOUBLE_EQ(x[0], 0.3);
    EXPECT_DOUBLE_EQ(x[1], -0.3);

    auto const cc = cell_center(dx, amr);
    EXPECT_DOUBLE_EQ(cc[0], 0.35);
    EXPECT_DOUBLE_EQ(cc[1], -0.3);
    EXPECT_DOUBLE_EQ(cell_volume(dx), 0.02);
}

TEST_F(Centering2D, nextPrevious)
{
    auto const p = point<int, 2>({3, -2});
    EXPECT_EQ(next<0>(p), (point<int, 2>({4, -2})));
    EXPECT_EQ(previous<1>(p), (point<int, 2>({3, -3})));
}


TEST(Centering, ofTheComponentsOfAQuantityCarrier)
{
    auto const c = components_centering<2>(std::array{client::FaceField{}, client::FaceField{}});
    EXPECT_EQ(c[1], (Centerings<2>{P, D}));
}

TEST(Centering, yee)
{
    namespace yee = amr::cartesian::yee;
    static_assert(yee::node() == Centerings<3>{P, P, P});
    static_assert(yee::cell() == Centerings<3>{D, D, D});
    static_assert(yee::face(0) == Centerings<3>{P, D, D});
    static_assert(yee::face(1) == Centerings<3>{D, P, D});
    static_assert(yee::face(2) == Centerings<3>{D, D, P});
    static_assert(yee::edge(0) == Centerings<3>{D, P, P});
    static_assert(yee::edge(1) == Centerings<3>{P, D, P});
    static_assert(yee::edge(2) == Centerings<3>{P, P, D});
    static_assert(yee::face<2>(1) == Centerings<2>{D, P});

    auto const cells = box<int, 3>({0, 0, 0}, {9, 7, 5});
    EXPECT_EQ(alloc_shape(cells, yee::face(0), gw), (std::array<std::uint32_t, 3>{15, 12, 10}));
}
} // namespace damn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
