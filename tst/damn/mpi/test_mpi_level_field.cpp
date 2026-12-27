// LevelFieldBuilder against points claimed one by one: the first box added keeps a shared point;
//  any number of ranks, rank 0 with no boxes when there are others

#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"

#include "damn/amr/level_field.hpp"

#include "damn/comm/comm.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
template<std::size_t dim>
using Box_t = damn::core::Box<int, dim>;

// distinct per box and point: a value from the wrong box shows
template<std::size_t dim>
double value_of(std::size_t const box, auto const& p)
{
    double v = 1000. * static_cast<double>(box + 1);
    for (std::size_t d = 0; d < dim; ++d)
        v += p[d] * (d == 0 ? 1. : d == 1 ? .01 : .0001);
    return v;
}

template<std::size_t dim>
using Points = std::map<std::array<int, dim>, double>;

template<std::size_t dim>
std::array<int, dim> key(auto const& p)
{
    std::array<int, dim> k{};
    for (std::size_t d = 0; d < dim; ++d)
        k[d] = p[d];
    return k;
}

// every point of boxes, the first box having it giving its value
template<std::size_t dim>
Points<dim> claimed(std::vector<Box_t<dim>> const& boxes)
{
    Points<dim> points;
    for (std::size_t k = 0; k < boxes.size(); ++k)
        damn::core::for_each_point(
            boxes[k], [&](auto const& p) { points.try_emplace(key<dim>(p), value_of<dim>(k, p)); });
    return points;
}

// the field's boxes disjoint, each point once, with the value expected
template<std::size_t dim>
void expect_field(damn::amr::LevelField<dim> const& field, Points<dim> const& expected)
{
    Points<dim> got;
    std::size_t at = 0;
    for (auto const& box : field.boxes)
        damn::core::for_each_point(box, [&](auto const& p) {
            ASSERT_LT(at, field.values.size());
            EXPECT_TRUE(got.emplace(key<dim>(p), field.values[at++]).second) << "a point twice";
        });
    EXPECT_EQ(at, field.values.size());
    EXPECT_EQ(got, expected);
}

template<std::size_t dim>
void add(damn::amr::LevelFieldBuilder<dim>& builder, std::size_t const k, Box_t<dim> const& box)
{
    builder.add(box, [&](auto const& p) { return value_of<dim>(k, p); });
}

template<std::size_t dim>
void expect_built(std::vector<Box_t<dim>> const& boxes)
{
    damn::amr::LevelFieldBuilder<dim> builder;
    for (std::size_t k = 0; k < boxes.size(); ++k)
        add(builder, k, boxes[k]);
    expect_field(builder.build(), claimed(boxes));
}

int rank()
{
    return damn::comm::rank();
}

int size()
{
    return damn::comm::size();
}
} // namespace


TEST(LevelField, aBoxsValuesInCOrder)
{
    Box_t<3> const box{{1, -2, 3}, {3, 1, 7}};
    auto const shape = box.shape();
    damn::amr::LevelFieldBuilder<3> builder;
    builder.add(box, [&](auto const& p) { // its place in the box, last index fastest
        return static_cast<double>(((p[0] - 1) * shape[1] + (p[1] + 2)) * shape[2] + (p[2] - 3));
    });
    auto const field = builder.build();

    ASSERT_EQ(field.boxes, std::vector{box});
    ASSERT_EQ(field.values.size(), box.size());
    for (std::size_t i = 0; i < field.values.size(); ++i)
        EXPECT_EQ(field.values[i], static_cast<double>(i));
}

TEST(LevelField, sharedBordersKeptByTheFirst)
{
    expect_built<1>({{{0}, {4}}, {{4}, {8}}, {{8}, {9}}});
    expect_built<2>({{{0, 0}, {4, 4}}, {{4, 0}, {8, 4}}, {{0, 4}, {8, 6}}});
}

TEST(LevelField, overlapsKeptByTheFirst)
{
    expect_built<1>({{{2}, {6}}, {{0}, {9}}});
    expect_built<2>({{{2, 2}, {5, 5}}, {{0, 0}, {9, 3}}, {{3, 1}, {4, 9}}});
    expect_built<3>({{{0, 0, 0}, {3, 3, 3}}, {{2, 2, 2}, {5, 5, 5}}, {{1, 4, 0}, {4, 6, 2}}});
}

TEST(LevelField, aBoxInsideAnother)
{
    expect_built<2>({{{0, 0}, {9, 9}}, {{3, 3}, {5, 5}}});
    expect_built<2>({{{3, 3}, {5, 5}}, {{0, 0}, {9, 9}}});
}

TEST(LevelField, aThrowingValueLeavesNoPartOfItsBox)
{
    Box_t<2> const thrown{{0, 0}, {3, 3}}, kept{{4, 0}, {5, 1}};
    damn::amr::LevelFieldBuilder<2> builder;
    int values = 0;
    EXPECT_THROW(builder.add(thrown,
                             [&](auto const&) {
                                 if (++values == 3)
                                     throw std::runtime_error("value_at");
                                 return 1.;
                             }),
                 std::runtime_error);
    add(builder, 1, kept);
    auto const field = builder.build();
    EXPECT_EQ(field.boxes, (std::vector{kept}));
    EXPECT_EQ(field.values.size(), kept.size());
}

TEST(LevelField, noBoxes)
{
    auto const field = damn::amr::LevelFieldBuilder<2>{}.build();
    EXPECT_TRUE(field.boxes.empty());
    EXPECT_TRUE(field.values.empty());
}

// every rank's boxes, rank after rank: rank r's first two overlap, and share a border with the
//  next rank's; rank 0 has none when there are others
TEST(LevelField, gatheredOverRanks)
{
    auto const boxes_of = [](int const r) -> std::vector<Box_t<2>> {
        if (r == 0 and size() > 1)
            return {};
        return {{{4 * r, 0}, {4 * r + 4, 3}}, {{4 * r + 2, 2}, {4 * r + 3, 6}}};
    };

    std::vector<Box_t<2>> all;
    damn::amr::LevelFieldBuilder<2> builder;
    for (int r = 0; r < size(); ++r)
        for (auto const& box : boxes_of(r))
        {
            if (r == rank())
                add(builder, all.size(), box);
            all.push_back(box);
        }
    builder.dual(1, rank() == size() - 1);
    builder.gather();
    auto const field = builder.build();

    expect_field(field, claimed(all));
    EXPECT_EQ(field.dual, (std::array<bool, 2>{false, true}));
}


int main(int argc, char** argv)
{
    damn::comm::init(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    int const result = RUN_ALL_TESTS();
    damn::comm::finalize();
    return result;
}
