#include "damn/core/exec/work_graph_weights.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <vector>

namespace damn::core
{
TEST(GroupedWeights, groupsOfBoxesTheirWeightsEach)
{
    std::vector<std::vector<double>> box_weights{{1, 2}, {3}, {4, 5, 6}};
    auto const weights = [&](std::size_t const b) { return box_weights[b]; };
    GroupedWeights grouped;

    auto const set = grouped({2, 1}, 3, weights);
    EXPECT_EQ(set.layout().nodes(0), 2u);
    EXPECT_EQ(set.at(0, 1).size(), 1u);
    EXPECT_EQ(set.at(0, 1)[0], 3.);
    EXPECT_EQ(set.at(1, 0)[2], 6.);
    auto const* const layout = &set.layout();

    box_weights[0]        = {7, 8};
    auto const same_shape = grouped({2, 1}, 3, weights);
    EXPECT_EQ(&same_shape.layout(), layout); // kept between regrids
    EXPECT_EQ(same_shape.at(0, 0)[0], 7.);

    box_weights[1]     = {3, 3};
    auto const resized = grouped({2, 1}, 3, weights);
    EXPECT_EQ(resized.at(0, 1).size(), 2u);
}
} // namespace damn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
