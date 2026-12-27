#include "damn/amr/rebalance_check.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <tuple>
#include <vector>

namespace damn::amr
{
TEST(CoarsestRebalanceCheck, imbalancedPastItsTolerance)
{
    EXPECT_FALSE(CoarsestRebalanceCheck::imbalanced({}, .05));
    EXPECT_FALSE(CoarsestRebalanceCheck::imbalanced({0, 0}, .05));
    EXPECT_FALSE(CoarsestRebalanceCheck::imbalanced({1, 1.04}, .05));
    EXPECT_TRUE(CoarsestRebalanceCheck::imbalanced({1, 1.2}, .05));
}

TEST(CoarsestRebalanceCheck, theIntervalBacksOffUntilARebalance)
{
    CoarsestRebalanceCheck check{.first = 2, .backoff = 2, .max_interval = 5};
    std::vector<double> workloads{1, 1};
    std::vector<std::size_t> checked;
    for (std::size_t step = 0; step < 14; ++step)
    {
        if (step == 11)
            workloads = {1, 2};
        bool asked           = false;
        bool const rebalance = check([&] {
            asked = true;
            return workloads;
        });
        if (asked)
            checked.push_back(step);
        EXPECT_EQ(rebalance, step == 11) << step;
        if (rebalance)
            workloads = {1, 1};
    }
    // intervals 2, 4, 5, then from 2 again after the rebalance
    EXPECT_EQ(checked, (std::vector<std::size_t>{0, 2, 6, 11, 13}));
}

TEST(CoarsestRebalanceCheck, aHugeBackoffStopsAtTheCap)
{
    CoarsestRebalanceCheck check{.first = 2, .backoff = std::size_t{1} << 63, .max_interval = 5};
    std::vector<std::size_t> checked;
    for (std::size_t step = 0; step < 13; ++step)
        std::ignore = check([&] {
            checked.push_back(step);
            return std::vector<double>{1, 1};
        });
    EXPECT_EQ(checked, (std::vector<std::size_t>{0, 2, 7, 12}));
}
} // namespace damn::amr


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
