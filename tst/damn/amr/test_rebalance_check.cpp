#include "damn/amr/rebalance_check.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <stdexcept>
#include <string>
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
TEST(RebalanceSchedule, byHandAtStepZeroWithOnInitThenEveryItsSteps)
{
    auto s           = RebalanceSchedule::from(true, false, true, 3, {});
    auto const never = []() -> std::vector<double> { throw std::logic_error("gathered by hand"); };
    std::vector<int> due;
    for (int step = 0; step < 8; ++step)
        if (s.due(step, 2, never))
            due.push_back(step);
    EXPECT_EQ(due, (std::vector<int>{0, 3, 6}));
    EXPECT_FALSE(s.check.has_value());
    EXPECT_FALSE(s.due(0, 1, never)); // one rank: nothing to move
    EXPECT_FALSE(RebalanceSchedule::from(false, false, true, 3, {}).due(0, 2, never));
}

TEST(RebalanceSchedule, automaticallyWhenItsCheckFindsAnImbalance)
{
    auto const imbalanced = [] { return std::vector<double>{1, 2}; };
    auto at_init          = RebalanceSchedule::from(true, true, true, 0, {.first = 4});
    ASSERT_TRUE(at_init.check.has_value());
    EXPECT_TRUE(at_init.due(0, 2, imbalanced));
    auto later = RebalanceSchedule::from(true, true, false, 0, {.first = 4});
    std::vector<int> due;
    for (int step = 0; step < 6; ++step)
        if (later.due(step, 2, imbalanced))
            due.push_back(step);
    EXPECT_EQ(due, (std::vector<int>{4})); // after its interval
    EXPECT_FALSE(RebalanceSchedule::from(false, true, true, 0, {}).check.has_value());
}

TEST(RebalanceKept, throwsWhatChanged)
{
    RebalanceKept const before{.values = {{1, 2}, {3}}, .sums = {10, 20}};
    EXPECT_NO_THROW(check_kept(before, before, 1.));
    auto after         = before;
    after.values[1][0] = 3 + 1e-9;
    after.sums[1]      = 21;
    try
    {
        check_kept(before, after, 1.);
        FAIL();
    }
    catch (std::runtime_error const& e)
    {
        std::string const what = e.what();
        EXPECT_NE(what.find("values#1"), std::string::npos) << what;
        EXPECT_NE(what.find("sums#1"), std::string::npos) << what;
        EXPECT_EQ(what.find("values#0"), std::string::npos) << what;
    }
    auto fewer = before;
    fewer.sums.pop_back(); // a sum dropped, the rest alike
    EXPECT_THROW(check_kept(before, fewer, 1.), std::runtime_error);
    EXPECT_THROW(check_kept(fewer, before, 1.), std::runtime_error);
}

} // namespace damn::amr


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
