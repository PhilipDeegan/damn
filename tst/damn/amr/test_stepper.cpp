#include "damn/core/geometry/box.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/amr/stepper.hpp"
#include "damn/amr/time_refinement.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace damn::amr
{
namespace
{
    using Box1 = core::Box<int, 1>;

    Hierarchy<1> levels(int const n)
    {
        Hierarchy<1> h;
        h.domain     = Box1{std::array{0}, std::array{15}};
        h.dx         = {.1};
        h.max_levels = n;
        set_level(h, make_level(0, std::vector{h.domain}));
        if (n > 1)
            set_level(h, make_level(1, std::vector{Box1{std::array{8}, std::array{15}}}));
        if (n > 2)
            set_level(h, make_level(2, std::vector{Box1{std::array{20}, std::array{27}}}));
        return h;
    }

    struct Ops
    {
        std::function<double(std::size_t)> bound_of = [](std::size_t) { return 1.; };
        std::vector<std::vector<double>> dts        = std::vector<std::vector<double>>(3);

        double bound(std::size_t const ln) { return bound_of(ln); }
        void advance(int const ln, Step const& step)
        {
            dts[static_cast<std::size_t>(ln)].push_back(step.dt);
        }
        void prepare_step(int, double) {}
        void first_step(int, double, double, double) {}
        void last_step(int) {}
        void synchronize(int, double) {}
        void after_step(int, double, bool) {}
    };

    void run(Stepper<1>& stepper, Hierarchy<1> const& h, Ops& ops,
             TimeRefinementOptions const& split = {})
    {
        stepper.start(ops);
        while (!stepper.finished())
            std::ignore = stepper.advance(h, ops, split);
    }
} // namespace

TEST(Stepper, constantTimesAreTheStartPlusStepsTimesDt)
{
    Stepper<1> stepper;
    stepper.set(constant_steps(.1, 7));
    Ops ops;
    run(stepper, levels(2), ops, {.time_ratio = 4});
    EXPECT_EQ(stepper.time().t, 7 * .1);
    EXPECT_EQ(stepper.time().steps_taken, 7);
    EXPECT_EQ(ops.dts[1].size(), 7u * 4);
    EXPECT_EQ(stepper.time().level_dts, (std::vector{.1, .1 / 4}));
}

TEST(Stepper, constantTableByEachLevelsRatio)
{
    Stepper<1> stepper;
    stepper.set(constant_steps(1., 1));
    Ops ops;
    run(stepper, levels(3), ops, {.time_ratio = 4, .time_ratios = {0, 2}});
    EXPECT_EQ(stepper.time().level_dts, (std::vector{1., .5, .125}));
    EXPECT_EQ(ops.dts[1].size(), 2u);
    EXPECT_EQ(ops.dts[2].size(), 2u * 4);
}

TEST(Stepper, adaptiveTakesTheBoundUpToTheFinalTime)
{
    Stepper<1> stepper;
    stepper.set(adaptive_steps(1.));
    Ops ops{.bound_of = [](std::size_t) { return .3; }};
    run(stepper, levels(1), ops);
    EXPECT_EQ(ops.dts[0].size(), 4u);
    EXPECT_NEAR(ops.dts[0].back(), .1, 1e-15);
    EXPECT_EQ(stepper.time().t, 1.);
}

TEST(Stepper, adaptiveStops)
{
    Ops zero{.bound_of = [](std::size_t) { return 0.; }};
    Stepper<1> none;
    none.set(adaptive_steps(1.));
    EXPECT_THROW(run(none, levels(1), zero), std::runtime_error);

    double bound = 1e-2;
    Ops shrinking{.bound_of = [&](std::size_t) { return bound /= 10; }};
    Stepper<1> shrinks;
    shrinks.set(adaptive_steps(1., 1000, 5));
    EXPECT_THROW(run(shrinks, levels(1), shrinking), std::runtime_error);

    Ops finer{.bound_of = [](std::size_t const ln) { return ln == 0 ? .5 : 1e-4; }};
    Stepper<1> fine;
    fine.set(adaptive_steps(1., 100));
    EXPECT_THROW(run(fine, levels(2), finer), std::runtime_error);
}

TEST(Stepper, aRestartContinuesTheClock)
{
    auto const h    = levels(1);
    double const dt = .1;

    Stepper<1> whole;
    whole.set(constant_steps(dt, 7));
    Ops ops;
    run(whole, h, ops);

    Stepper<1> first;
    first.set(constant_steps(dt, 3));
    run(first, h, ops);
    Stepper<1> rest;
    rest.set(constant_steps(dt, 4));
    rest.restore({.time  = first.time().t,
                  .steps = first.time().steps,
                  .clock = first.clock_state(),
                  .split = first.split_state()});
    run(rest, h, ops);
    EXPECT_EQ(rest.time().t, whole.time().t);
    EXPECT_EQ(rest.time().steps, 7);

    Stepper<1> other_dt;
    other_dt.set(constant_steps(dt / 2, 1));
    other_dt.restore({.time = first.time().t, .clock = first.clock_state()});
    run(other_dt, h, ops);
    EXPECT_EQ(other_dt.time().t, first.time().t + dt / 2);
}

TEST(Stepper, anInfiniteBoundStops)
{
    Ops infinite{.bound_of = [](std::size_t) { return std::numeric_limits<double>::infinity(); }};
    Stepper<1> stepper;
    stepper.set(adaptive_steps(1.));
    EXPECT_THROW(run(stepper, levels(1), infinite), std::runtime_error);
}

TEST(Stepper, adaptiveEndsOnTheFinalTime)
{
    Stepper<1> stepper;
    stepper.set(adaptive_steps(.3));
    Ops ops{.bound_of = [](std::size_t) { return .03; }};
    run(stepper, levels(1), ops);
    EXPECT_EQ(stepper.time().t, .3);
    EXPECT_EQ(ops.dts[0].size(), 10u);
}

TEST(Stepper, aNewLevelsFirstSubstepIsWithinItsBound)
{
    Stepper<1> stepper;
    stepper.set(adaptive_steps(1.));
    Ops ops{.bound_of = [](std::size_t const ln) { return ln == 0 ? 1. : .125; }};
    run(stepper, levels(2), ops);
    EXPECT_EQ(ops.dts[1], std::vector<double>(8, .125));
}

TEST(Stepper, aRestoredJobCountsItsOwnSteps)
{
    auto const h = levels(1);
    Stepper<1> stepper;
    stepper.set(constant_steps(.1, 3));
    Ops ops;
    run(stepper, h, ops);
    stepper.restore({.time = stepper.time().t, .steps = 3, .clock = stepper.clock_state()});
    run(stepper, h, ops);
    EXPECT_EQ(stepper.time().steps, 6);
    EXPECT_EQ(stepper.time().t, 6 * .1);
}

TEST(Stepper, aRestartKeepsTheShrinkReference)
{
    auto const h = levels(1);
    Stepper<1> first;
    first.set(adaptive_steps(1., 1000, 10));
    Ops ops{.bound_of = [](std::size_t) { return .5; }};
    first.start(ops);
    std::ignore = first.advance(h, ops, {});

    Stepper<1> rest;
    rest.set(adaptive_steps(1., 1000, 10));
    rest.restore({.time = first.time().t, .steps = 1, .clock = first.clock_state()});
    Ops shrunk{.bound_of = [](std::size_t) { return .02; }};
    EXPECT_THROW(run(rest, h, shrunk), std::runtime_error);
}

TEST(Stepper, aRestartWithAnotherDtSplitsAfresh)
{
    auto const h = levels(2);
    Stepper<1> first;
    first.set(constant_steps(1., 1));
    Ops ops;
    run(first, h, ops, {.time_ratio = 2});

    Stepper<1> rest;
    rest.set(constant_steps(.5, 1));
    rest.restore({.time  = first.time().t,
                  .steps = 1,
                  .clock = first.clock_state(),
                  .split = first.split_state()});
    Ops after;
    run(rest, h, after, {.time_ratio = 2});
    EXPECT_EQ(after.dts[1], (std::vector{.25, .25}));
}
} // namespace damn::amr


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
