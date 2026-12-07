#include "damn/core/suboptimal.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <string>

namespace damn
{
namespace
{
    void slow_step()
    {
        DAMN_SUBOPTIMAL("a slow step");
    }

    std::size_t count(std::string const& text, std::string const& word)
    {
        std::size_t n = 0;
        for (auto at = text.find(word); at != std::string::npos; at = text.find(word, at + 1))
            ++n;
        return n;
    }
} // namespace

TEST(Suboptimal, logsItsSiteWithoutThrowing)
{
    testing::internal::CaptureStdout();
    suboptimal</*throws=*/false>("what", "file.hpp", 7);
    EXPECT_EQ(testing::internal::GetCapturedStdout(), "suboptimal: what (file.hpp:7)\n");
}

TEST(Suboptimal, throwsItsSiteWhenThrowing)
{
    EXPECT_THROW(suboptimal</*throws=*/true>("what", "file.hpp", 7), SuboptimalPath);
}

TEST(Suboptimal, aSiteLogsOnceElseThrowsEachTime)
{
    if constexpr (suboptimal_throws) // NDEBUG
    {
        EXPECT_THROW(slow_step(), SuboptimalPath);
        EXPECT_THROW(slow_step(), SuboptimalPath);
    }
    else
    {
        testing::internal::CaptureStdout();
        slow_step();
        slow_step();
        EXPECT_EQ(count(testing::internal::GetCapturedStdout(), "suboptimal: a slow step ("), 1u);
    }
}

} // namespace damn

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
