#include "damn/core/geometry/box.hpp"

#include "damn/amr/masked.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <vector>

namespace damn::amr
{
namespace
{
    using Box2 = core::Box<int, 2>;

    struct Count
    {
        int stencil = 1;
        void operator()(std::vector<Box2>& done, Box2 const&, Box2 const& part, int, int) const
        {
            done.push_back(part);
        }
    };
} // namespace

TEST(Masked, onlyWhereNothingIsCovered)
{
    std::vector<Box2> const covered{Box2{std::array{0, 0}, std::array{3, 3}},
                                    Box2{std::array{6, 0}, std::array{7, 7}}};
    Masked<Count, 2> const masked{.op = {}, .covered = &covered};
    EXPECT_EQ(masked.stencil, 1);
    EXPECT_EQ((Masked<Count, 2>{.op = {.stencil = 2}, .covered = &covered}.stencil), 2);

    Box2 const box{std::array{0, 0}, std::array{7, 7}};
    std::vector<Box2> done;
    masked(done, box, box, 0, 0);
    std::size_t cells = 0;
    for (auto const& part : done)
    {
        cells += part.size();
        for (auto const& c : covered)
            EXPECT_FALSE(part * c);
    }
    EXPECT_EQ(cells, box.size() - 16 - 16);
}
} // namespace damn::amr


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
