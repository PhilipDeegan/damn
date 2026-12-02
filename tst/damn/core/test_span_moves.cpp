// spans of values moved, staged in swap space or a block of their own
//  (damn/core/memory/span_moves.hpp)

#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/span_moves.hpp"

#include "mkn/kul/span.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace damn::core::mem
{
namespace
{
    constexpr AllocationSpec cpu{};
    using Span_t = mkn::kul::Span<double>;

    Span_t at(std::vector<double>& block, std::size_t const offset, std::size_t const size)
    {
        return {block.data() + offset, size};
    }

    std::vector<double> iota(std::size_t const n)
    {
        std::vector<double> v(n);
        std::iota(v.begin(), v.end(), 0.);
        return v;
    }

    std::vector<double> values(Span_t const& s)
    {
        return {s.begin(), s.end()};
    }
} // namespace

TEST(Staging, in_the_swap_when_it_fits)
{
    std::vector<double> a(5), b(8);
    mkn::kul::SpanSet<double> const swap{{Span_t{a}, Span_t{b}}};
    Staging<double, cpu> staging{{3, 6, 2}, swap, sizeof(double)};
    staging(); // packed
    EXPECT_FALSE(staging.allocated());
    EXPECT_EQ(staging[0].data(), a.data());     // first fit
    EXPECT_EQ(staging[1].data(), b.data());     // a's 2 left too small
    EXPECT_EQ(staging[2].data(), a.data() + 3); // a's 2 left
}

TEST(Staging, a_block_for_what_does_not_fit)
{
    std::vector<double> a(4);
    Staging<double, cpu> staging{{3, 9}, mkn::kul::SpanSet<double>{{Span_t{a}}}, sizeof(double)};
    staging();
    EXPECT_TRUE(staging.allocated());
    EXPECT_EQ(staging[0].data(), a.data());
    EXPECT_EQ(staging[1].size(), 9u);

    Staging<double, cpu> none{{2}};
    none(); // no swap: a block
    EXPECT_TRUE(none.allocated());
}

// chunks of 3 then 2 values shifted up, then down: the one in the other's way moves first
TEST(SpanMoves, shifts_either_way)
{
    auto block = iota(10); // [0 1 2] [3 4] up by 2 and 2: the second first
    SpanMoves{std::vector{SpanMove<double>{at(block, 0, 3), at(block, 2, 3)},
                          SpanMove<double>{at(block, 3, 2), at(block, 5, 2)}}}();
    EXPECT_EQ(values(at(block, 2, 3)), (std::vector<double>{0, 1, 2}));
    EXPECT_EQ(values(at(block, 5, 2)), (std::vector<double>{3, 4}));

    auto down = iota(10);
    SpanMoves{std::vector{SpanMove<double>{at(down, 4, 3), at(down, 1, 3)},
                          SpanMove<double>{at(down, 7, 2), at(down, 4, 2)}}}();
    EXPECT_EQ(values(at(down, 1, 3)), (std::vector<double>{4, 5, 6}));
    EXPECT_EQ(values(at(down, 4, 2)), (std::vector<double>{7, 8}));
}

TEST(SpanMoves, a_cycle_through_the_swap)
{
    auto block = iota(5); // [0 1] [2 3 4] -> [2 3 4] [0 1]
    std::vector<double> swap(3);
    SpanMoves{std::vector{SpanMove<double>{at(block, 0, 2), at(block, 3, 2)},
                          SpanMove<double>{at(block, 2, 3), at(block, 0, 3)}},
              mkn::kul::SpanSet<double>{{Span_t{swap}}}}();
    EXPECT_EQ(block, (std::vector<double>{2, 3, 4, 0, 1}));

    auto again = iota(5); // no swap: a block of its own
    SpanMoves{std::vector{SpanMove<double>{at(again, 0, 2), at(again, 3, 2)},
                          SpanMove<double>{at(again, 2, 3), at(again, 0, 3)}}}();
    EXPECT_EQ(again, (std::vector<double>{2, 3, 4, 0, 1}));
}

// a move waiting on a cycle it is not part of: the cycle's own from staged, not the waiting one's
TEST(SpanMoves, a_cycle_another_move_waits_on)
{
    auto block = iota(10);
    SpanMoves{std::vector{SpanMove<double>{at(block, 8, 1), at(block, 0, 1)},
                          SpanMove<double>{at(block, 0, 2), at(block, 3, 2)},
                          SpanMove<double>{at(block, 3, 2), at(block, 1, 2)}}}();
    EXPECT_EQ(values(at(block, 0, 1)), (std::vector<double>{8}));
    EXPECT_EQ(values(at(block, 1, 2)), (std::vector<double>{3, 4}));
    EXPECT_EQ(values(at(block, 3, 2)), (std::vector<double>{0, 1}));
}

TEST(Staging, one_block_for_what_does_not_fit)
{
    Staging<double, cpu> staging{{2, 3}, {}, sizeof(double)};
    staging(); // no swap, packed
    EXPECT_EQ(staging[1].data(), staging[0].data() + 2);
}

// the aligned type's alignment by default: every span's start, the swap's (from its first aligned
//  value) and a block's; the others packed
TEST(Staging, aligned_as_the_memory)
{
    constexpr AllocationSpec aligned{Allocators::aligned};
    static_assert(default_align(aligned) == aligned_bytes);
    static_assert(default_align(cpu) == 1 and default_align(Allocators::device) == 1);
    std::size_t constexpr A = aligned_bytes / sizeof(double);
    std::vector<double> a(8 * A);
    mkn::kul::SpanSet<double> const swap{{Span_t{a.data() + 1, 4 * A}}}; // a start out of line
    Staging<double, aligned> staging{{1, A + 1, 3 * A, 2}, swap};
    staging();
    for (std::size_t i = 0; i < staging.size(); ++i)
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(staging[i].data()) % aligned_bytes, 0u) << i;
    EXPECT_TRUE(staging.allocated()); // 3A does not fit what the first two leave
}

TEST(Staging, refuses_an_align_not_of_whole_values)
{
    EXPECT_THROW((Staging<double, cpu>{{1}, {}, 12}), std::invalid_argument);
    EXPECT_NO_THROW((Staging<double, cpu>{{1}, {}, 1})); // packed: a double's own
}

// host moves split over the pools' threads: large enough to be cut into chunks
TEST(SpanMoves, on_the_pools)
{
    auto& pools = ThreadPool::INSTANCE();
    pools.configure(2, 2);
    std::size_t constexpr n = std::size_t{1} << 20; // 8 MiB a move
    auto from               = iota(3 * n);
    std::vector<double> to(3 * n, -1);
    SpanMoves{std::vector{SpanMove<double>{at(from, 0, n), at(to, 2 * n, n)},
                          SpanMove<double>{at(from, n, 2 * n), at(to, 0, 2 * n)}}}();
    for (std::size_t i = 0; i < n; ++i)
        ASSERT_EQ(to[2 * n + i], static_cast<double>(i)) << i;
    for (std::size_t i = 0; i < 2 * n; ++i)
        ASSERT_EQ(to[i], static_cast<double>(n + i)) << i;

    auto block = iota(3 * n); // [A][B B] -> [B B][A]: a cycle, through swap
    SpanMoves{std::vector{SpanMove<double>{at(block, 0, n), at(block, 2 * n, n)},
                          SpanMove<double>{at(block, n, 2 * n), at(block, 0, 2 * n)}}}();
    for (std::size_t i = 0; i < 2 * n; ++i)
        ASSERT_EQ(block[i], static_cast<double>(n + i)) << i;
    for (std::size_t i = 0; i < n; ++i)
        ASSERT_EQ(block[2 * n + i], static_cast<double>(i)) << i;
    pools.configure(1, 1);
}

// nothing done on construction; operator() moves, join() waits (nothing to wait for on the host)
TEST(SpanMoves, construct_run_join)
{
    auto from = iota(4);
    std::vector<double> to(4, -1);
    SpanMoves moves{std::vector{SpanMove<double>{at(from, 0, 4), at(to, 0, 4)}}};
    EXPECT_EQ(to, std::vector<double>(4, -1));
    moves().join();
    EXPECT_EQ(to, iota(4));

    std::vector<double> again(4, -1); // one expression
    SpanMoves{std::vector{SpanMove<double>{at(from, 0, 4), at(again, 0, 4)}}}().join();
    EXPECT_EQ(again, iota(4));
}

// a value whose size is not a power of two: blocks never throw, starts aligned
TEST(Staging, values_of_any_size)
{
    struct V3
    {
        double v[3];
    };
    Staging<V3, cpu> packed{{1, 2}};
    packed();
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(packed[0].data()) % alignof(V3), 0u);
    Staging<V3, cpu> aligned{{3, 5}, {}, 32};
    aligned();
    for (std::size_t i = 0; i < aligned.size(); ++i)
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(aligned[i].data()) % 32, 0u) << i;
}

TEST(Staging, refuses_sizes_past_size_t)
{
    auto constexpr max = (std::numeric_limits<std::size_t>::max)();
    EXPECT_THROW((Staging<double, cpu>{{max}}()), std::length_error);
    EXPECT_THROW((Staging<double, cpu>{{max / 8 - 1, max / 8 - 1}}()), std::length_error); // total
}

// a move joins a wave only if no source in it, its own wave's included, is in its way: the first
//  move's source is the second's destination, so the second waits for the next wave
TEST(SpanMoves, a_wave_holds_no_move_onto_its_own_sources)
{
    auto block = iota(9);
    std::vector moves{SpanMove<double>{at(block, 0, 3), at(block, 3, 3)},
                      SpanMove<double>{at(block, 6, 3), at(block, 0, 3)}};
    std::vector<SpanMove<double>> wave;
    detail::take_wave(moves, wave);
    ASSERT_EQ(wave.size(), 1u);
    EXPECT_EQ(wave[0].to.data(), block.data() + 3);
    detail::take_wave(moves, wave);
    ASSERT_EQ(wave.size(), 1u);
    EXPECT_EQ(wave[0].to.data(), block.data());
    EXPECT_TRUE(moves.empty());
}

// the same on the pools' threads, values checked
TEST(SpanMoves, a_wave_keeps_its_own_sources)
{
    auto& pools = ThreadPool::INSTANCE();
    pools.configure(2, 2);
    std::size_t constexpr n = std::size_t{1} << 20;
    auto block              = iota(3 * n);
    SpanMoves{std::vector{SpanMove<double>{at(block, 0, n), at(block, n, n)},
                          SpanMove<double>{at(block, 2 * n, n), at(block, 0, n)}}}();
    for (std::size_t i = 0; i < n; ++i)
    {
        ASSERT_EQ(block[n + i], static_cast<double>(i)) << i;
        ASSERT_EQ(block[i], static_cast<double>(2 * n + i)) << i;
    }
    pools.configure(1, 1);
}

TEST(SpanMoves, across_blocks_and_in_place)
{
    auto from = iota(4);
    std::vector<double> to(4, -1);
    SpanMoves{std::vector{SpanMove<double>{at(from, 0, 4), at(to, 0, 4)},
                          SpanMove<double>{at(from, 1, 2), at(from, 1, 2)}}}(); // in place
    EXPECT_EQ(to, iota(4));
    EXPECT_EQ(from, iota(4));
}

} // namespace damn::core::mem

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
