// spans of values moved, staged in swap space or a block of their own
//  (damn/core/memory/span_moves.hpp)

#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/span_moves.hpp"
#include "damn/core/vector.hpp"

#include "mkn/kul/limits.hpp"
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
    auto constexpr max = mkn::kul::max_v<std::size_t>;
    EXPECT_THROW((Staging<double, cpu>{{max}}()), std::length_error);
    EXPECT_THROW((Staging<double, cpu>{{max / 8 - 1, max / 8 - 1}}()), std::length_error); // total
}

// a move joins a wave only if no source in it, its own wave's included, is in its way: the first
//  move's source is the second's destination, so the second waits for the next wave
TEST(SpanMoves, a_wave_holds_no_move_onto_its_own_sources)
{
    auto block = iota(9);
    std::vector moves{SpanMove<double>{as_const(at(block, 0, 3)), at(block, 3, 3)},
                      SpanMove<double>{as_const(at(block, 6, 3)), at(block, 0, 3)}};
    std::vector<SpanMove<double>> wave;
    detail::take_wave(moves, wave);
    ASSERT_EQ(wave.size(), 1u);
    EXPECT_EQ(wave[0].to.data(), block.data() + 3);
    detail::take_wave(moves, wave);
    ASSERT_EQ(wave.size(), 1u);
    EXPECT_EQ(wave[0].to.data(), block.data());
    EXPECT_TRUE(moves.empty());
}

// the moves on every memory the build has: host (cpu, aligned), and the device's (managed: filled
//  and checked on the host, after join)
// the pools as given for a scope, back to 1x1 after it, a failed assertion's return too (the pools
//  are the process's)
struct Pools
{
    Pools(std::size_t const pools, std::size_t const threads)
    {
        ThreadPool::INSTANCE().configure(pools, threads);
    }
    ~Pools() { ThreadPool::INSTANCE().configure(1, 1); }
};

template<AllocationSpec spec_>
struct Spec
{
    static constexpr AllocationSpec spec = spec_;
};

template<typename Spec_t>
struct SpanMovesTest : ::testing::Test
{
    static constexpr AllocationSpec spec = Spec_t::spec;
    using Block_t                        = damn::Vector<double, spec>;
    using Moves_t                        = std::vector<SpanMove<double>>;

    static Block_t iota(std::size_t const n)
    {
        Block_t block(n);
        for (std::size_t i = 0; i < n; ++i)
            block[i] = static_cast<double>(i);
        return block;
    }
    static Block_t filled(std::size_t const n, double const v)
    {
        Block_t block(n);
        for (std::size_t i = 0; i < n; ++i)
            block[i] = v;
        return block;
    }
    static Span_t at(Block_t& block, std::size_t const offset, std::size_t const size)
    {
        return {block.data() + offset, size};
    }
    static std::vector<double> values(Block_t const& block, std::size_t const offset,
                                      std::size_t const size)
    {
        return {block.data() + offset, block.data() + offset + size};
    }
    static void run(Moves_t moves, mkn::kul::SpanSet<double> const& swap = {})
    {
        SpanMoves<double, spec>{std::move(moves), swap}().join();
    }
};

using Specs = ::testing::Types<Spec<cpu>,
                               Spec<AllocationSpec{Allocators::aligned}> //
                                   DAMN_WITH_MKN_GPU(, Spec<AllocationSpec{Allocators::device}>)>;
TYPED_TEST_SUITE(SpanMovesTest, Specs, );

// chunks of 3 then 2 values shifted up, then down: the one in the other's way moves first
TYPED_TEST(SpanMovesTest, shifts_either_way)
{
    auto block = this->iota(10); // [0 1 2] [3 4] up by 2 and 2: the second first
    this->run({{as_const(this->at(block, 0, 3)), this->at(block, 2, 3)},
               {as_const(this->at(block, 3, 2)), this->at(block, 5, 2)}});
    EXPECT_EQ(this->values(block, 2, 3), (std::vector<double>{0, 1, 2}));
    EXPECT_EQ(this->values(block, 5, 2), (std::vector<double>{3, 4}));

    auto down = this->iota(10);
    this->run({{as_const(this->at(down, 4, 3)), this->at(down, 1, 3)},
               {as_const(this->at(down, 7, 2)), this->at(down, 4, 2)}});
    EXPECT_EQ(this->values(down, 1, 3), (std::vector<double>{4, 5, 6}));
    EXPECT_EQ(this->values(down, 4, 2), (std::vector<double>{7, 8}));
}

TYPED_TEST(SpanMovesTest, a_cycle_through_the_swap)
{
    auto block = this->iota(5); // [0 1] [2 3 4] -> [2 3 4] [0 1]
    auto swap  = this->filled(3, 0);
    this->run({{as_const(this->at(block, 0, 2)), this->at(block, 3, 2)},
               {as_const(this->at(block, 2, 3)), this->at(block, 0, 3)}},
              mkn::kul::SpanSet<double>{{this->at(swap, 0, 3)}});
    EXPECT_EQ(this->values(block, 0, 5), (std::vector<double>{2, 3, 4, 0, 1}));

    auto again = this->iota(5); // no swap: a block of its own
    this->run({{as_const(this->at(again, 0, 2)), this->at(again, 3, 2)},
               {as_const(this->at(again, 2, 3)), this->at(again, 0, 3)}});
    EXPECT_EQ(this->values(again, 0, 5), (std::vector<double>{2, 3, 4, 0, 1}));
}

// a move waiting on a cycle it is not part of: the cycle's own from staged, not the waiting one's
TYPED_TEST(SpanMovesTest, a_cycle_another_move_waits_on)
{
    auto block = this->iota(10);
    this->run({{as_const(this->at(block, 8, 1)), this->at(block, 0, 1)},
               {as_const(this->at(block, 0, 2)), this->at(block, 3, 2)},
               {as_const(this->at(block, 3, 2)), this->at(block, 1, 2)}});
    EXPECT_EQ(this->values(block, 0, 1), (std::vector<double>{8}));
    EXPECT_EQ(this->values(block, 1, 2), (std::vector<double>{3, 4}));
    EXPECT_EQ(this->values(block, 3, 2), (std::vector<double>{0, 1}));
}

// moves large enough to be cut into chunks over the pools' threads (host), queued on the device
TYPED_TEST(SpanMovesTest, large_on_the_pools)
{
    Pools const pools{2, 2};
    std::size_t constexpr n = std::size_t{1} << 20; // 8 MiB a move
    auto from               = this->iota(3 * n);
    auto to                 = this->filled(3 * n, -1);
    this->run({{as_const(this->at(from, 0, n)), this->at(to, 2 * n, n)},
               {as_const(this->at(from, n, 2 * n)), this->at(to, 0, 2 * n)}});
    for (std::size_t i = 0; i < n; ++i)
        ASSERT_EQ(to[2 * n + i], static_cast<double>(i)) << i;
    for (std::size_t i = 0; i < 2 * n; ++i)
        ASSERT_EQ(to[i], static_cast<double>(n + i)) << i;

    auto block = this->iota(3 * n); // [A][B B] -> [B B][A]: a cycle, through swap
    this->run({{as_const(this->at(block, 0, n)), this->at(block, 2 * n, n)},
               {as_const(this->at(block, n, 2 * n)), this->at(block, 0, 2 * n)}});
    for (std::size_t i = 0; i < 2 * n; ++i)
        ASSERT_EQ(block[i], static_cast<double>(n + i)) << i;
    for (std::size_t i = 0; i < n; ++i)
        ASSERT_EQ(block[2 * n + i], static_cast<double>(i)) << i;
}

// a wave's moves run at once: the second, onto the first's source, waits (values checked)
TYPED_TEST(SpanMovesTest, a_wave_keeps_its_own_sources)
{
    Pools const pools{2, 2};
    std::size_t constexpr n = std::size_t{1} << 20;
    auto block              = this->iota(3 * n);
    this->run({{as_const(this->at(block, 0, n)), this->at(block, n, n)},
               {as_const(this->at(block, 2 * n, n)), this->at(block, 0, n)}});
    for (std::size_t i = 0; i < n; ++i)
    {
        ASSERT_EQ(block[n + i], static_cast<double>(i)) << i;
        ASSERT_EQ(block[i], static_cast<double>(2 * n + i)) << i;
    }
}

// nothing done on construction; operator() moves, join() waits
TYPED_TEST(SpanMovesTest, construct_run_join)
{
    static constexpr auto spec = TestFixture::spec;
    auto from                  = this->iota(4);
    auto to                    = this->filled(4, -1);
    SpanMoves<double, spec> moves{{{as_const(this->at(from, 0, 4)), this->at(to, 0, 4)}}};
    EXPECT_EQ(this->values(to, 0, 4), std::vector<double>(4, -1));
    moves().join();
    EXPECT_EQ(this->values(to, 0, 4), (std::vector<double>{0, 1, 2, 3}));
}

// a cycle without swap, not joined: its own blocks outlive the queued copies (the destructor
//  waits), the values there after
TYPED_TEST(SpanMovesTest, destruction_waits_for_its_own_blocks)
{
    static constexpr auto spec = TestFixture::spec;
    auto block                 = this->iota(5);
    {
        SpanMoves<double, spec> moves{{{as_const(this->at(block, 0, 2)), this->at(block, 3, 2)},
                                       {as_const(this->at(block, 2, 3)), this->at(block, 0, 3)}}};
        moves();
    }
    EXPECT_EQ(this->values(block, 0, 5), (std::vector<double>{2, 3, 4, 0, 1}));
}

// a value of 24 B, 8 B aligned: a swap span at any of its own boundaries holds the temporaries
//  (the cycle's), no block allocated
TEST(SpanMoves, temporaries_of_any_size_in_the_swap)
{
    struct V3
    {
        double v[3];
    };
    for (std::size_t const offset : {0, 1}) // the swap at its start, or one value (24 B) in
    {
        std::vector<V3> block(5), swap(4);
        for (std::size_t i = 0; i < block.size(); ++i)
            block[i] = V3{{static_cast<double>(i), 0, 0}};
        auto const at = [&](std::size_t const o, std::size_t const n) {
            return mkn::kul::Span<V3>{block.data() + o, n};
        };
        SpanMoves<V3> moves{{{as_const(at(0, 2)), at(3, 2)},
                             {as_const(at(2, 3)), at(0, 3)}}, // [0 1][2 3 4] swapped
                            mkn::kul::SpanSet<V3>{{mkn::kul::Span<V3>{swap.data() + offset, 3}}}};
        moves().join();
        EXPECT_FALSE(moves.allocated()) << offset;
        std::vector<double> got;
        for (auto const& v : block)
            got.push_back(v.v[0]);
        EXPECT_EQ(got, (std::vector<double>{2, 3, 4, 0, 1})) << offset;
    }
}

TYPED_TEST(SpanMovesTest, across_blocks_and_in_place)
{
    auto from = this->iota(4);
    auto to   = this->filled(4, -1);
    this->run({{as_const(this->at(from, 0, 4)), this->at(to, 0, 4)},
               {as_const(this->at(from, 1, 2)), this->at(from, 1, 2)}}); // in place
    EXPECT_EQ(this->values(to, 0, 4), (std::vector<double>{0, 1, 2, 3}));
    EXPECT_EQ(this->values(from, 0, 4), (std::vector<double>{0, 1, 2, 3}));
}

} // namespace damn::core::mem

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
