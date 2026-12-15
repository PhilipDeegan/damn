#include "damn/comm/broadcast.hpp"
#include "damn/comm/comm.hpp"
#include "damn/comm/exchange.hpp"
#include "damn/comm/gather.hpp"
#include "damn/comm/node.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/mpi/copy.hpp"
#include "damn/mpi/execution_model.hpp"
#include "damn/mpi/inter_level.hpp"
#include "damn/mpi/regrid.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// every rank sends values made from its rank, so the checks cover both the content and the
// order of what is gathered; any number of ranks

using namespace damn;

namespace
{
template<typename T>
T value_for(int const rank)
{
    if constexpr (std::is_same_v<T, char>)
        return static_cast<char>('a' + rank);
    else
        return static_cast<T>(rank + 1);
}

std::vector<double> vector_for(int const rank) // rank 0 sends nothing
{
    std::vector<double> v(rank);
    for (std::size_t i = 0; i < v.size(); ++i)
        v[i] = rank * 10 + i;
    return v;
}

std::array<std::size_t, 3> array_for(int const rank)
{
    auto const r = static_cast<std::size_t>(rank);
    return {r * 3 + 1, r * 3 + 2, r * 3 + 1000}; // last value > 255: needs more than one byte
}

struct Pair // no MPI type of its own: goes as bytes
{
    int i;
    double d;
    bool operator==(Pair const&) const = default;
};
} // namespace


template<typename T>
struct CommGatherScalar : public ::testing::Test
{
};

using Scalars = ::testing::Types<double, float, int, std::uint32_t, std::int64_t, std::uint8_t,
                                 std::size_t, char>;
TYPED_TEST_SUITE(CommGatherScalar, Scalars);

// each transfer probes its own tag from any rank: a rank still receiving one must never take a
// message a faster rank already sent for the next (a regrid's, then a refine's)
static_assert(damn::mpi::copy_tag != damn::mpi::regrid_tag);
static_assert(damn::mpi::copy_tag != damn::mpi::inter_level_tag);
static_assert(damn::mpi::regrid_tag != damn::mpi::inter_level_tag);

TYPED_TEST(CommGatherScalar, gathers_one_value_per_rank_in_rank_order)
{
    auto const values = comm::all_gather(value_for<TypeParam>(comm::rank()));

    ASSERT_EQ(values.size(), static_cast<std::size_t>(comm::size()));
    for (int i = 0; i < comm::size(); ++i)
        EXPECT_EQ(values[i], value_for<TypeParam>(i));
}


TEST(CommExecutionModel, ranksFromComm)
{
    core::ExecutionModel m;
    mpi::set_ranks(m);
    EXPECT_EQ(m.mpi_ranks, comm::size());
    EXPECT_NO_THROW(mpi::check(m));
    EXPECT_THROW(mpi::check(core::ExecutionModel{}), std::runtime_error); // 0: MPI is initialised
}

TEST(CommGather, strings_of_different_lengths_including_empty)
{
    auto const str_for = [](int const rank) { return std::string(rank, 'a' + rank); };

    auto const values = comm::all_gather(str_for(comm::rank()));

    ASSERT_EQ(values.size(), static_cast<std::size_t>(comm::size()));
    for (int i = 0; i < comm::size(); ++i)
        EXPECT_EQ(values[i], str_for(i));
}

TEST(CommGather, vectors_of_different_sizes_including_empty)
{
    auto const values = comm::all_gather(vector_for(comm::rank()));

    ASSERT_EQ(values.size(), static_cast<std::size_t>(comm::size()));
    for (int i = 0; i < comm::size(); ++i)
        EXPECT_EQ(values[i], vector_for(i));
}

TEST(CommGather, array_of_one)
{
    std::array<double, 1> const arr{comm::rank() + .5};

    auto const values = comm::all_gather(arr);

    ASSERT_EQ(values.size(), static_cast<std::size_t>(comm::size()));
    for (int i = 0; i < comm::size(); ++i)
        EXPECT_EQ(values[i], (std::array<double, 1>{i + .5}));
}

TEST(CommGather, array_of_three)
{
    auto const values = comm::all_gather(array_for(comm::rank()));

    ASSERT_EQ(values.size(), static_cast<std::size_t>(comm::size()));
    for (int i = 0; i < comm::size(); ++i)
        EXPECT_EQ(values[i], array_for(i));
}

TEST(CommGather, structs_as_bytes)
{
    auto const values = comm::all_gather(Pair{comm::rank(), comm::rank() + .25});

    ASSERT_EQ(values.size(), static_cast<std::size_t>(comm::size()));
    for (int i = 0; i < comm::size(); ++i)
        EXPECT_EQ(values[i], (Pair{i, i + .25}));
}

TEST(CommGather, flat_and_spans)
{
    auto const local = vector_for(comm::rank());
    std::vector<double> expected;
    for (int i = 0; i < comm::size(); ++i)
        for (auto const v : vector_for(i))
            expected.push_back(v);

    EXPECT_EQ(comm::all_gather_flat(std::span<double const>{local}), expected);

    auto const spans = comm::all_gather_spans(std::span<double const>{local});
    ASSERT_EQ(spans->spans(), static_cast<std::size_t>(comm::size()));
    for (int i = 0; i < comm::size(); ++i)
    {
        auto const want = vector_for(i);
        auto const span = (*spans)[i];
        ASSERT_EQ(static_cast<std::size_t>(span.size()), want.size());
        EXPECT_TRUE(std::equal(span.begin(), span.end(), want.begin()));
    }
}

TEST(CommGather, flat_to_the_last_rank)
{
    auto const last  = comm::size() - 1;
    auto const local = vector_for(comm::rank());

    auto const values = comm::gather_flat_to(last, std::span<double const>{local});

    if (comm::rank() != last)
        EXPECT_TRUE(values.empty());
    else
    {
        std::vector<double> expected;
        for (int i = 0; i < comm::size(); ++i)
            for (auto const v : vector_for(i))
                expected.push_back(v);
        EXPECT_EQ(values, expected);
    }
}


TEST(CommReduce, max_min_sum_any_all)
{
    auto const last = comm::size() - 1;
    auto const n    = static_cast<std::size_t>(comm::size());

    EXPECT_EQ(comm::max(static_cast<std::size_t>(comm::rank())), static_cast<std::size_t>(last));
    EXPECT_EQ(comm::min(comm::rank() + 1.), 1.);
    EXPECT_EQ(comm::sum(std::size_t{1}), n);
    EXPECT_TRUE(comm::any(comm::rank() == last));
    EXPECT_FALSE(comm::any(false));
    EXPECT_TRUE(comm::all(true));
    EXPECT_EQ(comm::all(comm::rank() == 0), comm::size() == 1);
}

TEST(CommReduce, elementwise_and_to_a_root)
{
    std::array<double, 2> v{static_cast<double>(comm::rank()), -static_cast<double>(comm::rank())};
    comm::all_reduce(std::span<double>{v}, comm::Op::max);
    EXPECT_EQ(v, (std::array<double, 2>{comm::size() - 1., 0.}));

    std::array<int, 2> const local{1, comm::rank()};
    auto const summed = comm::reduce_to(0, std::span<int const>{local}, comm::Op::sum);
    if (comm::rank() == 0)
        EXPECT_EQ(summed, (std::vector<int>{comm::size(), comm::size() * (comm::size() - 1) / 2}));
    else
        EXPECT_TRUE(summed.empty());
}


TEST(CommBroadcast, scalar_string_and_vector_from_rank_0)
{
    EXPECT_EQ(comm::broadcast_from(0, []() { return value_for<int>(comm::rank()); }),
              value_for<int>(0));
    EXPECT_EQ(comm::broadcast_from(0, []() { return std::string(5, 'a' + comm::rank()); }),
              std::string(5, 'a'));
    EXPECT_EQ(comm::broadcast_from(0, []() { return vector_for(comm::rank() + 1); }),
              vector_for(1));
}

TEST(CommBroadcast, scalar_string_and_vector_from_last_rank)
{
    auto const last = comm::size() - 1;

    EXPECT_EQ(comm::broadcast_from(last, []() { return value_for<int>(comm::rank()); }),
              value_for<int>(last));
    EXPECT_EQ(comm::broadcast_from(last, []() { return std::string(5, 'a' + comm::rank()); }),
              std::string(5, 'a' + last));
    EXPECT_EQ(comm::broadcast_from(last, []() { return vector_for(comm::rank() + 1); }),
              vector_for(last + 1));
}


namespace
{
constexpr int ring_tag = 0x7e57;

std::vector<std::byte> bytes_for(int const rank) // rank 0 sends nothing
{
    auto const v = vector_for(rank);
    std::vector<std::byte> b(v.size() * sizeof(double));
    if (!b.empty())
        std::memcpy(b.data(), v.data(), b.size());
    return b;
}
} // namespace

// each rank to the next, the last to the first
TEST(CommExchange, a_ring_of_known_sizes)
{
    auto const n = comm::size(), r = comm::rank();
    auto const to = (r + 1) % n, from = (r + n - 1) % n;

    auto const out = bytes_for(r);
    std::vector<std::byte> in(bytes_for(from).size());
    std::array<comm::Request, 2> requests{comm::receive(in, from, ring_tag),
                                          comm::send(out, to, ring_tag)};
    std::array<std::size_t, 2> received{};
    comm::wait_all(requests, received);

    EXPECT_EQ(received[0], in.size());
    EXPECT_EQ(in, bytes_for(from));
}

TEST(CommExchange, a_ring_of_probed_messages)
{
    auto const n = comm::size(), r = comm::rank();
    auto const to = (r + 1) % n, from = (r + n - 1) % n;

    auto const out = bytes_for(r);
    auto send      = comm::send(out, to, ring_tag);
    std::vector<std::byte> in;
    comm::receive_message(from, ring_tag, in);
    comm::wait_all(std::span{&send, 1});

    EXPECT_EQ(in, bytes_for(from));
}

TEST(CommExchange, from_any_rank)
{
    auto const n = comm::size(), r = comm::rank();
    auto const to = (r + 1) % n;

    auto const out = bytes_for(r);
    auto send      = comm::send(out, to, ring_tag);
    std::vector<std::byte> in;
    auto const source = comm::receive_any(ring_tag, in);
    while (!comm::done(send))
    {
    }

    ASSERT_TRUE(source);
    EXPECT_EQ(*source, (r + n - 1) % n);
    EXPECT_EQ(in, bytes_for(*source));
    comm::barrier(); // every message taken
    EXPECT_FALSE(comm::receive_any(ring_tag, in, /*wait=*/false));
}


TEST(CommEnv, size_rank_barrier)
{
    EXPECT_GE(comm::size(), 1);
    EXPECT_GE(comm::rank(), 0);
    EXPECT_LT(comm::rank(), comm::size());
    EXPECT_EQ(comm::world().rank(), comm::rank());
    EXPECT_TRUE(comm::initialized());
    EXPECT_FALSE(comm::finalized());
    comm::barrier();
}

// the ranks here share one host: a node is a host
TEST(CommNode, the_lowest_rank_per_host_leads)
{
    auto const hosts   = comm::all_gather(comm::hostname());
    auto const leaders = comm::all_gather(static_cast<int>(comm::is_node_leader()));

    for (int i = 0; i < comm::size(); ++i)
    {
        auto const first = std::find(hosts.begin(), hosts.end(), hosts[i]) - hosts.begin();
        EXPECT_EQ(leaders[i], static_cast<int>(first == i));
    }

    auto const node = comm::world().node();
    auto const on   = std::count(hosts.begin(), hosts.end(), comm::hostname());
    EXPECT_EQ(node.size(), on);
    EXPECT_EQ(node.rank() == 0, comm::is_node_leader());
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    comm::init(argc, argv);
    auto const ret = RUN_ALL_TESTS();
    comm::finalize();
    return ret;
}
