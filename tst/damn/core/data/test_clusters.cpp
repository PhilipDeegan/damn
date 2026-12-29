// a level's patches into clusters: the keys per mode
#include "damn/core/data/clusters.hpp"
#include "damn/core/geometry/box.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <limits>
#include <set>
#include <stdexcept>

namespace damn::core
{
namespace
{
    using Box2 = Box<int, 2>;

    // a 4 x 4 level of 8 cell patches, its lower corner at -16 (negative indices)
    template<typename Key>
    std::size_t keys_of(Key&& key)
    {
        std::set<ClusterKey<2>> keys;
        std::size_t i = 0;
        for (int x = -2; x < 2; ++x)
            for (int y = -2; y < 2; ++y, ++i)
                keys.insert(key(Box2{{8 * x, 8 * y}, {8 * x + 7, 8 * y + 7}}, i));
        return keys.size();
    }

    std::size_t clusters_of(ClustersSpec const* const spec)
    {
        return keys_of([&](auto const& box, std::size_t i) { return cluster_key(spec, box, i); });
    }

    std::size_t storages_of(ClustersSpec const* const spec)
    {
        return keys_of([&](auto const& box, std::size_t) { return storage_key(spec, box); });
    }
} // namespace

TEST(Clusters, aClusterPerMode)
{
    EXPECT_EQ(clusters_of(nullptr), 16u);
    auto const patch = ClustersSpec::of<ClustersMode::patch>({});
    EXPECT_EQ(clusters_of(&patch), 16u);
    auto const all = ClustersSpec::of<ClustersMode::all>({});
    EXPECT_EQ(clusters_of(&all), 1u);
    auto const blocks = ClustersSpec::of<ClustersMode::blocks>({.cells = 16});
    EXPECT_EQ(clusters_of(&blocks), 4u); // 2 x 2 patches each, across 0 too
    auto const ones = ClustersSpec::of<ClustersMode::blocks>({.cells = 8});
    EXPECT_EQ(clusters_of(&ones), 16u);
    auto const coupling = ClustersSpec::of<ClustersMode::coupling>({});
    EXPECT_EQ(clusters_of(&coupling), 1u);
}

TEST(Clusters, storageIsTheLevelsButForAllAndBlocks)
{
    EXPECT_EQ(storages_of(nullptr), 1u);
    auto const patch = ClustersSpec::of<ClustersMode::patch>({});
    EXPECT_EQ(storages_of(&patch), 1u);
    auto const coupling = ClustersSpec::of<ClustersMode::coupling>({});
    EXPECT_EQ(storages_of(&coupling), 1u);
    auto const blocks = ClustersSpec::of<ClustersMode::blocks>({.cells = 16});
    EXPECT_EQ(storages_of(&blocks), 4u);
}

TEST(Clusters, blocksWhateverThePatchesExtents)
{
    auto const spec = ClustersSpec::of<ClustersMode::blocks>({.cells = 8});
    Box<int, 1> const narrow{{0}, {7}}, wide{{8}, {23}}, inside{{4}, {7}};
    EXPECT_NE(cluster_key(&spec, narrow, 0), cluster_key(&spec, wide, 1));
    EXPECT_NE(storage_key(&spec, narrow), storage_key(&spec, wide));
    EXPECT_EQ(cluster_key(&spec, narrow, 0), cluster_key(&spec, inside, 1));
    EXPECT_EQ(storage_key(&spec, narrow), storage_key(&spec, inside));
}

TEST(Clusters, blocksFloorAtTheLargestCells)
{
    auto const spec = ClustersSpec::of<ClustersMode::blocks>(
        {.cells = static_cast<std::size_t>(std::numeric_limits<int>::max())});
    EXPECT_EQ(cluster_key(&spec, Box<int, 1>{{1}, {2}}, 0)[0], 0);
    EXPECT_EQ(cluster_key(&spec, Box<int, 1>{{-2}, {-1}}, 0)[0], -1);
    auto const eights = ClustersSpec::of<ClustersMode::blocks>({.cells = 8});
    EXPECT_EQ(cluster_key(&eights, Box<int, 1>{{-8}, {-1}}, 0)[0], -1);
    EXPECT_EQ(cluster_key(&eights, Box<int, 1>{{-9}, {-1}}, 0)[0], -2);
}

TEST(Clusters, validate)
{
    EXPECT_THROW(ClustersBlocks{.cells = 0}.validate(), std::runtime_error);
    EXPECT_NO_THROW(ClustersBlocks{.cells = 1}.validate());
    auto const largest = static_cast<std::size_t>(std::numeric_limits<int>::max());
    EXPECT_NO_THROW(ClustersBlocks{.cells = largest}.validate());
    EXPECT_THROW(ClustersBlocks{.cells = largest + 1}.validate(), std::runtime_error);
    EXPECT_THROW(ClustersCoupling{.retune = 1}.validate(), std::runtime_error);
    EXPECT_THROW(ClustersCoupling{.margin = -2}.validate(), std::runtime_error);
    EXPECT_THROW(ClustersCoupling{.lag = 10}.validate(), std::runtime_error);
    EXPECT_NO_THROW((ClustersCoupling{.margin = 8, .lag = 9, .retune = 2}.validate()));
}
} // namespace damn::core


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
