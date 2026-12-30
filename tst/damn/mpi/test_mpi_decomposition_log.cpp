// a decomposition log's lines over any number of ranks, level 0 a patch per rank: one per change
//  or when always, the busy time per patch summed onto rank 0's line

#include "damn/core/geometry/box.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/decomposition_log.hpp"
#include "damn/amr/hierarchy.hpp"
#include "damn/amr/topology.hpp"

#include "damn/comm/comm.hpp"
#include "damn/mpi/decomposition_log.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace
{
using Box2 = damn::core::Box<int, 2>;

// level 0: 8 x 8 cells per rank along x
damn::amr::cartesian::Hierarchy<2> per_rank()
{
    auto const n = damn::comm::size();
    damn::amr::cartesian::Hierarchy<2> h;
    h.rank           = damn::comm::rank();
    h.n_ranks        = n;
    h.topology       = damn::amr::single_node(n);
    h.boxes.domain   = Box2{{0, 0}, {8 * n - 1, 7}};
    h.boxes.periodic = {true, true};
    h.boxes.ratio    = 2;
    damn::amr::Level<2> level{0, {}};
    for (int r = 0; r < n; ++r)
        level.patches.push_back(
            {Box2{{8 * r, 0}, {8 * r + 7, 7}}, r, static_cast<std::uint32_t>(r)});
    damn::amr::set_level(h.boxes, level);
    return h;
}

std::vector<std::string> lines_of(std::string const& path)
{
    std::vector<std::string> lines;
    std::ifstream in{path};
    for (std::string line; std::getline(in, line);)
        lines.push_back(line);
    return lines;
}
} // namespace

TEST(DecompositionLog, everyIsNotNegative)
{
    EXPECT_THROW(std::ignore = damn::amr::DecompositionLog<2>::from("x", -1), std::runtime_error);
}

TEST(DecompositionLog, aLinePerChangeOrWhenAlwaysWithTheBusyTimeSinceTheLast)
{
    auto const n    = damn::comm::size();
    auto const path = (std::filesystem::temp_directory_path()
                       / ("damn_decomposition_log." + std::to_string(n) + ".jsonl"))
                          .string();
    auto h          = per_rank();
    auto log        = damn::amr::DecompositionLog<2>::from(path, 0);
    damn::mpi::open_log(log, h);
    std::vector<double> const dl{.1, .1};
    auto const cells = [](std::size_t, auto const& boxes) {
        std::vector<double> w;
        for (auto const& b : boxes)
            w.push_back(static_cast<double>(b.size()));
        return w;
    };
    auto const fields = [](std::ostream& os) { os << R"(,"client":7)"; };
    auto const line   = [&](std::string const& event, int const step, bool const always) {
        damn::mpi::record(log, h,
                          {.event = event, .step = step, .always = always, .cell_width = dl}, 2,
                          cells, fields);
    };

    line("init", 0, false);
    log.busy_of(0, h.boxes.levels[0].patches[static_cast<std::size_t>(h.rank)].box) = h.rank + 1;
    line("regrid", 2, false); // unchanged: none, the busy time kept
    line("sample", 3, true);
    damn::comm::barrier();

    if (h.rank != 0)
        return;
    auto const lines = lines_of(path);
    ASSERT_EQ(lines.size(), 2u);
    EXPECT_NE(lines[0].find(R"("event":"init")"), std::string::npos);
    EXPECT_EQ(lines[0].find("migration"), std::string::npos); // none before
    auto const& sample = lines[1];
    EXPECT_NE(sample.find(R"("event":"sample")"), std::string::npos);
    EXPECT_NE(sample.find(R"("client":7)"), std::string::npos);
    EXPECT_NE(sample.find(R"("busy_steps":3)"), std::string::npos);
    std::string busy = R"("busy":[)";
    for (int r = 0; r < n; ++r)
        busy += (r ? "," : "") + std::to_string(r + 1);
    EXPECT_NE(sample.find(busy + "]"), std::string::npos) << sample;
    EXPECT_NE(sample.find("migration"), std::string::npos);
    std::filesystem::remove(path);
}

TEST(DecompositionLog, aRemovedLevelsBusyTimeIsWrittenAndAFailedWriteKeepsTheLog)
{
    auto const n    = damn::comm::size();
    auto const dir  = std::filesystem::temp_directory_path() / "damn_decomposition_log_dir";
    auto const path = (dir / ("removed." + std::to_string(n) + ".jsonl")).string();
    if (damn::comm::rank() == 0)
        std::filesystem::remove_all(dir);
    damn::comm::barrier();

    auto h             = per_rank();
    h.boxes.max_levels = 2;
    damn::amr::set_level(h.boxes, damn::amr::Level<2>{1, {{Box2{{0, 0}, {7, 7}}, 0, 0}}});
    auto log = damn::amr::DecompositionLog<2>::from(path, 0);
    EXPECT_THROW(damn::mpi::open_log(log, h), std::runtime_error); // no directory: every rank
    std::vector<double> const dl{.1, .1};
    auto const cells
        = [](std::size_t, auto const& boxes) { return std::vector<double>(boxes.size(), 1.); };
    auto const none = [](std::ostream&) {};
    auto const line = [&](std::string const& event, int const step) {
        damn::mpi::record(log, h, {.event = event, .step = step, .always = true, .cell_width = dl},
                          2, cells, none);
    };
    EXPECT_THROW(line("init", 0), std::runtime_error);
    EXPECT_FALSE(log.last.has_value()); // as it was

    if (damn::comm::rank() == 0)
        std::filesystem::create_directories(dir);
    damn::comm::barrier();
    damn::mpi::open_log(log, h);
    line("init", 0);
    if (h.rank == 0)
        log.busy_of(1, Box2{{0, 0}, {7, 7}}) = 5;
    damn::amr::remove_finer_levels(h.boxes, 0);
    line("regrid", 1);
    damn::comm::barrier();

    if (h.rank == 0)
    {
        auto const lines = lines_of(path);
        ASSERT_EQ(lines.size(), 2u);
        EXPECT_NE(lines[1].find(R"("removed_levels":[{"level":1,"busy":[5])"), std::string::npos)
            << lines[1];
        std::filesystem::remove_all(dir);
    }
}

int main(int argc, char** argv)
{
    damn::comm::init(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    int const result = RUN_ALL_TESTS();
    damn::comm::finalize();
    return result;
}
