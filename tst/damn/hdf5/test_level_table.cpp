// damn::hdf5 level tables: a level's patches' rows (members of an array of structs, through
// strided spans, and a contiguous column) written by their owners straight from memory, the
// level (boxes, ids, owners, offsets) with them, then read back by any rank, its own patches or
// another's, into memory in place; fields' domains from their ghost buffers (n dimensional
// memory selections), in C order; any number of ranks

#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/memory/box_span.hpp"

#include "damn/amr/hierarchy.hpp"

#include "damn/comm/comm.hpp"

#include "damn/hdf5/h5_file.hpp"
#include "damn/hdf5/level_table.hpp"

#include "mkn/kul/strided_span.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace damn::hdf5
{
namespace
{
    struct Item // as a particle: mixed members, padding
    {
        double w;
        int c;
        std::array<double, 2> d;
    };

    std::size_t rows_of(std::uint32_t const id)
    {
        return 3 * id + 1;
    }

    Item item(std::uint32_t const id, std::size_t const i)
    {
        return {id + 0.5 * i, int(100 * id + i), {-1. * i, 1000. * id + i}};
    }

    std::vector<Item> items_of(std::uint32_t const id)
    {
        std::vector<Item> out(rows_of(id));
        for (std::size_t i = 0; i < out.size(); ++i)
            out[i] = item(id, i);
        return out;
    }

    template<typename T>
    auto member(std::vector<Item>& v, T Item::* const m)
    {
        return mkn::kul::strided_span(&(v[0].*m), v.size(), sizeof(Item));
    }
} // namespace

TEST(LevelTable, ownersWriteFromMemoryAnyRankReadsIntoMemory)
{
    int const rank = damn::comm::rank(), size = damn::comm::size();
    std::string const name = "test_damn_level_table_n" + std::to_string(size) + ".h5";

    // 7 patches round robin, patch k's id k, its rows 3k + 1
    std::vector<core::Box<int, 1>> boxes;
    std::vector<int> owners;
    for (int k = 0; k < 7; ++k)
    {
        boxes.push_back({std::array{10 * k}, std::array{10 * k + 9}});
        owners.push_back(k % size);
    }
    auto const level = amr::make_level(2, boxes, owners);

    std::vector<std::vector<Item>> local; // this rank's, in level order
    std::vector<std::uint64_t> local_rows;
    for (auto const& p : level.patches)
        if (p.rank == rank)
        {
            local.push_back(items_of(p.id));
            local_rows.push_back(rows_of(p.id));
        }

    {
        auto const rows   = level_rows(level, rank, local_rows);
        auto const& table = rows.table;
        ASSERT_EQ(table.patches(), level.patches.size());
        for (std::size_t k = 0; k < level.patches.size(); ++k)
            EXPECT_EQ(table.rows(k), rows_of(level.patches[k].id));

        h5::HighFiveFile file{name, h5::HiFile::Create | h5::HiFile::Truncate};
        write_level(file, "/level2", rows);
        write_boxes(file, "/level2/clustered", boxes); // a list of boxes

        std::vector<mkn::kul::StridedSpan<double const>> w, dy;
        std::vector<mkn::kul::StridedSpan<int const>> c;
        for (auto& v : local)
        {
            w.push_back(member(v, &Item::w));
            c.push_back(member(v, &Item::c));
            dy.push_back(mkn::kul::strided_span<double const>(&v[0].d[1], v.size(), sizeof(Item)));
        }
        write_rows(file, "/level2/w", rows, w);
        write_rows(file, "/level2/c", rows, c);
        write_rows(file, "/level2/d_y", rows, dy);

        std::vector<mkn::kul::StridedSpan<double const>> columns; // contiguous
        std::vector<std::vector<double>> per_patch;
        columns.reserve(local_rows.size());
        per_patch.reserve(local_rows.size());
        for (auto const n : local_rows)
            per_patch.emplace_back(n, 10. * rank);
        for (auto const& v : per_patch)
            columns.push_back(mkn::kul::strided_span(v.data(), v.size(), sizeof(double)));
        write_rows(file, "/level2/column", rows, columns);
    }
    damn::comm::barrier();

    {
        h5::HighFiveFile file{name, h5::HiFile::ReadOnly};
        auto const stored = read_level<1>(file, "/level2", 2);
        EXPECT_EQ(stored.level.number, 2);
        ASSERT_EQ(stored.level.patches, level.patches);
        EXPECT_EQ(read_boxes<1>(file, "/level2/clustered"), boxes);

        for (std::size_t k = 0; k < stored.level.patches.size(); ++k) // every patch, any owner
        {
            auto const id = stored.level.patches[k].id;
            std::vector<Item> back(stored.table.rows(k), Item{-9, -9, {-9, -9}});
            read_rows(file, "/level2/w", stored.table.offset(k), member(back, &Item::w));
            read_rows(file, "/level2/c", stored.table.offset(k), member(back, &Item::c));
            read_rows(file, "/level2/d_y", stored.table.offset(k),
                      mkn::kul::strided_span(&back[0].d[1], back.size(), sizeof(Item)));
            for (std::size_t i = 0; i < back.size(); ++i)
            {
                auto const expect = item(id, i);
                EXPECT_EQ(back[i].w, expect.w);
                EXPECT_EQ(back[i].c, expect.c);
                EXPECT_EQ(back[i].d[1], expect.d[1]);
                EXPECT_EQ(back[i].d[0], -9.); // not read: untouched
            }

            std::vector<double> column(stored.table.rows(k));
            read_rows(file, "/level2/column", stored.table.offset(k),
                      mkn::kul::strided_span(column.data(), column.size(), sizeof(double)));
            for (auto const v : column)
                EXPECT_EQ(v, 10. * stored.level.patches[k].rank);
        }

        std::vector<double> past(1);
        EXPECT_THROW(read_rows(file, "/level2/w", stored.table.total(),
                               mkn::kul::strided_span(past.data(), 1, sizeof(double))),
                     std::runtime_error);
    }
    damn::comm::barrier();
    if (rank == 0)
        std::filesystem::remove(name);
}

TEST(LevelTable, aFieldsDomainFromItsGhostBuffer)
{
    // 2d "fields": a buffer over the ghost box (2 ghosts), the domain written as rows in C order,
    //  read back in place into a fresh buffer, its ghosts untouched
    int const rank = damn::comm::rank(), size = damn::comm::size();
    std::string const name = "test_damn_level_table_fields_n" + std::to_string(size) + ".h5";
    using Box2             = core::Box<int, 2>;

    std::vector<Box2> boxes;
    std::vector<int> owners;
    for (int k = 0; k < 5; ++k)
    {
        boxes.push_back({std::array{8 * k, 0}, std::array{8 * k + 7, 4 + k}}); // 8 x (5 + k)
        owners.push_back((k + 1) % size);
    }
    auto const level = amr::make_level(0, boxes, owners);
    auto const value = [](auto const& p) { return 1000. * p[0] + p[1]; };

    std::vector<std::vector<double>> buffers; // this rank's
    std::vector<core::BoxRegion<double const, 2>> regions;
    std::vector<std::uint64_t> local_rows;
    for (auto const& p : level.patches)
        if (p.rank == rank)
        {
            auto const ghost = core::grow(p.box, 2);
            auto& b          = buffers.emplace_back(ghost.size(), -1.);
            core::BoxSpan<double, 2> const span{b.data(), ghost};
            core::for_each_point(p.box, [&](auto const& pt) { span(pt) = value(pt); });
            core::BoxSpan<double const, 2> const read_only = span;
            regions.push_back(core::region(read_only, p.box));
            local_rows.push_back(p.box.size());
        }

    {
        auto const rows = level_rows(level, rank, local_rows);
        h5::HighFiveFile file{name, h5::HiFile::Create | h5::HiFile::Truncate};
        write_level(file, "/level0", rows);
        write_rows(file, "/level0/f", rows, regions);
    }
    damn::comm::barrier();

    {
        h5::HighFiveFile file{name, h5::HiFile::ReadOnly};
        auto const stored = read_level<2>(file, "/level0", 0);
        for (std::size_t k = 0; k < stored.level.patches.size(); ++k)
        {
            auto const& p    = stored.level.patches[k];
            auto const ghost = core::grow(p.box, 2);
            std::vector<double> b(ghost.size(), -7.);
            core::BoxSpan<double, 2> const span{b.data(), ghost};
            read_rows(file, "/level0/f", stored.table.offset(k), core::region(span, p.box));
            core::for_each_point(ghost, [&](auto const& pt) {
                auto const inside = core::isIn(pt, p.box);
                EXPECT_EQ(span(pt), inside ? value(pt) : -7.); // ghosts not written
            });

            std::vector<double> flat(p.box.size()); // the rows: the domain in C order
            read_rows(file, "/level0/f", stored.table.offset(k),
                      mkn::kul::strided_span(flat.data(), flat.size(), sizeof(double)));
            std::size_t i = 0;
            core::for_each_point(p.box, [&](auto const& pt) { EXPECT_EQ(flat[i++], value(pt)); });
        }
    }
    damn::comm::barrier();
    if (rank == 0)
        std::filesystem::remove(name);
    EXPECT_THROW(std::ignore = core::region(core::BoxSpan<double, 2>{nullptr, boxes[0]},
                                            core::grow(boxes[0], 1)),
                 std::runtime_error);
}

TEST(LevelTable, rowsMustMatchThePatches)
{
    int const rank = damn::comm::rank(), size = damn::comm::size();
    std::vector<core::Box<int, 1>> boxes{{std::array{0}, std::array{9}}};
    auto const level = amr::make_level(0, boxes, std::vector<int>{0});
    std::vector<std::uint64_t> const none, two{1, 2};
    if (size == 1)
    {
        EXPECT_THROW(std::ignore = level_rows(level, rank, none), std::runtime_error);
        EXPECT_THROW(std::ignore = level_rows(level, rank, two), std::runtime_error);
    }
    auto const rows = level_rows(level, rank, rank == 0 ? std::vector<std::uint64_t>{4} : none);
    EXPECT_EQ(rows.table.total(), 4u);
}

// raw rows (a type without an HDF5 type) read back at their own width only: another would read
//  part of each value
TEST(LevelTable, rawRowsReadAtTheirWidth)
{
    struct Bytes6
    {
        std::array<std::uint16_t, 3> w;
    };
    struct Bytes4
    {
        std::array<std::uint16_t, 2> w;
    };
    int const rank = damn::comm::rank(), size = damn::comm::size();
    std::string const name = "test_damn_level_table_raw_n" + std::to_string(size) + ".h5";
    std::vector<core::Box<int, 1>> boxes{{std::array{0}, std::array{9}}};
    auto const level = amr::make_level(0, boxes, std::vector<int>{0});
    std::vector<Bytes6> const written{{{1, 2, 3}}, {{4, 5, 6}}};
    {
        auto const rows = level_rows(level, rank,
                                     rank == 0 ? std::vector<std::uint64_t>{written.size()}
                                               : std::vector<std::uint64_t>{});
        std::vector<mkn::kul::StridedSpan<Bytes6 const>> spans;
        if (rank == 0)
            spans.push_back({written.data(), written.size(), sizeof(Bytes6)});
        h5::HighFiveFile file{name, h5::HiFile::Create | h5::HiFile::Truncate};
        write_rows(file, "/raw", rows, spans);
    }
    damn::comm::barrier();
    {
        h5::HighFiveFile file{name, h5::HiFile::ReadOnly};
        std::vector<Bytes6> six(written.size());
        read_rows(file, "/raw", 0, mkn::kul::StridedSpan<Bytes6>{six.data(), six.size(), 6});
        for (std::size_t i = 0; i < six.size(); ++i)
            EXPECT_EQ(six[i].w, written[i].w);
        std::vector<Bytes4> four(written.size());
        EXPECT_THROW(
            read_rows(file, "/raw", 0, mkn::kul::StridedSpan<Bytes4>{four.data(), four.size(), 4}),
            std::runtime_error);
        std::vector<std::uint8_t> bytes(written.size()); // a native type: one value per row
        EXPECT_THROW(read_rows(file, "/raw", 0,
                               mkn::kul::StridedSpan<std::uint8_t>{bytes.data(), bytes.size(), 1}),
                     std::runtime_error);
    }
    damn::comm::barrier();
    { // written over at another width: refused, the rows as they were
        auto const rows = level_rows(level, rank,
                                     rank == 0 ? std::vector<std::uint64_t>{written.size()}
                                               : std::vector<std::uint64_t>{});
        std::vector<Bytes4> const four{{{7, 7}}, {{7, 7}}};
        std::vector<mkn::kul::StridedSpan<Bytes4 const>> spans;
        if (rank == 0)
            spans.push_back({four.data(), four.size(), sizeof(Bytes4)});
        h5::HighFiveFile file{name, h5::HiFile::ReadWrite};
        EXPECT_THROW(write_rows(file, "/raw", rows, spans), std::runtime_error);
        std::vector<Bytes6> six(written.size());
        read_rows(file, "/raw", 0, mkn::kul::StridedSpan<Bytes6>{six.data(), six.size(), 6});
        for (std::size_t i = 0; i < six.size(); ++i)
            EXPECT_EQ(six[i].w, written[i].w);
    }
    damn::comm::barrier();
    if (rank == 0)
        std::filesystem::remove(name);
}

} // namespace damn::hdf5


int main(int argc, char** argv)
{
    damn::comm::init(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    auto const ret = RUN_ALL_TESTS();
    damn::comm::finalize();
    return ret;
}
