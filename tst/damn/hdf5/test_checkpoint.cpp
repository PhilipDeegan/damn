// damn::hdf5 checkpoints: a level's resources by name, written then read back into fresh patch
// data on the same patches: a C ordered field through its box_span (in place) with its ghosts
// (its checkpoint_box), an x fastest one through value() (staged) on its domain only, items
// through their columns (resized, then in place), a column of a type HDF5 has none for as its
// bytes (raw); ranks without patches take part. Any number of ranks

#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/memory/box_span.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_data.hpp"

#include "damn/comm/comm.hpp"

#include "damn/hdf5/checkpoint.hpp"
#include "damn/hdf5/h5_file.hpp"

#include "tst/damn/amr/toy.hpp"

#include "mkn/kul/strided_span.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace toy
{
// a field in C order (the last direction fastest), as damn's NdArray: in place through box_span
struct CField
{
    int gw = 2;
    std::vector<double> v{};
};
inline Box2 domain_box(CField const&, Box2 const& cells)
{
    return cells;
}
inline Box2 ghost_box(CField const& f, Box2 const& cells)
{
    return damn::core::grow(cells, f.gw);
}
inline Box2 checkpoint_box(CField const& f, Box2 const& cells) // its ghosts too
{
    return ghost_box(f, cells);
}
inline damn::core::BoxSpan<double, 2> box_span(CField& f, Box2 const& cells)
{
    return {f.v.data(), ghost_box(f, cells)};
}
inline double& value(CField& f, Box2 const& cells, Point2 const& p)
{
    return box_span(f, cells)(p);
}
inline double const& value(CField const& f, Box2 const& cells, Point2 const& p)
{
    return damn::core::BoxSpan<double const, 2>{f.v.data(), ghost_box(f, cells)}(p);
}

// toy particles as columns: an Item's members, one row per item
template<typename P>
void columns_of(P& p, auto&& fn)
{
    auto const n   = p.items.size();
    auto* const it = p.items.data();
    auto const of  = [&](auto* const first) {
        return mkn::kul::StridedSpan<std::remove_reference_t<decltype(*first)>>{n ? first : nullptr,
                                                                                n, sizeof(Item)};
    };
    fn("cell_x", of(n ? &it->cell[0] : nullptr));
    fn("cell_y", of(n ? &it->cell[1] : nullptr));
    fn("origin_x", of(n ? &it->origin[0] : nullptr));
    fn("from_patch", of(n ? &it->from_patch : nullptr));
}
inline void for_each_column(Particles& p, auto&& fn)
{
    columns_of(p, fn);
}
inline void for_each_column(Particles const& p, auto&& fn)
{
    columns_of(p, fn);
}
inline void resize_columns(Particles& p, std::size_t const n)
{
    p.items.resize(n);
}

// values of 6 and 17 bytes, no HDF5 type: written raw
struct Bytes6
{
    std::array<std::uint16_t, 3> w;
    bool operator==(Bytes6 const&) const = default;
};
struct Bytes17
{
    std::array<std::uint8_t, 17> w;
    bool operator==(Bytes17 const&) const = default;
};
struct RawColumns
{
    std::vector<Bytes6> v;
    std::vector<Bytes17> x;
};
inline void for_each_column(RawColumns& r, auto&& fn)
{
    fn("w", mkn::kul::StridedSpan<Bytes6>{r.v.data(), r.v.size(), sizeof(Bytes6)});
    fn("x", mkn::kul::StridedSpan<Bytes17>{r.x.data(), r.x.size(), sizeof(Bytes17)});
}
inline void for_each_column(RawColumns const& r, auto&& fn)
{
    fn("w", mkn::kul::StridedSpan<Bytes6 const>{r.v.data(), r.v.size(), sizeof(Bytes6)});
    fn("x", mkn::kul::StridedSpan<Bytes17 const>{r.x.data(), r.x.size(), sizeof(Bytes17)});
}
inline void resize_columns(RawColumns& r, std::size_t const n)
{
    r.v.resize(n);
    r.x.resize(n);
}

struct CheckpointData
{
    CField E;
    Field B{{true, false}}; // x fastest: staged
    Particles parts;
    RawColumns raw;
};
inline void for_each_resource(CheckpointData& d, auto&& fn)
{
    fn("E", d.E);
    fn("B", d.B);
    fn("parts", d.parts);
    fn("raw", d.raw);
}

// "raw" with an x of 16 bytes, not 17: written as one, read as another
struct NarrowerColumns
{
    std::vector<Bytes6> v;
    std::vector<std::array<std::uint8_t, 16>> x;
};
inline void for_each_column(NarrowerColumns& r, auto&& fn)
{
    using X = std::array<std::uint8_t, 16>;
    fn("w", mkn::kul::StridedSpan<Bytes6>{r.v.data(), r.v.size(), sizeof(Bytes6)});
    fn("x", mkn::kul::StridedSpan<X>{r.x.data(), r.x.size(), sizeof(X)});
}
inline void for_each_column(NarrowerColumns const& r, auto&& fn)
{
    using X = std::array<std::uint8_t, 16>;
    fn("w", mkn::kul::StridedSpan<Bytes6 const>{r.v.data(), r.v.size(), sizeof(Bytes6)});
    fn("x", mkn::kul::StridedSpan<X const>{r.x.data(), r.x.size(), sizeof(X)});
}
inline void resize_columns(NarrowerColumns& r, std::size_t const n)
{
    r.v.resize(n);
    r.x.resize(n);
}
struct NarrowerData
{
    NarrowerColumns raw;
};
inline void for_each_resource(NarrowerData& d, auto&& fn)
{
    fn("raw", d.raw);
}

// "raw" with w only: written first, then rewritten with x too
struct OnlyWColumns
{
    std::vector<Bytes6> v;
};
inline void for_each_column(OnlyWColumns& r, auto&& fn)
{
    fn("w", mkn::kul::StridedSpan<Bytes6>{r.v.data(), r.v.size(), sizeof(Bytes6)});
}
inline void for_each_column(OnlyWColumns const& r, auto&& fn)
{
    fn("w", mkn::kul::StridedSpan<Bytes6 const>{r.v.data(), r.v.size(), sizeof(Bytes6)});
}
inline void resize_columns(OnlyWColumns& r, std::size_t const n)
{
    r.v.resize(n);
}
struct OnlyWData
{
    OnlyWColumns raw;
};
inline void for_each_resource(OnlyWData& d, auto&& fn)
{
    fn("raw", d.raw);
}
} // namespace toy

namespace damn::hdf5
{
namespace
{
    using Box2         = core::Box<int, 2>;
    auto constexpr nan = std::numeric_limits<double>::quiet_NaN();

    toy::CheckpointData allocate_one(amr::Patch<2> const& p)
    {
        toy::CheckpointData d;
        d.E.v.assign(ghost_box(d.E, p.box).size(), nan);
        d.B.v.assign(ghost_box(d.B, p.box).size(), nan);
        return d;
    }

    double e_of(toy::Point2 const& p)
    {
        return 1000. * p[0] + p[1];
    }
    double b_of(toy::Point2 const& p)
    {
        return -1000. * p[1] + p[0];
    }

    void fill(toy::CheckpointData& d, amr::Patch<2> const& p)
    {
        core::for_each_point(ghost_box(d.E, p.box), // ghosts too: E's checkpoint box
                             [&](auto const& pt) { value(d.E, p.box, pt) = e_of(pt); });
        core::for_each_point(domain_box(d.B, p.box),
                             [&](auto const& pt) { value(d.B, p.box, pt) = b_of(pt); });
        for (std::uint32_t i = 0; i < 2 * p.id + 1; ++i)
            d.parts.items.push_back(
                {{p.box.lower[0] + int(i), p.box.lower[1]}, {int(i), -int(i)}, p.id});
        for (std::uint16_t i = 0; i < p.id + 2; ++i)
        {
            d.raw.v.push_back(
                {{static_cast<std::uint16_t>(p.id), i, static_cast<std::uint16_t>(0xffff - i)}});
            auto& x = d.raw.x.emplace_back();
            for (std::size_t b = 0; b < x.w.size(); ++b)
                x.w[b] = static_cast<std::uint8_t>(p.id * 31 + i * 17 + b);
        }
    }

    void round_trip(int const n_patches)
    {
        int const rank = damn::comm::rank(), size = damn::comm::size();
        std::string const name = "test_damn_checkpoint_n" + std::to_string(size) + ".h5";

        std::vector<Box2> boxes;
        std::vector<int> owners;
        for (int k = 0; k < n_patches; ++k)
        {
            boxes.push_back({std::array{10 * k, 0}, std::array{10 * k + 9, 5 + k}});
            owners.push_back((n_patches - 1 - k) % size);
        }
        auto const level = amr::make_level(1, boxes, owners);
        std::vector<std::string> const names{"E", "B", "parts", "raw"};

        {
            auto ld = amr::allocate(level, rank, allocate_one);
            for (std::size_t i = 0; i < ld.data.size(); ++i)
                fill(ld.data[i], ld.patches[i]);
            h5::HighFiveFile file{name, h5::HiFile::Create | h5::HiFile::Truncate};
            write_checkpoint(file, "/t", level, ld, names);
        }
        damn::comm::barrier();

        auto ld = amr::allocate(level, rank, allocate_one); // fresh: NaN, no items
        {
            h5::HighFiveFile file{name, h5::HiFile::ReadOnly};
            read_checkpoint(LevelCheckpoint{file, "/t", level, ld, names});
        }
        for (std::size_t i = 0; i < ld.data.size(); ++i)
        {
            auto const& p = ld.patches[i];
            auto& d       = ld.data[i];
            core::for_each_point(ghost_box(d.E, p.box), [&](auto const& pt) {
                EXPECT_EQ(value(d.E, p.box, pt), e_of(pt)); // its checkpoint box: the ghosts
            });
            core::for_each_point(ghost_box(d.B, p.box), [&](auto const& pt) {
                auto const v = value(d.B, p.box, pt);
                if (core::isIn(pt, domain_box(d.B, p.box)))
                    EXPECT_EQ(v, b_of(pt));
                else
                    EXPECT_TRUE(std::isnan(v)); // domain only: no ghosts
            });
            auto expect = allocate_one(p);
            fill(expect, p);
            ASSERT_EQ(d.parts.items.size(), expect.parts.items.size());
            for (std::size_t j = 0; j < d.parts.items.size(); ++j)
            {
                EXPECT_EQ(d.parts.items[j].cell, expect.parts.items[j].cell);
                EXPECT_EQ(d.parts.items[j].origin[0], expect.parts.items[j].origin[0]);
                EXPECT_EQ(d.parts.items[j].origin[1], 0); // not a column: not read
                EXPECT_EQ(d.parts.items[j].from_patch, p.id);
            }
            EXPECT_EQ(d.raw.v, expect.raw.v); // bit for bit
            EXPECT_EQ(d.raw.x, expect.raw.x);
        }

        // another schema than written: refused on every rank holding the resource (each by
        //  itself: no collective), read on none
        {
            auto narrower
                = amr::allocate(level, rank, [](auto const&) { return toy::NarrowerData{}; });
            h5::HighFiveFile file{name, h5::HiFile::ReadOnly};
            std::string what;
            try
            {
                read_checkpoint(
                    LevelCheckpoint{file, "/t", level, narrower, std::vector<std::string>{"raw"}});
            }
            catch (std::runtime_error const& e)
            {
                what = e.what();
            }
            if (narrower.data.empty())
                EXPECT_EQ(what, "");
            else
                EXPECT_NE(what.find("written as"), std::string::npos) << what;
        }

        // other patches than written: refused
        auto const other = amr::make_level(1, std::vector<Box2>{boxes[0]}, std::vector<int>{0});
        auto other_ld    = amr::allocate(other, rank, allocate_one);
        {
            h5::HighFiveFile file{name, h5::HiFile::ReadOnly};
            EXPECT_THROW(read_checkpoint(file, "/t", other, other_ld, names), std::runtime_error);
        }
        damn::comm::barrier();
        if (rank == 0)
            std::filesystem::remove(name);
    }
} // namespace

// a resource rewritten in place: its schema the last write's, a rewrite refused (a column's
//  width) leaving the one before it readable
TEST(Checkpoint, schemaFollowsRewrites)
{
    int const rank = damn::comm::rank(), size = damn::comm::size();
    std::string const name = "test_damn_checkpoint_rewrite_n" + std::to_string(size) + ".h5";
    std::vector<Box2> boxes;
    std::vector<int> owners;
    for (int k = 0; k < 3; ++k)
    {
        boxes.push_back({std::array{10 * k, 0}, std::array{10 * k + 9, 5}});
        owners.push_back(k % size);
    }
    auto const level = amr::make_level(1, boxes, owners);
    std::vector<std::string> const raw{"raw"};
    auto const full = [&]() {
        auto ld = amr::allocate(level, rank, allocate_one);
        for (std::size_t i = 0; i < ld.data.size(); ++i)
            fill(ld.data[i], ld.patches[i]);
        return ld;
    };
    auto const read_full = [&]() {
        auto ld = amr::allocate(level, rank, allocate_one);
        h5::HighFiveFile file{name, h5::HiFile::ReadOnly};
        read_checkpoint(LevelCheckpoint{file, "/t", level, ld, raw});
        auto const expect = full();
        for (std::size_t i = 0; i < ld.data.size(); ++i)
        {
            EXPECT_EQ(ld.data[i].raw.v, expect.data[i].raw.v);
            EXPECT_EQ(ld.data[i].raw.x, expect.data[i].raw.x);
        }
    };
    {
        auto ld = amr::allocate(level, rank, [](auto const&) { return toy::OnlyWData{}; });
        auto const with_x = full();
        for (std::size_t i = 0; i < ld.data.size(); ++i)
            ld.data[i].raw.v = with_x.data[i].raw.v;
        h5::HighFiveFile file{name, h5::HiFile::Create | h5::HiFile::Truncate};
        write_checkpoint(file, "/t", level, ld, raw);
    }
    damn::comm::barrier();
    {
        auto ld = full(); // x added: the schema now w and x
        h5::HighFiveFile file{name, h5::HiFile::ReadWrite};
        write_checkpoint(file, "/t", level, ld, raw);
    }
    damn::comm::barrier();
    read_full();
    damn::comm::barrier();
    {
        auto ld = amr::allocate(level, rank, [](auto const&) { return toy::NarrowerData{}; });
        auto const with_x = full();
        for (std::size_t i = 0; i < ld.data.size(); ++i)
        {
            ld.data[i].raw.v = with_x.data[i].raw.v; // the same rows: x's width refused
            for (auto& w : ld.data[i].raw.v)         // and w other values, none of them written
                w = {};
            ld.data[i].raw.x.resize(with_x.data[i].raw.x.size());
        }
        h5::HighFiveFile file{name, h5::HiFile::ReadWrite};
        EXPECT_THROW(write_checkpoint(file, "/t", level, ld, raw), std::runtime_error);
    }
    damn::comm::barrier();
    read_full(); // as before the refused rewrite
    damn::comm::barrier();
    if (rank == 0)
        std::filesystem::remove(name);
}

TEST(Checkpoint, fieldsAndColumnsRoundTrip)
{
    round_trip(7);
}

TEST(Checkpoint, ranksWithoutPatchesTakePart)
{
    round_trip(2);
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
