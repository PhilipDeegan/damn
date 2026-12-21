// the serial copy tests' brute force expectations with the patches spread over the ranks (round
// robin, uniform_level_0); any number of ranks, one checks the MPI path against the serial copies

#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (gpu::Vec_t: GPU builds)
#include "damn/core/exec/thread_pool.hpp"
#include "damn/core/memory/box_span.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/reduce.hpp"
#include "damn/mpi/copy.hpp"
#include "damn/mpi/inter_level.hpp"
#include "damn/mpi/outbox.hpp"
#include "damn/mpi/topology.hpp"

#include "tst/damn/amr/toy.hpp"

#include "mkn/kul/limits.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace damn::amr
{
namespace
{
    int mpi_rank()
    {
        return damn::comm::rank();
    }

    int mpi_size()
    {
        return damn::comm::size();
    }

    std::size_t sum_over_ranks(std::size_t const local)
    {
        return damn::comm::sum(local);
    }

    struct World
    {
        explicit World(bool const periodic)
            : h{make_hierarchy({periodic, periodic}, mpi_size())}
            , ld{allocate(h.levels[0], mpi_rank(), make_patch_data)}
            , n{make_neighbours(h, 0, mpi_rank(), mpi::topology(), reach)}
        {
        }

        Hierarchy<2> h;
        LevelData_t ld;
        Neighbours<2> n;
    };
} // namespace


TEST(MpiTopology, everyRankHasALocation)
{
    auto const t = mpi::topology();
    ASSERT_EQ(static_cast<int>(t.ranks.size()), mpi_size());
    for (int r = 0; r < mpi_size(); ++r)
        EXPECT_EQ(t.ranks[r].rank, r);
    EXPECT_EQ(distance(t, mpi_rank(), mpi_rank()), Distance::Local);
}


class MpiGhostFill : public ::testing::TestWithParam<std::tuple<std::string, bool>>
{
};

TEST_P(MpiGhostFill, ghostsGetTheNeighboursDomainValues)
{
    auto const& [name, periodic] = GetParam();
    World s{periodic};

    for_each_patch(s.ld, [&](auto const& patch, auto& data) {
        auto& f = field(data, name);
        core::for_each_point(domain_box(f, patch.box),
                             [&](auto const& p) { value(f, patch.box, p) = f_of(s.h, p); });
    });

    mpi::copy(fill_ghosts, s.n, same_names(name), s.ld);

    std::size_t n_filled = 0;
    for_each_patch(s.ld, [&](auto const& patch, auto& data) {
        auto& f         = field(data, name);
        auto const imgs = images(s.h, [&](auto const& p) { return domain_box(f, p.box); });
        core::for_each_point(ghost_box(f, patch.box), [&](auto const& p) {
            bool covered = false;
            for (auto const& [_, b] : imgs)
                covered = covered or isIn(p, b);
            auto const v = value(f, patch.box, p);
            if (covered)
            {
                EXPECT_EQ(v, f_of(s.h, p)) << name << " patch " << patch.id << " " << p;
                ++n_filled;
            }
            else
                EXPECT_TRUE(std::isnan(v)) << name << " patch " << patch.id << " " << p;
        });
    });
    EXPECT_GT(sum_over_ranks(n_filled), 0u);
}

// each patch's copy of a shared node different: the ghosts are those of one rank holding every
//  patch (each ghost point filled by the same image whatever the ranks)
TEST_P(MpiGhostFill, theRanksDoNotMatter)
{
    auto const& [name, periodic] = GetParam();
    auto const set               = [&](auto const& h, auto& ld) {
        for_each_patch(ld, [&](auto const& patch, auto& data) {
            auto& f = field(data, name);
            core::for_each_point(domain_box(f, patch.box), [&](auto const& p) {
                value(f, patch.box, p) = f_of(h, p) + 1e-3 * (patch.id + 1);
            });
        });
    };

    World s{periodic};
    set(s.h, s.ld);
    mpi::copy(fill_ghosts, s.n, same_names(name), s.ld);

    auto const h1 = make_hierarchy({periodic, periodic}); // every patch on this rank
    auto one      = allocate(h1.levels[0], 0, make_patch_data);
    auto n1       = neighbours_of(h1);
    set(h1, one);
    copy(fill_ghosts, n1, same_names(name), one);

    for (std::size_t i = 0; i < size(s.ld); ++i)
    {
        auto const& patch = s.ld.patches[i];
        auto const j      = static_cast<std::size_t>(
            std::find_if(one.patches.begin(), one.patches.end(),
                         [&](auto const& p) { return p.box == patch.box; })
            - one.patches.begin());
        ASSERT_LT(j, size(one)) << "patch " << patch.id;
        auto& f  = field(s.ld.data[i], name);
        auto& f1 = field(one.data[j], name);
        core::for_each_point(ghost_box(f, patch.box), [&](auto const& p) {
            auto const x = value(f, patch.box, p), y = value(f1, patch.box, p);
            EXPECT_TRUE(std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y)
                        or (std::isnan(x) and std::isnan(y)))
                << name << " patch " << patch.id << " " << p << " " << x << " vs " << y;
        });
    }
}

// a subgraph's copy fills a ghost point from the kept sources' images only, the rest unwritten
TEST_P(MpiGhostFill, aSubgraphMovesItsLinksOnly)
{
    auto const& [name, periodic] = GetParam();
    World s{periodic};
    auto const keep
        = [](auto const& dst, auto const& src) { return src.id % 2 == 0 and dst.id % 3 != 0; };
    auto sub = subgraph(s.n, keep);

    for_each_patch(s.ld, [&](auto const& patch, auto& data) {
        auto& f = field(data, name);
        core::for_each_point(domain_box(f, patch.box),
                             [&](auto const& p) { value(f, patch.box, p) = f_of(s.h, p); });
    });

    mpi::copy(fill_ghosts, sub, same_names(name), s.ld);

    std::size_t n_filled = 0, n_left = 0;
    for_each_patch(s.ld, [&](auto const& patch, auto& data) {
        auto& f         = field(data, name);
        auto const imgs = images(s.h, [&](auto const& p) { return domain_box(f, p.box); });
        core::for_each_point(ghost_box(f, patch.box), [&](auto const& p) {
            bool covered = isIn(p, domain_box(f, patch.box)); // its own, not a link
            for (auto const& [src, b] : imgs)
                covered = covered or (keep(patch, src) and isIn(p, b));
            auto const v = value(f, patch.box, p);
            if (covered)
            {
                EXPECT_EQ(v, f_of(s.h, p)) << name << " patch " << patch.id << " " << p;
                ++n_filled;
            }
            else
            {
                EXPECT_TRUE(std::isnan(v)) << name << " patch " << patch.id << " " << p;
                ++n_left;
            }
        });
    });
    EXPECT_GT(sum_over_ranks(n_filled), 0u);
    EXPECT_GT(sum_over_ranks(n_left), 0u);
}

INSTANTIATE_TEST_SUITE_P(Mpi, MpiGhostFill,
                         ::testing::Combine(::testing::Values("Bx", "rho", "Ez", "alpha_density"),
                                            ::testing::Bool()));


class MpiBorders : public ::testing::TestWithParam<bool> // periodic
{
};

TEST_P(MpiBorders, sumCountsEveryPatchImageCoveringAPoint)
{
    World s{GetParam()};
    for_each_patch(s.ld, [&](auto const& patch, auto& data) {
        core::for_each_point(ghost_box(data.rho, patch.box),
                             [&](auto const& p) { value(data.rho, patch.box, p) = 1; });
    });

    mpi::copy(sum_borders, s.n, same_names("rho"), s.ld);

    for_each_patch(s.ld, [&](auto const& patch, auto& data) {
        auto const imgs = images(s.h, [&](auto const& p) { return ghost_box(data.rho, p.box); });
        core::for_each_point(ghost_box(data.rho, patch.box), [&](auto const& p) {
            double count = 0;
            for (auto const& [_, b] : imgs)
                count += isIn(p, b);
            EXPECT_EQ(value(data.rho, patch.box, p), count) << "patch " << patch.id << " " << p;
        });
    });
}

TEST_P(MpiBorders, maxIsTheLargestOfEveryPatchImageCoveringAPoint)
{
    World s{GetParam()};
    for_each_patch(s.ld, [&](auto const& patch, auto& data) {
        core::for_each_point(ghost_box(data.Bx, patch.box),
                             [&](auto const& p) { value(data.Bx, patch.box, p) = patch.id + 1.; });
    });

    mpi::copy(max_borders, s.n, same_names("Bx"), s.ld);

    for_each_patch(s.ld, [&](auto const& patch, auto& data) {
        auto const imgs = images(s.h, [&](auto const& p) { return ghost_box(data.Bx, p.box); });
        core::for_each_point(ghost_box(data.Bx, patch.box), [&](auto const& p) {
            double max = 0;
            for (auto const& [img, b] : imgs)
                if (isIn(p, b))
                    max = mkn::kul::max_of(max, img.id + 1.);
            EXPECT_EQ(value(data.Bx, patch.box, p), max) << "patch " << patch.id << " " << p;
        });
    });
}

INSTANTIATE_TEST_SUITE_P(Mpi, MpiBorders, ::testing::Bool());


class MpiLeaving : public ::testing::TestWithParam<bool> // periodic
{
};

TEST_P(MpiLeaving, particlesArriveWhereTheirCellIsOwned)
{
    bool const periodic = GetParam();
    World s{periodic};

    std::size_t n_left = 0, n_inside = 0;
    auto const level_cells = level_domain(s.h, 0);
    for_each_patch(s.ld, [&](auto const& patch, auto& data) {
        core::for_each_point(ghost_box(data.patch_ghost, patch.box), [&](auto const& c) {
            if (!isIn(c, patch.box))
            {
                data.patch_ghost.items.push_back({{c[0], c[1]}, {c[0], c[1]}, patch.id});
                ++n_left;
                n_inside += isIn(c, level_cells);
            }
        });
    });

    mpi::copy(gather_leaving, s.n, std::vector<ResourcePair>{{"patch_ghost", "domain"}}, s.ld);

    auto const shape = level_cells.shape();
    auto const wrap  = [&](std::array<int, 2> c) {
        for (std::size_t i = 0; i < 2; ++i)
            if (periodic)
                c[i] = mod(c[i], shape[i]);
        return c;
    };

    std::size_t n_arrived = 0;
    for_each_patch(s.ld, [&](auto const& patch, auto& data) {
        for (auto const& item : data.domain.items)
        {
            ++n_arrived;
            EXPECT_TRUE(isIn(Point2{item.cell}, patch.box)) << patch.id;
            EXPECT_EQ(item.cell, wrap(item.origin));
        }
    });

    auto const arrived = sum_over_ranks(n_arrived);
    EXPECT_GT(arrived, 0u);
    EXPECT_EQ(arrived, sum_over_ranks(periodic ? n_left : n_inside));
}

INSTANTIATE_TEST_SUITE_P(Mpi, MpiLeaving, ::testing::Bool());

// release_at_done: each patch's leaving items packed at its done, so it may change after (here
//  cleared): every destination's items those of the copy without it, in the same order
TEST_P(MpiLeaving, releasedAtDoneGivesWhatCopyGives)
{
    bool const periodic = GetParam();
    World a{periodic}, b{periodic};
    for (auto* w : {&a, &b})
        for_each_patch(w->ld, [&](auto const& patch, auto& data) {
            core::for_each_point(ghost_box(data.patch_ghost, patch.box), [&](auto const& c) {
                if (!isIn(c, patch.box))
                    data.patch_ghost.items.push_back({{c[0], c[1]}, {c[0], c[1]}, patch.id});
            });
        });
    std::vector<ResourcePair> const pairs{{"patch_ghost", "domain"}};
    mpi::copy(gather_leaving, a.n, pairs, a.ld);

    auto const n = size(b.ld);
    {
        mpi::Copy c{gather_leaving, b.n, pairs, b.ld};
        c.release_at_done();
        for (std::size_t k = 0; k < n; ++k)
        {
            c.done(k);
            b.ld.data[k].patch_ghost.items.clear();
        }
        for (std::size_t d = n; d-- > 0;)
        {
            c.wait(d);
            EXPECT_TRUE(c.ready(d)) << d;
        }
        c.finish();
    }
    std::size_t n_arrived = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        auto const& x = a.ld.data[i].domain.items;
        auto const& y = b.ld.data[i].domain.items;
        EXPECT_EQ(x.size(), y.size()) << i; // every rank on to the sum below
        for (std::size_t k = 0; k < mkn::kul::min_of(x.size(), y.size()); ++k)
        {
            EXPECT_EQ(x[k].cell, y[k].cell) << i << " " << k;
            EXPECT_EQ(x[k].origin, y[k].origin) << i << " " << k;
            EXPECT_EQ(x[k].from_patch, y[k].from_patch) << i << " " << k;
        }
        n_arrived += x.size();
    }
    EXPECT_GT(sum_over_ranks(n_arrived), 0u);
}


// the caller's accessors over ranks: the same bits as by names (a fill, an order dependent
//  border sum, particles leaving), the pieces packed and unpacked through them
namespace
{
    template<auto member>
    struct Member
    {
        auto& src(toy::PatchData& d) const { return d.*member; }
        auto& dst(toy::PatchData& d) const { return d.*member; }
    };
    struct GhostsToDomain
    {
        auto& src(toy::PatchData& d) const { return d.patch_ghost; }
        auto& dst(toy::PatchData& d) const { return d.domain; }
    };
} // namespace

TEST(MpiCopy, accessorsGiveWhatNamesGive)
{
    for (auto const periodic : {false, true})
    {
        World a{periodic}, b{periodic};
        for (auto* w : {&a, &b})
            for_each_patch(w->ld, [&](auto const& patch, auto& data) {
                core::for_each_point(domain_box(data.Bx, patch.box), [&](auto const& p) {
                    value(data.Bx, patch.box, p) = f_of(w->h, p);
                });
                core::for_each_point(ghost_box(data.rho, patch.box), [&](auto const& p) {
                    value(data.rho, patch.box, p)
                        = 0.1 + 1. / (3. + patch.id) + 1e-3 * f_of(w->h, p) / 7.;
                });
                core::for_each_point(ghost_box(data.patch_ghost, patch.box), [&](auto const& c) {
                    if (!isIn(c, patch.box))
                        data.patch_ghost.items.push_back({{c[0], c[1]}, {c[0], c[1]}, patch.id});
                });
            });
        mpi::copy(fill_ghosts, a.n, same_names("Bx"), a.ld);
        mpi::copy(sum_borders, a.n, same_names("rho"), a.ld);
        mpi::copy(gather_leaving, a.n, std::vector<ResourcePair>{{"patch_ghost", "domain"}}, a.ld);
        mpi::copy(fill_ghosts, b.n, same_names("Bx"), b.ld,
                  std::array{Member<&toy::PatchData::Bx>{}});
        mpi::copy(sum_borders, b.n, same_names("rho"), b.ld,
                  std::array{Member<&toy::PatchData::rho>{}});
        mpi::copy(gather_leaving, b.n, std::vector<ResourcePair>{{"patch_ghost", "domain"}}, b.ld,
                  std::array{GhostsToDomain{}});

        for (std::size_t i = 0; i < size(a.ld); ++i)
        {
            auto const& box = a.ld.patches[i].box;
            for (auto const f : {&toy::PatchData::Bx, &toy::PatchData::rho})
                core::for_each_point(ghost_box(a.ld.data[i].*f, box), [&](auto const& p) {
                    auto const x = value(a.ld.data[i].*f, box, p);
                    auto const y = value(b.ld.data[i].*f, box, p);
                    EXPECT_TRUE(std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y)
                                or (std::isnan(x) and std::isnan(y)))
                        << i << " " << p;
                });
            ASSERT_EQ(a.ld.data[i].domain.items.size(), b.ld.data[i].domain.items.size()) << i;
        }
    }
}

// damn::mpi::Copy driven by ThreadPool::patch_exec's hooks (patches in reverse, each one's
//  sources written in its task, sent as patches finish, received while others run), its local
//  moves as they are ready, here or on sibling threads; and mpi::copy with sibling threads: the
//  same bits as mpi::copy without
class MpiCopySiblings : public ::testing::TestWithParam<std::size_t>
{
};
INSTANTIATE_TEST_SUITE_P(Siblings, MpiCopySiblings, ::testing::Values(0u, 3u));

TEST_P(MpiCopySiblings, inFlightGivesWhatCopyGives)
{
    auto& pool = core::ThreadPool::INSTANCE();
    auto const with_siblings
        = [&] { pool.configure(core::ThreadPool::Layout{.pools = 3, .siblings = GetParam()}); };

    auto const init = [](auto const& h, auto const& patch, auto& data) {
        core::for_each_point(domain_box(data.Bx, patch.box),
                             [&](auto const& p) { value(data.Bx, patch.box, p) = f_of(h, p); });
        core::for_each_point(ghost_box(data.rho, patch.box), [&](auto const& p) {
            value(data.rho, patch.box, p) = 0.1 + 1. / (3. + patch.id) + 1e-3 * f_of(h, p) / 7.;
        });
        core::for_each_point(ghost_box(data.Ez, patch.box), [&](auto const& p) {
            value(data.Ez, patch.box, p) = std::sin(1. + patch.id + f_of(h, p));
        });
        core::for_each_point(ghost_box(data.patch_ghost, patch.box), [&](auto const& c) {
            if (!isIn(c, patch.box))
                data.patch_ghost.items.push_back({{c[0], c[1]}, {c[0], c[1]}, patch.id});
        });
    };
    auto const copies = [](World& w) {
        mpi::copy(fill_ghosts, w.n, same_names("Bx"), w.ld);
        mpi::copy(sum_borders, w.n, same_names("rho"), w.ld);
        mpi::copy(max_borders, w.n, same_names("Ez"), w.ld);
        mpi::copy(gather_leaving, w.n, std::vector<ResourcePair>{{"patch_ghost", "domain"}}, w.ld);
    };

    for (auto const periodic : {false, true})
    {
        World a{periodic}, b{periodic}, whole{periodic};
        pool.configure(3, 1); // no siblings
        for_each_patch(a.ld, [&](auto const& patch, auto& data) { init(a.h, patch, data); });
        copies(a);

        with_siblings();
        for_each_patch(whole.ld,
                       [&](auto const& patch, auto& data) { init(whole.h, patch, data); });
        copies(whole);

        std::vector<std::size_t> order(size(b.ld));
        for (std::size_t k = 0; k < order.size(); ++k)
            order[k] = order.size() - 1 - k;

        auto const in_flight = [&](auto const op, std::vector<ResourcePair> const& pairs,
                                   bool const first) {
            mpi::Copy c{op, b.n, pairs, b.ld};
            if (first) // feeders first, each patch once
            {
                std::vector<std::size_t> sorted{c.remote_first().begin(), c.remote_first().end()};
                EXPECT_EQ(sorted.size(), size(b.ld));
                std::sort(sorted.begin(), sorted.end());
                for (std::size_t k = 0; k < sorted.size(); ++k)
                    EXPECT_EQ(sorted[k], k);
            }
            pool.patch_exec(
                size(b.ld), [](std::size_t const i) { return i; },
                [&](std::size_t const i) {
                    if (first)
                        init(b.h, b.ld.patches[i], b.ld.data[i]);
                },
                core::ThreadPool::PatchHooks{.order   = order,
                                             .on_done = [&](std::size_t const i) { c.done(i); },
                                             .idle    = [&] { c.poll(); }});
            c.finish();
        };
        in_flight(fill_ghosts, same_names("Bx"), true);
        in_flight(sum_borders, same_names("rho"), false);
        in_flight(max_borders, same_names("Ez"), false);
        in_flight(gather_leaving, {{"patch_ghost", "domain"}}, false);

        for (auto const* w : {&b, &whole})
            for (std::size_t i = 0; i < size(a.ld); ++i)
            {
                auto const& box = a.ld.patches[i].box;
                for (auto const f :
                     {&toy::PatchData::Bx, &toy::PatchData::rho, &toy::PatchData::Ez})
                    core::for_each_point(ghost_box(a.ld.data[i].*f, box), [&](auto const& p) {
                        auto const x = value(a.ld.data[i].*f, box, p);
                        auto const y = value(w->ld.data[i].*f, box, p);
                        EXPECT_TRUE(std::bit_cast<std::uint64_t>(x)
                                        == std::bit_cast<std::uint64_t>(y)
                                    or (std::isnan(x) and std::isnan(y)))
                            << (w == &b ? "in flight " : "copy ") << i << " " << p;
                    });
                ASSERT_EQ(a.ld.data[i].domain.items.size(), w->ld.data[i].domain.items.size()) << i;
            }
    }
    pool.configure(1, 1);
}

TEST(MpiCopy, oneCopyInFlightPerLane)
{
    World s{true};
    mpi::Copy c{sum_borders, s.n, same_names("rho"), s.ld};
    EXPECT_THROW((mpi::Copy{fill_ghosts, s.n, same_names("Bx"), s.ld}), std::runtime_error);
    mpi::Copy other{fill_ghosts, s.n,           same_names({"Bx"}), s.ld,
                    by_name,     comm::world(), mpi::Lane{1}};
    other.finish();
    c.finish();
}

// copies in flight together on lanes, the same resources' too (a plan each), finished in an order
//  per rank (odd ranks the other way): what one copy after the other gives
TEST(MpiCopy, lanesInFlightTogether)
{
    auto const init = [](auto const& h, auto const& patch, auto& data) {
        core::for_each_point(domain_box(data.Bx, patch.box),
                             [&](auto const& p) { value(data.Bx, patch.box, p) = f_of(h, p); });
        core::for_each_point(ghost_box(data.rho, patch.box), [&](auto const& p) {
            value(data.rho, patch.box, p) = 0.1 + 1. / (3. + patch.id) + 1e-3 * f_of(h, p) / 7.;
        });
    };
    for (auto const periodic : {false, true})
    {
        World a{periodic}, b{periodic};
        for (auto* w : {&a, &b})
            for_each_patch(w->ld, [&](auto const& patch, auto& data) { init(w->h, patch, data); });
        mpi::copy(fill_ghosts, a.n, same_names("Bx"), a.ld);
        mpi::copy(sum_borders, a.n, same_names("rho"), a.ld);

        auto const& world = comm::world();
        mpi::Copy ghosts{fill_ghosts, b.n, same_names({"Bx"}), b.ld, by_name, world, mpi::Lane{2}};
        mpi::Copy again{fill_ghosts, b.n, same_names({"Bx"}), b.ld, by_name, world, mpi::Lane{3}};
        mpi::Copy sums{sum_borders, b.n, same_names({"rho"}), b.ld, by_name, world, mpi::Lane{5}};
        for (std::size_t i = 0; i < size(b.ld); ++i)
            ghosts.done(i), again.done(i), sums.done(i);
        if (world.rank() % 2)
        {
            sums.finish();
            again.finish();
            ghosts.finish();
        }
        else
        {
            ghosts.finish();
            again.finish();
            sums.finish();
        }

        for (std::size_t i = 0; i < size(a.ld); ++i)
        {
            auto const& box = a.ld.patches[i].box;
            for (auto const f : {&toy::PatchData::Bx, &toy::PatchData::rho})
                core::for_each_point(ghost_box(a.ld.data[i].*f, box), [&](auto const& p) {
                    auto const x = value(a.ld.data[i].*f, box, p);
                    auto const y = value(b.ld.data[i].*f, box, p);
                    EXPECT_TRUE(std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y)
                                or (std::isnan(x) and std::isnan(y)))
                        << i << " " << p;
                });
        }
    }
}

// release_at_done: each patch's values packed at its done, so it may change after (here its
//  sources overwritten): ghosts, sums and maxes the bits of copies without it, each destination
//  waited for apart before the copy finishes
TEST(MpiCopy, releasedAtDoneGivesWhatCopyGives)
{
    auto const init = [](auto const& h, auto const& patch, auto& data) {
        core::for_each_point(domain_box(data.Bx, patch.box),
                             [&](auto const& p) { value(data.Bx, patch.box, p) = f_of(h, p); });
        core::for_each_point(ghost_box(data.rho, patch.box), [&](auto const& p) {
            value(data.rho, patch.box, p) = 0.1 + 1. / (3. + patch.id) + 1e-3 * f_of(h, p) / 7.;
        });
        core::for_each_point(ghost_box(data.Ez, patch.box), [&](auto const& p) {
            value(data.Ez, patch.box, p) = std::sin(1. + patch.id + f_of(h, p));
        });
    };
    auto const same = [](double const x, double const y) {
        return std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y)
               or (std::isnan(x) and std::isnan(y));
    };
    for (auto const periodic : {false, true})
    {
        World a{periodic}, b{periodic};
        for (auto* w : {&a, &b})
            for_each_patch(w->ld, [&](auto const& patch, auto& data) { init(w->h, patch, data); });
        mpi::copy(fill_ghosts, a.n, same_names("Bx"), a.ld);
        mpi::copy(sum_borders, a.n, same_names("rho"), a.ld);
        mpi::copy(max_borders, a.n, same_names("Ez"), a.ld);

        auto const n        = size(b.ld);
        auto const released = [&](auto const op, char const* const name, auto&& after_done) {
            mpi::Copy c{op, b.n, same_names({name}), b.ld};
            c.release_at_done();
            for (std::size_t k = 0; k < n; ++k)
            {
                c.done(n - 1 - k);
                after_done(n - 1 - k);
            }
            for (std::size_t d = 0; d < n; ++d)
            {
                EXPECT_TRUE(c.can_wait(d)) << d;
                c.wait(d);
                EXPECT_TRUE(c.ready(d)) << d;
            }
            c.finish();
        };
        released(fill_ghosts, "Bx", [&](std::size_t const i) { // its sources: NaN from now on
            auto const& box = b.ld.patches[i].box;
            core::for_each_point(domain_box(b.ld.data[i].Bx, box), [&](auto const& p) {
                value(b.ld.data[i].Bx, box, p) = std::numeric_limits<double>::quiet_NaN();
            });
        });
        released(sum_borders, "rho", [](std::size_t) {});
        released(max_borders, "Ez", [](std::size_t) {});

        for (std::size_t i = 0; i < n; ++i)
        {
            auto const& box = a.ld.patches[i].box;
            auto const& x   = a.ld.data[i];
            auto const& y   = b.ld.data[i];
            core::for_each_point(ghost_box(x.Bx, box), [&](auto const& p) {
                if (!isIn(p, domain_box(x.Bx, box)))
                {
                    EXPECT_TRUE(same(value(x.Bx, box, p), value(y.Bx, box, p))) << i << " " << p;
                }
            });
            for (auto const f : {&toy::PatchData::rho, &toy::PatchData::Ez})
                core::for_each_point(ghost_box(x.*f, box), [&](auto const& p) {
                    EXPECT_TRUE(same(value(x.*f, box, p), value(y.*f, box, p))) << i << " " << p;
                });
        }
    }
}

// every rank's copy abandoned with its messages sent (an exception: no finish): its lane broken
//  (messages pending) on more than one rank, the next copy throwing, until every rank resets it,
//  which drops the abandoned messages: the copies after give what they would have given
TEST(MpiCopy, anAbandonedCopyBreaksItsLaneUntilReset)
{
    auto const set = [](World& w, double const offset) {
        for_each_patch(w.ld, [&](auto const& patch, auto& data) {
            core::for_each_point(domain_box(data.Bx, patch.box), [&](auto const& p) {
                value(data.Bx, patch.box, p) = offset + f_of(w.h, p);
            });
        });
    };
    World a{true}, b{true};
    set(a, 0);
    mpi::copy(fill_ghosts, a.n, same_names("Bx"), a.ld);

    set(b, 1e9); // what the abandoned copy sends
    {
        mpi::Copy c{fill_ghosts, b.n, same_names("Bx"), b.ld};
        for (std::size_t i = 0; i < size(b.ld); ++i)
            c.done(i);
    }
    auto& ch         = mpi::outbox().channel(comm::world());
    bool const broke = ch.state == mpi::Outbox::State::broken;
    // broken only where the copy has peers (a rank without patches, more ranks than patches, has
    //  none), and not there either if every peer's message had matched its posted receive: taken,
    //  nothing left pending
    EXPECT_TRUE(!broke or !b.n.remote.empty());
    // every rank's broken: none goes on into a copy the others refuse
    if (comm::all(broke))
    {
        EXPECT_THROW(mpi::copy(fill_ghosts, b.n, same_names("Bx"), b.ld), std::runtime_error);
    }

    mpi::reset();
    EXPECT_EQ(ch.state, mpi::Outbox::State::clean);
    EXPECT_TRUE(ch.sends.empty());
    set(b, 0);
    mpi::copy(fill_ghosts, b.n, same_names("Bx"), b.ld);

    for (std::size_t i = 0; i < size(a.ld); ++i)
    {
        auto const& box = a.ld.patches[i].box;
        core::for_each_point(ghost_box(a.ld.data[i].Bx, box), [&](auto const& p) {
            auto const x = value(a.ld.data[i].Bx, box, p);
            auto const y = value(b.ld.data[i].Bx, box, p);
            EXPECT_TRUE(std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y)
                        or (std::isnan(x) and std::isnan(y)))
                << i << " " << p;
        });
    }
}

// a freed communicator's channel goes with it: one made after starts clean, whichever handle MPI
//  gives it (often the freed one's), and freed communicators' channels are not kept
TEST(MpiCopy, aFreedCommunicatorsChannelGoesWithIt)
{
    auto const dup  = [] { return comm::world().node(); }; // owned: freed with it
    auto const kept = mpi::outbox().size();
    for (int i = 0; i < 3; ++i)
    {
        auto const c = dup();
        auto& ch     = mpi::outbox().channel(c);
        ch.state     = mpi::Outbox::State::broken;
        EXPECT_EQ(mpi::outbox().size(), kept + 1);
    }
    EXPECT_EQ(mpi::outbox().size(), kept);
    auto const c = dup();
    auto& ch     = mpi::outbox().channel(c);
    EXPECT_EQ(ch.state, mpi::Outbox::State::clean);
    EXPECT_EQ(ch.n, static_cast<std::size_t>(c.size()));
    EXPECT_NO_THROW((void)mpi::outbox().open(c, 0));
}

TEST(MpiCopy, repeatedCopiesReuseThePlanAndBuffers)
{
    World s{true};
    for (int i = 0; i < 3; ++i)
        mpi::copy(sum_borders, s.n, same_names("rho"), s.ld);
    EXPECT_EQ(s.n.plans.size(), 1u);
}


#if DAMN_HAVE_MKN_GPU
// fields in unified memory: the device copies and their messages give the host's bits
namespace
{
    // values in C order over the ghost box; device: in managed memory, which alone takes the
    //  device path (no on_device)
    template<bool device>
    struct CField
    {
        auto static constexpr alloc_mode = device ? AllocatorMode::GPU_UNIFIED : AllocatorMode::CPU;
        std::array<bool, 2> primal{};
        int gw = 2;
        std::conditional_t<device, core::gpu::Vec_t<double>, std::vector<double>> v{};
    };
    template<bool device>
    Box2 domain_box(CField<device> const& f, Box2 cells)
    {
        for (std::size_t i = 0; i < 2; ++i)
            cells.upper[i] += f.primal[i];
        return cells;
    }
    template<bool device>
    Box2 ghost_box(CField<device> const& f, Box2 const& cells)
    {
        return core::grow(domain_box(f, cells), f.gw);
    }
    template<bool device>
    core::BoxSpan<double, 2> box_span(CField<device>& f, Box2 const& cells)
    {
        return {f.v.data(), ghost_box(f, cells)};
    }
    template<bool device>
    core::BoxSpan<double const, 2> box_span(CField<device> const& f, Box2 const& cells)
    {
        return {f.v.data(), ghost_box(f, cells)};
    }
    template<bool device>
    double& value(CField<device>& f, Box2 const& cells, Point2 const& p)
    {
        return box_span(f, cells)(p);
    }
    template<bool device>
    double const& value(CField<device> const& f, Box2 const& cells, Point2 const& p)
    {
        return box_span(f, cells)(p);
    }

    struct DevicePatchData // per centering, a field each side
    {
        std::array<CField<false>, 2> host;
        std::array<CField<true>, 2> device;
    };
    // the plans' geometry (by name): either side, the same boxes
    void for_each_resource(DevicePatchData& d, auto&& fn)
    {
        fn("Bx", d.host[0]);
        fn("rho", d.host[1]);
    }
    template<bool device, std::size_t i>
    struct Side
    {
        auto& src(DevicePatchData& d) const
        {
            if constexpr (device)
                return d.device[i];
            else
                return d.host[i];
        }
        auto& dst(DevicePatchData& d) const { return src(d); }
    };
} // namespace

TEST(MpiDeviceCopy, theDeviceGivesTheHostsBits)
{
    static_assert(detail::DeviceSource<CField<true>, 2>
                  and detail::DeviceDestination<CField<true>, 2>);
    static_assert(!detail::OnDevice<CField<false>>);
    for (auto const periodic : {false, true})
    {
        auto const h    = make_hierarchy({periodic, periodic}, mpi_size());
        auto const make = [](Patch<2> const& patch) {
            DevicePatchData d;
            for (std::size_t i = 0; i < 2; ++i)
            {
                d.host[i].primal = d.device[i].primal = {i == 0, true}; // Bx like, rho like
                d.host[i].v.assign(ghost_box(d.host[i], patch.box).size(), 0.);
                d.device[i].v.assign(d.host[i].v.size(), 0.);
            }
            return d;
        };
        auto ld = allocate(h.levels[0], mpi_rank(), make);
        // values whose sums depend on the order they are added in
        for_each_patch(ld, [&](auto const& patch, auto& d) {
            for (std::size_t i = 0; i < 2; ++i)
                core::for_each_point(ghost_box(d.host[i], patch.box), [&](auto const& p) {
                    auto const v = 0.1 + 1. / (3. + patch.id) + 1e-3 * f_of(h, p) / 7.;
                    value(d.host[i], patch.box, p)   = v;
                    value(d.device[i], patch.box, p) = v;
                });
        });

        auto run = [&]<bool device>() { // plans of their own: a plan keeps its device table
            auto n = make_neighbours(h, 0, mpi_rank(), mpi::topology(), reach);
            mpi::copy(fill_ghosts, n, same_names("Bx"), ld, std::array{Side<device, 0>{}});
            mpi::copy(sum_borders, n, same_names("rho"), ld, std::array{Side<device, 1>{}});
            mpi::copy(max_borders, n, same_names("Bx"), ld, std::array{Side<device, 0>{}});
            // a plan with pieces runs on the device in the device run (its table made); one with
            //  none (a rank holding no patch of the level, at enough ranks) has nothing to copy
            //  either way
            for (auto const& [_, plan] : n.plans)
                EXPECT_EQ(
                    plan.device != nullptr
                        and static_cast<amr::detail::DeviceTable<2>*>(plan.device.get())->usable,
                    device and !(plan.pieces.empty() and plan.outgoing.empty()));
        };
        run.template operator()<true>();
        run.template operator()<false>();

        std::size_t compared = 0;
        for_each_patch(ld, [&](auto const& patch, auto& d) {
            for (std::size_t i = 0; i < 2; ++i)
                core::for_each_point(ghost_box(d.host[i], patch.box), [&](auto const& p) {
                    auto const x = value(d.host[i], patch.box, p);
                    auto const y = value(d.device[i], patch.box, p);
                    EXPECT_EQ(std::bit_cast<std::uint64_t>(x), std::bit_cast<std::uint64_t>(y))
                        << periodic << " " << i << " patch " << patch.id << " " << p;
                    ++compared;
                });
        });
        EXPECT_GT(sum_over_ranks(compared), 0u);
    }
}

namespace
{
    // on the device, its values reached point by point only (no box_span)
    struct DevicePointField
    {
        bool static constexpr on_device = true;
        CField<true> f;
    };
    [[maybe_unused]] Box2 domain_box(DevicePointField const& f, Box2 const& cells)
    {
        return domain_box(f.f, cells);
    }
    [[maybe_unused]] Box2 ghost_box(DevicePointField const& f, Box2 const& cells)
    {
        return ghost_box(f.f, cells);
    }
    double& value(DevicePointField& f, Box2 const& cells, Point2 const& p)
    {
        return value(f.f, cells, p);
    }
    double const& value(DevicePointField const& f, Box2 const& cells, Point2 const& p)
    {
        return value(f.f, cells, p);
    }

    struct PointPatchData
    {
        DevicePointField Bx;
    };
    void for_each_resource(PointPatchData& d, auto&& fn)
    {
        fn("Bx", d.Bx);
    }
} // namespace

// the host path would read device values on the host
TEST(MpiDeviceCopy, aDeviceResourceTheDeviceCannotTakeThrows)
{
    auto const h    = make_hierarchy({true, true}); // every patch on this rank
    auto const make = [](Patch<2> const& patch) {
        PointPatchData d;
        d.Bx.f.primal = {true, false};
        d.Bx.f.v.assign(ghost_box(d.Bx, patch.box).size(), 0.);
        return d;
    };
    auto ld = allocate(h.levels[0], 0, make);
    auto n  = neighbours_of(h);
    EXPECT_THROW(copy(fill_ghosts, n, same_names("Bx"), ld), std::runtime_error);
}
// items in unified memory, grouped by cell: the device's gather over ranks gives the host's items
namespace
{
    struct DeviceParticles
    {
        using value_type                = toy::Item;
        bool static constexpr on_device = true;
        int gw                          = 1;
        Box2 cells{}; // its ghost cells: starts and sizes over them
        bool grouped = true;
        core::gpu::Vec_t<std::uint32_t> starts, sizes;
        core::gpu::Vec_t<int> cx, cy, ox, oy; // cell, origin
        core::gpu::Vec_t<std::uint32_t> from;
        // split: each cell's items two runs, the first half in place, the rest read from a second
        //  block (another tile's), junk left in the first's
        bool split = false;
        core::gpu::Vec_t<int> ox2, oy2;
        core::gpu::Vec_t<std::uint32_t> from2;
        core::gpu::Vec_t<std::size_t> groups;
        core::gpu::Vec_t<std::uint32_t> in_group, run_sizes, runs;
        std::array<core::gpu::Vec_t<std::byte const*>, 3> bases;

        std::size_t size() const { return cx.size(); }
    };
    [[maybe_unused]] Box2 domain_box(DeviceParticles const&, Box2 const& cells)
    {
        return cells;
    }
    Box2 ghost_box(DeviceParticles const& p, Box2 const& cells)
    {
        return core::grow(cells, p.gw);
    }
    [[maybe_unused]] void for_each_item(DeviceParticles const& p, auto&& fn)
    {
        for (std::size_t i = 0; i < p.size(); ++i)
            fn(toy::Item{{p.cx[i], p.cy[i]}, {p.ox[i], p.oy[i]}, p.from[i]});
    }
    [[maybe_unused]] void append(DeviceParticles&, toy::Item, Point2 const&)
    {
        throw std::logic_error("the host path for device items");
    }

    ItemColumns layout_of(DeviceParticles const&)
    {
        return {{4, 4, 4}, 3};
    }

    void split(DeviceParticles& p);

    // the test's own grouping, on the host: counting sort by cell
    void group(DeviceParticles& p)
    {
        std::vector<toy::Item> items;
        for_each_item(p, [&](auto const& item) { items.push_back(item); });
        p.starts.assign(p.cells.size(), 0);
        p.sizes.assign(p.cells.size(), 0);
        auto const flat = [&](auto const& c) {
            return static_cast<std::size_t>((c[0] - p.cells.lower[0]) * (p.cells.shape()[1])
                                            + (c[1] - p.cells.lower[1]));
        };
        for (auto const& item : items)
            ++p.sizes[flat(item.cell)];
        for (std::size_t c = 1; c < p.cells.size(); ++c)
            p.starts[c] = p.starts[c - 1] + p.sizes[c - 1];
        std::vector<std::uint32_t> next(p.starts.begin(), p.starts.end());
        for (auto const& item : items)
        {
            auto const i = next[flat(item.cell)]++;
            p.cx[i]      = item.cell[0];
            p.cy[i]      = item.cell[1];
            p.ox[i]      = item.origin[0];
            p.oy[i]      = item.origin[1];
            p.from[i]    = item.from_patch;
        }
        p.grouped = true;
        if (p.split)
            split(p);
    }

    // each cell's items in two runs: the first half (rounded up) in place, the rest copied into a
    //  second block, the first's overwritten there
    void split(DeviceParticles& p)
    {
        auto const nc    = p.cells.size();
        std::uint32_t n2 = 0;
        for (std::size_t c = 0; c < nc; ++c)
            n2 += p.sizes[c] / 2;
        p.ox2.assign(n2, 0);
        p.oy2.assign(n2, 0);
        p.from2.assign(n2, 0);
        p.groups.assign(2 * nc, 0);
        p.in_group.assign(2 * nc, 0);
        p.run_sizes.assign(2 * nc, 0);
        p.runs.assign(nc + 1, 0);
        std::uint32_t at = 0;
        for (std::size_t c = 0; c < nc; ++c)
        {
            auto const rest = p.sizes[c] / 2, keep = p.sizes[c] - rest;
            p.runs[c]              = static_cast<std::uint32_t>(2 * c);
            p.in_group[2 * c]      = p.starts[c];
            p.run_sizes[2 * c]     = keep;
            p.groups[2 * c + 1]    = 1;
            p.in_group[2 * c + 1]  = at;
            p.run_sizes[2 * c + 1] = rest;
            for (std::uint32_t i = 0; i < rest; ++i, ++at)
            {
                auto const from = p.starts[c] + keep + i;
                p.ox2[at]       = p.ox[from];
                p.oy2[at]       = p.oy[from];
                p.from2[at]     = p.from[from];
                p.ox[from] = p.oy[from] = -1;
                p.from[from]            = 999;
            }
        }
        p.runs[nc] = static_cast<std::uint32_t>(2 * nc);
        auto const bytes
            = [](auto const& v) { return reinterpret_cast<std::byte const*>(v.data()); };
        p.bases[0].assign({bytes(p.ox), bytes(p.ox2)});
        p.bases[1].assign({bytes(p.oy), bytes(p.oy2)});
        p.bases[2].assign({bytes(p.from), bytes(p.from2)});
    }

    DeviceItems<2> device_items(DeviceParticles const& p)
    {
        if (!p.grouped)
            throw std::runtime_error("device items not grouped by cell");
        if (p.split)
        {
            DeviceItems<2> items{p.cells, {}, layout_of(p), p.runs.data()};
            for (std::size_t k = 0; k < 3; ++k)
                items.columns[k] = {.bases   = p.bases[k].data(),
                                    .groups  = p.groups.data(),
                                    .offsets = p.in_group.data(),
                                    .sizes   = p.run_sizes.data(),
                                    .leaves  = 2 * p.cells.size(),
                                    .scale   = 4};
            return items;
        }
        return one_block_items<2>(p.cells, p.starts.data(), p.sizes.data(),
                                  {reinterpret_cast<std::byte const*>(p.ox.data()),
                                   reinterpret_cast<std::byte const*>(p.oy.data()),
                                   reinterpret_cast<std::byte const*>(p.from.data())},
                                  layout_of(p));
    }

    DeviceItemsOut<2> device_items_appended(DeviceParticles& p, std::size_t const n)
    {
        auto const at = p.size();
        for (auto* v : {&p.cx, &p.cy, &p.ox, &p.oy})
            v->resize(at + n);
        p.from.resize(at + n);
        p.grouped = false;
        DeviceItemsOut<2> out{{}, layout_of(p), {p.cx.data() + at, p.cy.data() + at}};
        out.columns[0] = reinterpret_cast<std::byte*>(p.ox.data() + at);
        out.columns[1] = reinterpret_cast<std::byte*>(p.oy.data() + at);
        out.columns[2] = reinterpret_cast<std::byte*>(p.from.data() + at);
        return out;
    }

    void items_appended(DeviceParticles& p)
    {
        group(p);
    }

    struct ItemsPatchData
    {
        toy::Particles host_ghost, host_domain;
        DeviceParticles device_ghost, device_domain;
    };
    // the plans' geometry (by name): either side, the same boxes
    void for_each_resource(ItemsPatchData& d, auto&& fn)
    {
        fn("patch_ghost", d.host_ghost);
        fn("domain", d.host_domain);
    }
    template<bool device>
    struct Leaving
    {
        auto& src(ItemsPatchData& d) const
        {
            if constexpr (device)
                return d.device_ghost;
            else
                return d.host_ghost;
        }
        auto& dst(ItemsPatchData& d) const
        {
            if constexpr (device)
                return d.device_domain;
            else
                return d.host_domain;
        }
    };

    std::vector<std::array<int, 5>> sorted_items(auto const& particles)
    {
        std::vector<std::array<int, 5>> items;
        for_each_item(particles, [&](auto const& i) {
            items.push_back(
                {i.cell[0], i.cell[1], i.origin[0], i.origin[1], static_cast<int>(i.from_patch)});
        });
        std::sort(items.begin(), items.end());
        return items;
    }
} // namespace

TEST(MpiDeviceCopy, leavingItemsOnTheDeviceAreTheHosts)
{
    static_assert(DeviceItemSource<DeviceParticles, 2>
                  and DeviceItemDestination<DeviceParticles, 2>);
    for (auto const& [periodic, split] : {std::pair{false, false}, std::pair{true, false},
                                          std::pair{false, true}, std::pair{true, true}})
    {
        auto const h    = make_hierarchy({periodic, periodic}, mpi_size());
        auto const make = [split](Patch<2> const& patch) {
            ItemsPatchData d;
            d.device_ghost.split = split; // the sources' cells two runs each, in two blocks
            for (auto* p : {&d.device_ghost, &d.device_domain})
            {
                p->cells = ghost_box(*p, patch.box);
                group(*p);
            }
            return d;
        };
        auto ld = allocate(h.levels[0], mpi_rank(), make);
        // per ghost cell outside the patch, as many items as the cell's row, some none
        for_each_patch(ld, [&](auto const& patch, auto& d) {
            core::for_each_point(ghost_box(d.host_ghost, patch.box), [&](auto const& c) {
                if (isIn(c, patch.box))
                    return;
                for (int k = 0; k < mod(c[1], 3); ++k)
                {
                    toy::Item const item{{c[0], c[1]}, {c[0] + 100 * k, c[1]}, patch.id};
                    d.host_ghost.items.push_back(item);
                    d.device_ghost.cx.push_back(item.cell[0]);
                    d.device_ghost.cy.push_back(item.cell[1]);
                    d.device_ghost.ox.push_back(item.origin[0]);
                    d.device_ghost.oy.push_back(item.origin[1]);
                    d.device_ghost.from.push_back(item.from_patch);
                }
            });
            group(d.device_ghost);
        });

        auto run = [&]<bool device>() {
            auto n = make_neighbours(h, 0, mpi_rank(), mpi::topology(), reach);
            mpi::copy(gather_leaving, n, std::vector<ResourcePair>{{"patch_ghost", "domain"}}, ld,
                      std::array{Leaving<device>{}});
            // a plan with pieces runs on the device in the device run (its table made); one with
            //  none (a rank holding no patch of the level, at enough ranks) has nothing to copy
            //  either way
            for (auto const& [_, plan] : n.plans)
                EXPECT_EQ(
                    plan.device != nullptr
                        and static_cast<amr::detail::ItemTable<2>*>(plan.device.get())->usable,
                    device and !(plan.pieces.empty() and plan.outgoing.empty()));
        };
        run.template operator()<true>();
        run.template operator()<false>();

        std::size_t arrived = 0;
        for_each_patch(ld, [&](auto const& patch, auto& d) {
            auto const host = sorted_items(d.host_domain);
            EXPECT_EQ(sorted_items(d.device_domain), host)
                << periodic << " split " << split << " patch " << patch.id;
            arrived += host.size();
        });
        EXPECT_GT(sum_over_ranks(arrived), 0u);
    }
}

// a refine of device items: the coarse items packed on the device and split there (an operator
//  refining from a DeviceItemBlock) give the host refine's items, remote pieces on the host
namespace
{
    int constexpr refine_ratio = 2;

    // coarse level make_hierarchy's, fine patches of whole coarse cells, not on their coarse
    //  patches' ranks
    Hierarchy<2> two_levels(std::array<bool, 2> const periodic)
    {
        auto h       = make_hierarchy(periodic, mpi_size());
        h.max_levels = 2;
        h.ratio      = refine_ratio;
        auto const r = refine_ratio;
        std::vector<Box2> const boxes{
            Box2{std::array{0, 0}, std::array{3 * r - 1, 2 * r - 1}},
            Box2{std::array{3 * r, 0}, std::array{6 * r - 1, 2 * r - 1}},
            Box2{std::array{5 * r, 3 * r}, std::array{8 * r - 1, 6 * r - 1}}};
        std::vector<int> ranks;
        for (std::size_t i = 0; i < boxes.size(); ++i)
            ranks.push_back(static_cast<int>(i + 1) % mpi_size());
        set_level(h, make_level(1, boxes, ranks));
        return h;
    }

    // a child per fine cell of its parent's coarse cell, those in box kept
    struct SplitItems
    {
        int stencil = 0;

        void operator()(toy::Particles& particles, Box2 const&, Box2 const& box,
                        std::span<toy::Item const> const coarse, Point2 const& shift) const
        {
            for_each_child(coarse, shift, box,
                           [&](auto const& child) { particles.items.push_back(child); });
        }
        // remote pieces: on the host
        void operator()(DeviceParticles& p, Box2 const&, Box2 const& box,
                        std::span<toy::Item const> const coarse, Point2 const& shift) const
        {
            for_each_child(coarse, shift, box, [&](auto const& child) {
                p.cx.push_back(child.cell[0]);
                p.cy.push_back(child.cell[1]);
                p.ox.push_back(child.origin[0]);
                p.oy.push_back(child.origin[1]);
                p.from.push_back(child.from_patch);
            });
            p.grouped = false;
        }
        // local pieces: a thread per parent, its children counted then written
        void operator()(DeviceParticles& p, Box2 const&, Box2 const& box,
                        DeviceItemBlock<2> const& block) const
        {
            ++*blocks;
            if (block.items == 0)
                return;
            core::gpu::Vec_t<std::uint32_t> counts(block.items), scan(block.items);
            auto* const counts_ = counts.data();
            auto* const scan_   = scan.data();
            kernel::launch(block.items, [=] DAMN_ALL() {
                auto const j     = kernel::idx();
                std::uint32_t in = 0;
                children(block.cell(j), box, [&](auto const&) { ++in; });
                counts_[j] = in;
            });
            auto const n = mkn::gpu::exclusive_scan(counts_, scan_, block.items);
            if (n == 0)
                return;
            auto const out = device_items_appended(p, n);
            kernel::launch(block.items, [=] DAMN_ALL() {
                auto const j = kernel::idx();
                auto at      = scan_[j];
                children(block.cell(j), box, [&](auto const& c) {
                    out.cell[0][at] = c[0];
                    out.cell[1][at] = c[1];
                    for (std::size_t k = 0; k < block.layout.n; ++k)
                        for (std::size_t b = 0; b < 4; ++b)
                            out.columns[k][at * 4 + b] = block.columns[k][j * 4 + b];
                    ++at;
                });
            });
        }

        std::size_t* blocks; // the device's pieces

    private:
        static void children(Point2 const& coarse, Box2 const& box, auto&& fn) DAMN_ALL
        {
            for (int x = 0; x < refine_ratio; ++x)
                for (int y = 0; y < refine_ratio; ++y)
                    if (Point2 const c{
                            std::array{refine_ratio * coarse[0] + x, refine_ratio * coarse[1] + y}};
                        core::isIn(c, box))
                        fn(c);
        }
        static void for_each_child(std::span<toy::Item const> const coarse, Point2 const& shift,
                                   Box2 const& box, auto&& fn)
        {
            for (auto const& item : coarse)
                children(cell(item) + shift, box, [&](auto const& c) {
                    auto child = item;
                    child.cell = {c[0], c[1]};
                    fn(child);
                });
        }
    };

    template<bool device>
    struct Splits
    {
        auto& coarse(ItemsPatchData& d) const { return Leaving<device>{}.dst(d); }
        auto& coarse_new(ItemsPatchData& d) const { return coarse(d); }
        auto& fine(ItemsPatchData& d) const { return Leaving<device>{}.dst(d); }
    };
} // namespace

TEST(MpiDeviceRefine, splitOnTheDeviceIsTheHosts)
{
    static_assert(RefinesFromDevice<SplitItems, DeviceParticles, 2>);
    for (auto const region : {LevelRegion::Interior, LevelRegion::LevelGhosts})
    {
        auto const h    = two_levels({true, true});
        auto const make = [](Patch<2> const& patch) {
            ItemsPatchData d;
            d.device_domain.cells = ghost_box(d.device_domain, patch.box);
            group(d.device_domain);
            return d;
        };
        auto coarse = allocate(h.levels[0], mpi_rank(), make);
        auto fine   = allocate(h.levels[1], mpi_rank(), make);
        // two items per coarse cell (one in a row's every third), on both sides
        for_each_patch(coarse, [&](auto const& patch, auto& d) {
            core::for_each_point(patch.box, [&](auto const& c) {
                for (int k = 0; k < 2 - (mod(c[1], 3) == 0); ++k)
                {
                    toy::Item const item{{c[0], c[1]}, {c[0] + 100 * k, c[1]}, patch.id};
                    d.host_domain.items.push_back(item);
                    d.device_domain.cx.push_back(item.cell[0]);
                    d.device_domain.cy.push_back(item.cell[1]);
                    d.device_domain.ox.push_back(item.origin[0]);
                    d.device_domain.oy.push_back(item.origin[1]);
                    d.device_domain.from.push_back(item.from_patch);
                }
            });
            group(d.device_domain);
        });

        std::size_t blocks = 0;
        auto map           = make_level_map(h, 0, mpi_rank(), mpi::topology(), 6);
        auto run           = [&]<bool device>() { // one plan: its pieces chosen per call
            mpi::refine(SplitItems{.blocks = &blocks}, region, map, {{"domain", "domain", ""}},
                        std::array{Splits<device>{}}, coarse, fine);
        };
        run.template operator()<true>();
        auto const on_device = sum_over_ranks(blocks);
        run.template operator()<false>();
        EXPECT_EQ(sum_over_ranks(blocks), on_device); // the host's: none
        if (mpi_size() == 1)
        {
            EXPECT_GT(on_device, 0u);
        }

        std::size_t arrived = 0;
        for_each_patch(fine, [&](auto const& patch, auto& d) {
            auto const host = sorted_items(d.host_domain);
            EXPECT_EQ(sorted_items(d.device_domain), host)
                << static_cast<int>(region) << " patch " << patch.id;
            arrived += host.size();
        });
        EXPECT_GT(sum_over_ranks(arrived), 0u);
    }
}
#endif // DAMN_HAVE_MKN_GPU

} // namespace damn::amr


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    // comm from the main thread only, ThreadPool's threads beside it (mpi::Copy's hooks)
    damn::comm::init(argc, argv, damn::comm::Threads::funneled);
    auto const result = RUN_ALL_TESTS();
    damn::comm::finalize();
    return result;
}
