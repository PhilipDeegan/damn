// field refines on the device (an operator with device_target and refine_point, fields in unified
//  memory) give the host path's bits: doc/amr/inter_level.md (On the device)

#include "damn/core/def/damn_config.hpp"

#include "damn/amr/inter_level.hpp"

#include "gtest/gtest.h"

// the blend in time, alpha b fused with the rounded (1 - alpha) a on the host and the device:
//  these operands round the plain sum (or the other product fused) to another last bit
TEST(DeviceFieldRefine, theBlendInTimeRoundsOneWay)
{
    EXPECT_EQ(damn::amr::detail::interpolate(1. / 3, .1, .51), 0.21433333333333335);
}

#if DAMN_HAVE_MKN_GPU

#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (gpu::Vec_t)
#include "damn/core/memory/box_span.hpp"

#include "damn/amr/hierarchy.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/topology.hpp"

#include "tst/damn/amr/toy.hpp"

#include "mkn/kul/limits.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace damn::amr
{
namespace
{
    // values in C order over the ghost box, in host or unified memory
    template<bool device>
    struct CField
    {
        bool static constexpr on_device = device;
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

    // Bx (primal in x: pieces of neighbour coarse patches overlap on their shared face), rho
    //  and its value at the step's end (cell corners), each side
    struct DevicePatchData
    {
        std::array<CField<false>, 3> host;
        std::array<CField<true>, 3> device;
    };
    // the plans' geometry (by name): either side, the same boxes
    void for_each_resource(DevicePatchData& d, auto&& fn)
    {
        fn("Bx", d.host[0]);
        fn("rho", d.host[1]);
        fn("rho_new", d.host[2]);
    }

    // by name the device fields, Bx or rho_new left out where without
    struct ByNamePatchData
    {
        DevicePatchData d;
        bool without_bx = false, without_rho_new = false;
    };
    void for_each_resource(ByNamePatchData& b, auto&& fn)
    {
        if (!b.without_bx)
            fn("Bx", b.d.device[0]);
        fn("rho", b.d.device[1]);
        if (!b.without_rho_new)
            fn("rho_new", b.d.device[2]);
    }

    template<bool device>
    struct Side // pair 0: Bx, pair 1: rho in time with rho_new
    {
        std::size_t i;
        auto& field(DevicePatchData& d, std::size_t const k) const
        {
            if constexpr (device)
                return d.device[k];
            else
                return d.host[k];
        }
        auto& coarse(DevicePatchData& d) const { return field(d, i); }
        auto& coarse_new(DevicePatchData& d) const { return field(d, 2); }
        auto& fine(DevicePatchData& d) const { return field(d, i); }
    };

    // a fine point from the coarse point under it and its upper neighbours, weights powers of
    //  two (a device contracting a product and a sum gives the same bits)
    struct Average
    {
        int stencil = 1;

        static double at(Point2 const& p, auto const& coarse)
        {
            auto const q = core::floor_div(p, 2);
            return .5 * coarse(q) + .25 * coarse(q + Point2{std::array{1, 0}})
                   + .25 * coarse(q + Point2{std::array{0, 1}});
        }

        void operator()(CField<false>& f, Box2 const& cells, Box2 const& box,
                        BoxValues<double const, 2> const& coarse) const
        {
            core::for_each_point(box, [&](auto const& p) { value(f, cells, p) = at(p, coarse); });
        }

        struct Target
        {
            double* out;
            Box2 out_box;
            double const* in;
            Box2 in_box;
            bool operator==(Target const&) const = default;
        };
        Target device_target(CField<true>& f, Box2 const& cells, Box2 const& /*box*/,
                             BoxValues<double const, 2> const& coarse) const
        {
            auto const s = box_span(f, cells);
            return {s.ptr, s.box, coarse.data, coarse.box};
        }
        MKN_KUL_FN_SIG_ALL static void refine_point(Target const& t, Point2 const& p)
        {
            auto const flat = [](Box2 const& box, Point2 const& q) {
                return static_cast<std::size_t>(q[0] - box.lower[0])
                           * static_cast<std::size_t>(box.upper[1] - box.lower[1] + 1)
                       + static_cast<std::size_t>(q[1] - box.lower[1]);
            };
            auto const q  = core::floor_div(p, 2);
            auto const in = [&](int const dx, int const dy) {
                return t.in[flat(t.in_box, Point2{std::array{q[0] + dx, q[1] + dy}})];
            };
            t.out[flat(t.out_box, p)] = .5 * in(0, 0) + .25 * in(1, 0) + .25 * in(0, 1);
        }
    };

    Hierarchy<2> two_levels(std::array<bool, 2> const periodic)
    {
        auto h       = make_hierarchy(periodic);
        h.max_levels = 2;
        h.ratio      = 2;
        // A and B side by side, C at the upper corner
        std::vector<Box2> const boxes{Box2{std::array{0, 0}, std::array{5, 3}},
                                      Box2{std::array{6, 0}, std::array{11, 3}},
                                      Box2{std::array{10, 6}, std::array{15, 11}}};
        set_level(h, make_level(1, boxes, std::vector<int>(boxes.size(), 0)));
        return h;
    }

    DevicePatchData make_data(Patch<2> const& patch)
    {
        DevicePatchData d;
        for (std::size_t k = 0; k < 3; ++k)
        {
            d.host[k].primal = d.device[k].primal = {true, k > 0}; // Bx: dual in y
            d.host[k].v.assign(ghost_box(d.host[k], patch.box).size(), nan);
            d.device[k].v.assign(d.host[k].v.size(), nan);
        }
        return d;
    }

    bool same_bits(double const a, double const b)
    {
        return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b)
               or (std::isnan(a) and std::isnan(b));
    }
} // namespace

TEST(DeviceFieldRefine, theDeviceGivesTheHostsBits)
{
    static_assert(RefinesFieldOnDevice<Average, CField<true>, 2>);
    static_assert(!RefinesFieldOnDevice<Average, CField<false>, 2>);
    std::vector<LevelPair> const pairs{{"Bx", "Bx", ""}, {"rho", "rho", "rho_new"}};

    std::size_t compared = 0, waves = 0;
    for (auto const periodic : {false, true})
        for (auto const region : {LevelRegion::Interior, LevelRegion::LevelGhosts})
            for (auto const alpha : {0., .5, .3, .51, 1.}) // .3, .51: not powers of two
            {
                auto const h = two_levels({periodic, periodic});
                auto coarse  = allocate(h.levels[0], 0, make_data);
                auto fine    = allocate(h.levels[1], 0, make_data);
                // domain values, NaN ghosts; each patch its own on shared points (Bx's faces):
                //  the last piece written there shows
                for (std::size_t i = 0; i < size(coarse); ++i)
                    for (std::size_t k = 0; k < 3; ++k)
                        core::for_each_point(
                            domain_box(coarse.data[i].host[k], coarse.patches[i].box),
                            [&](auto const& p) {
                                auto const v = 0.1 + 1. / (3. + static_cast<double>(k))
                                               + 1e-3 * f_of(h, p) / 7.
                                               + 1e-5 * static_cast<double>(i);
                                value(coarse.data[i].host[k], coarse.patches[i].box, p)   = v;
                                value(coarse.data[i].device[k], coarse.patches[i].box, p) = v;
                            });

                auto run = [&]<bool device>() { // a level map each: plans of their own
                    auto map = make_level_map(h, 0, 0, single_node(), reach * 2);
                    refine(Average{}, region, map, pairs,
                           std::array{Side<device>{0}, Side<device>{1}}, coarse, fine, alpha);
                    for (auto const& [_, plan] : map.plans)
                    {
                        auto const* table = static_cast<detail::DeviceFieldTable<2> const*>(
                            plan->device_fields.get());
                        EXPECT_EQ(table and table->usable, device);
                        if (table)
                            waves = mkn::kul::max_of(waves, table->waves.size());
                    }
                };
                run.template operator()<true>();
                run.template operator()<false>();

                for (std::size_t i = 0; i < size(fine); ++i)
                    for (std::size_t k = 0; k < 2; ++k)
                        core::for_each_point(
                            ghost_box(fine.data[i].host[k], fine.patches[i].box),
                            [&](auto const& p) {
                                auto const x = value(fine.data[i].host[k], fine.patches[i].box, p);
                                auto const y
                                    = value(fine.data[i].device[k], fine.patches[i].box, p);
                                EXPECT_TRUE(same_bits(x, y))
                                    << periodic << " " << static_cast<int>(region) << " " << alpha
                                    << " patch " << i << " field " << k << " " << p << ": " << x
                                    << " " << y;
                                compared += !std::isnan(x);
                            });
            }
    EXPECT_GT(compared, 0u);
    EXPECT_GT(waves, 1u); // overlapping pieces met (Bx's shared faces), written in order
}

// a fine patch without a pair's resource (by name) throws, as on the host
TEST(DeviceFieldRefine, aMissingFineResourceThrows)
{
    std::vector<LevelPair> const pairs{{"Bx", "Bx", ""}};
    auto const h       = two_levels({false, false});
    auto const by_name = [](Patch<2> const& patch) { return ByNamePatchData{make_data(patch)}; };
    auto coarse        = allocate(h.levels[0], 0, by_name);
    auto fine          = allocate(h.levels[1], 0, by_name);
    auto map           = make_level_map(h, 0, 0, single_node(), reach * 2);
    refine(Average{}, LevelRegion::Interior, map, pairs, coarse, fine); // all there: the device's
    ASSERT_EQ(map.plans.size(), 1u);
    auto const* table = static_cast<detail::DeviceFieldTable<2> const*>(
        map.plans.begin()->second->device_fields.get());
    ASSERT_TRUE(table and table->usable);

    for (std::size_t i = 0; i < size(fine); ++i)
    {
        fine.data[i].without_bx = true;
        EXPECT_THROW(refine(Average{}, LevelRegion::Interior, map, pairs, coarse, fine),
                     std::runtime_error);
        fine.data[i].without_bx = false;
    }
}

// alpha 0 reads no coarse value at the step's end, as the host path: a plan made with one goes on
//  without it, and takes it again after
TEST(DeviceFieldRefine, alphaZeroReadsNoNewCoarse)
{
    std::vector<LevelPair> const pairs{{"rho", "rho", "rho_new"}};
    auto const h       = two_levels({false, false});
    auto const by_name = [](Patch<2> const& patch) { return ByNamePatchData{make_data(patch)}; };
    auto coarse        = allocate(h.levels[0], 0, by_name);
    auto fine          = allocate(h.levels[1], 0, by_name);
    auto map           = make_level_map(h, 0, 0, single_node(), reach * 2);
    refine(Average{}, LevelRegion::Interior, map, pairs, coarse, fine, .3);
    ASSERT_EQ(map.plans.size(), 1u);
    auto const* table = static_cast<detail::DeviceFieldTable<2> const*>(
        map.plans.begin()->second->device_fields.get());
    ASSERT_TRUE(table and table->usable);

    for (std::size_t i = 0; i < size(coarse); ++i)
        coarse.data[i].without_rho_new = true;
    EXPECT_NO_THROW(refine(Average{}, LevelRegion::Interior, map, pairs, coarse, fine, 0.));
    for (std::size_t i = 0; i < size(coarse); ++i)
        coarse.data[i].without_rho_new = false;
    EXPECT_NO_THROW(refine(Average{}, LevelRegion::Interior, map, pairs, coarse, fine, .3));
}

} // namespace damn::amr

#else

TEST(DeviceFieldRefine, needsAGpuBuild)
{
    GTEST_SKIP() << "no GPU in this build";
}

#endif // DAMN_HAVE_MKN_GPU

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
