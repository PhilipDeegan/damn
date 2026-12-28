#ifndef DAMN_CORE_DATA_GRID_FIELD_TILES_GPU_HPP
#define DAMN_CORE_DATA_GRID_FIELD_TILES_GPU_HPP

// device versions of per tile field operations, for GPU_UNIFIED tiled (vec)fields of one patch:
//  one launch each, a block per job
//  each waits for its launch before returning: the jobs live in its scope
//   todo: async (no wait), the jobs must then outlive the launch

#include "damn/core/data/grid/field_tiles.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/kernels.hpp" // IWYU pragma: keep (gpu::Vec_t, gpu::TileLauncher: GPU builds)

#include <stdexcept>
#include <type_traits>

namespace damn::core::detail
{
// the components of a tiled field or vecfield, for fn(component)
void for_each_tiled_component(auto& tiled, auto&& fn)
{
    if constexpr (is_field_tile_set_v<std::remove_cvref_t<decltype(tiled)>>)
        fn(tiled);
    else
        for (auto& c : tiled)
            fn(c);
}

template<typename View_t, typename Box_t>
struct GhostCopyJob
{
    View_t dst, src;
    Box_t dst_box, src_box;
};

// fn(job) on the device, a block per job
void launch_jobs([[maybe_unused]] auto const& jobs, [[maybe_unused]] auto&& fn)
{
#if DAMN_HAVE_GPU
    if (jobs.empty())
        return;
    using Launcher = damn::core::gpu::TileLauncher</*sync=*/true>;
    auto* const jp = jobs.data();
    Launcher{jobs.size()}([=] DAMN_ALL() mutable { fn(jp[Launcher::tile_idx()]); });
#else
    throw std::runtime_error("field tiles: GPU_UNIFIED needs a GPU build");
#endif
}
} // namespace damn::core::detail


namespace damn::core
{
// device version of sync_inner_ghosts: every tile's ghosts from its neighbours' domains, for every
//  component, a block per (tile, neighbour) overlap, threads stride its points
void sync_inner_ghosts_on_device(auto& tiled)
{
#if DAMN_HAVE_GPU
    using Launcher = damn::core::gpu::TileLauncher</*sync=*/true>;

    auto const& jobs = [&]() -> auto& {
        auto& first = [&]() -> auto& {
            if constexpr (is_field_tile_set_v<std::remove_cvref_t<decltype(tiled)>>)
                return tiled;
            else
                return tiled[0];
        }();
        using View_t = std::remove_cvref_t<decltype(first()[0]())>;
        using Box_t
            = damn::core::Box<std::uint32_t, std::remove_cvref_t<decltype(first)>::dimension>;
        using Job_t = detail::GhostCopyJob<View_t, Box_t>;

        static thread_local damn::core::gpu::Vec_t<Job_t> jobs_; // kept between launches
        jobs_.clear();
        detail::for_each_tiled_component(tiled, [&](auto& field) {
            for (std::size_t ti = 0; ti < field().size(); ++ti)
                field.for_each_inner_ghost_overlap(
                    ti, [&](auto& t0, auto const& t1, auto const& dst, auto const& src) {
                        jobs_.push_back(Job_t{t0(), t1(), dst, src});
                    });
        });
        return jobs_;
    }();

    using Job_t = std::remove_cvref_t<decltype(jobs)>::value_type;
    detail::launch_jobs(jobs, [] DAMN_ALL(Job_t job) {
        Launcher::for_each_index(job.dst_box.size(), [&](auto const i) {
            job.dst(damn::core::point_at(job.dst_box, i))
                = job.src(damn::core::point_at(job.src_box, i));
        });
    });
#else
    throw std::runtime_error("sync_inner_ghosts_on_device: needs a GPU build");
#endif
}
} // namespace damn::core

#endif /* DAMN_CORE_DATA_GRID_FIELD_TILES_GPU_HPP */
