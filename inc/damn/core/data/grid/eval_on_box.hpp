#ifndef DAMN_CORE_DATA_GRID_EVAL_ON_BOX_HPP
#define DAMN_CORE_DATA_GRID_EVAL_ON_BOX_HPP

#include "damn/core/def/detail/mkn_gpu.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"

// the kernel backend: mkn::gpu launches
#if DAMN_HAVE_MKN_GPU
#include "damn/core/data/grid/detail/eval_on_box_mkn_gpu.hpp"
#endif

#include "damn/core/geometry/box_spans.hpp"

#include <cstddef>
#include <stdexcept> // IWYU pragma: keep (std::runtime_error, without a GPU build)

namespace damn::core
{
template<typename Type, std::size_t dim>
struct Box;
} // namespace damn::core

namespace damn::core::gpu
{
// fn(index, args...) on device, one launch over box
template<typename T, std::size_t S, typename... Args>
void eval_on_box(auto& fn, damn::core::Box<T, S> const& box, Args&... args)
{
    DAMN_LOG_LINE_SS(box.size());
#if DAMN_HAVE_MKN_GPU
    impl::BoxKernel::evalOnBox(fn, box, args...);
#else
    throw std::runtime_error("eval_on_box: needs a GPU build");
#endif
}
} // namespace damn::core::gpu

namespace damn::core
{
// fn(index, args...) for each point of box: a host loop for CPU fields, else one launch
// field only selects where to run: pass it among args to use it in fn
template<typename Field, typename Fn, typename T, std::size_t S, typename... Args>
void eval_on_box(Field const& /*field*/, damn::core::Box<T, S> const& box, Fn&& fn, Args&&... args)
{
    if constexpr (Field::alloc_mode == damn::AllocatorMode::CPU)
        damn::core::for_each_point(box, [&](auto const& bix) { fn(bix, args...); });
    else
        gpu::eval_on_box(fn, box, args...);
}
} // namespace damn::core

#endif /* DAMN_CORE_DATA_GRID_EVAL_ON_BOX_HPP */
