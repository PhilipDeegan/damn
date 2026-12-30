#ifndef DAMN_AMR_FIELD_RESOURCE_HPP
#define DAMN_AMR_FIELD_RESOURCE_HPP

// a field as a damn::amr resource, a small handle made on the fly: doc/amr/field_resource.md

#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/centered_box.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/memory/allocators.hpp"
#include "damn/core/memory/box_span.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace damn::core
{
template<typename Type, std::size_t dim>
class Point;
} // namespace damn::core

namespace damn::amr
{
template<typename Field, std::uint32_t gw>
struct FieldResource
{
    auto static constexpr dimension = Field::dimension;
    // in unified memory: damn's same rank copies run on the device over box_span (data + box)
    bool static constexpr on_device = Field::alloc_mode == damn::AllocatorMode::GPU_UNIFIED;
    Field* field;
};

template<std::uint32_t gw, typename Field>
MKN_KUL_FN_SIG_RET auto field_resource(Field& field)
{
    return FieldResource<Field, gw>{std::addressof(field)}; // Grid overloads operator&
}

template<typename Field, std::uint32_t gw>
MKN_KUL_FN_SIG_RET auto domain_box(FieldResource<Field, gw> const& r,
                                   damn::core::Box<int, Field::dimension> const& cells)
{
    return damn::core::centered_box(cells, damn::core::centering<Field::dimension>(*r.field));
}

template<typename Field, std::uint32_t gw>
MKN_KUL_FN_SIG_RET auto ghost_box(FieldResource<Field, gw> const& r,
                                  damn::core::Box<int, Field::dimension> const& cells)
{
    return damn::core::Box<int, Field::dimension>{damn::core::centered_ghost_box(
        cells, damn::core::centering<Field::dimension>(*r.field), gw)};
}

template<typename Field, std::uint32_t gw>
MKN_KUL_FN_SIG_RET auto& value(FieldResource<Field, gw> const& r,
                               damn::core::Box<int, Field::dimension> const& cells,
                               damn::core::Point<int, Field::dimension> const& amr)
{
    return (*r.field)(damn::core::amr_to_local(cells, amr, gw).toArray());
}


// ghosts too: a refined level's level ghosts were filled from the coarser level before its
//  synchronization, they cannot be rebuilt bit for bit
template<typename Field, std::uint32_t gw>
MKN_KUL_FN_SIG_RET auto checkpoint_box(FieldResource<Field, gw> const& r,
                                       damn::core::Box<int, Field::dimension> const& cells)
{
    return ghost_box(r, cells);
}

// a C ordered field's values over its ghost box, written and read in place by checkpoints
template<typename Field, std::uint32_t gw>
    requires(Field::is_c_ordered)
MKN_KUL_FN_SIG_RET auto box_span(FieldResource<Field, gw> const& r,
                                 damn::core::Box<int, Field::dimension> const& cells)
{
    auto const ghost = ghost_box(r, cells);
    if (r.field->size() != ghost.size())
        throw std::runtime_error("damn::amr::box_span: a field not sized for its ghost box");
    return damn::core::BoxSpan<typename Field::value_type, Field::dimension>{r.field->data(),
                                                                             ghost};
}
} // namespace damn::amr

#endif // DAMN_AMR_FIELD_RESOURCE_HPP
