#ifndef DAMN_CORE_DATA_FIELD_PHYSICAL_QUANTITY_HPP
#define DAMN_CORE_DATA_FIELD_PHYSICAL_QUANTITY_HPP

// a field, or anything else carrying the client's quantity, its centering a client's
//  centering<dim>(quantity) (doc/core/data/grid/patch_layout.md)

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"

#include <cstddef>

namespace damn::core
{
template<typename T>
concept HasPhysicalQuantity = requires(T t) { t.physicalQuantity(); };

// the centering of what carries a quantity: its quantity's
template<std::size_t dim, HasPhysicalQuantity HasQuantity>
MKN_KUL_FN_SIG_RET constexpr auto centering(HasQuantity const& has_quantity) DAMN_ALL;
} // namespace damn::core


namespace damn::core
{
template<std::size_t dim, HasPhysicalQuantity HasQuantity>
constexpr auto centering(HasQuantity const& has_quantity) DAMN_ALL
{
    return centering<dim>(has_quantity.physicalQuantity());
}
} // namespace damn::core

#endif // DAMN_CORE_DATA_FIELD_PHYSICAL_QUANTITY_HPP
