#ifndef DAMN_CORE_DATA_GRID_VECFIELD_HPP
#define DAMN_CORE_DATA_GRID_VECFIELD_HPP

#include "damn/core/data/grid/tensorfield.hpp"

namespace damn::core
{
template<typename Field_t, typename PhysicalQuantity>
using VecField = TensorField<Field_t, PhysicalQuantity, /*rank=*/1>;
} // namespace damn::core

#endif
