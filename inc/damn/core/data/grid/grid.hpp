#ifndef DAMN_CORE_DATA_GRID_GRID_HPP
#define DAMN_CORE_DATA_GRID_GRID_HPP

#include "damn/core/data/grid/field.hpp"
#include "damn/core/def.hpp"
#include "damn/core/memory/operators.hpp"

#include "mkn/kul/for.hpp"

#include <array>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace damn::core
{

// owns a field's memory (NdArrayImpl), apart from computing routines, which take Field views:
//  they may not be able to handle allocating objects such as vectors
template<typename NdArrayImpl, typename PhysicalQuantity>
class Grid : public NdArrayImpl
{
public:
    using Super                      = NdArrayImpl;
    auto constexpr static dimension  = NdArrayImpl::dimension;
    auto constexpr static alloc_mode = NdArrayImpl::allocator_mode;

    using value_type             = typename NdArrayImpl::type;
    using physical_quantity_type = PhysicalQuantity;
    using field_type             = Field<dimension, PhysicalQuantity, value_type, alloc_mode>;


    Grid()                              = delete;
    Grid(Grid&& source)                 = default;
    Grid& operator=(Grid&& source)      = delete;
    Grid& operator=(Grid const& source) = delete;

    Grid(std::string const& name, PhysicalQuantity qty,
         std::array<std::uint32_t, dimension> const& dims,
         std::optional<value_type> const value = std::nullopt)
        : Super{dims, value}
        , name_{name}
        , qty_{qty}
    {
    }

    Grid(std::string const& name, auto const& layout, PhysicalQuantity qty,
         std::optional<value_type> const value = std::nullopt)
        : Grid{name, qty, alloc_shape(layout, qty), value}
    {
    }

    template<typename... Dims>
    Grid(std::string const& name, PhysicalQuantity qty, Dims... dims)
        requires(std::is_integral_v<Dims> && ...)
        : Grid{name, qty, std::array<std::uint32_t, dimension>{static_cast<std::uint32_t>(dims)...}}
    {
        static_assert(sizeof...(Dims) == dimension, "Invalid dimension");
    }

    Grid(Grid const& source) // let field_ default
        : Super{source}
        , name_{source.name()}
        , qty_{source.physicalQuantity()}
    {
    }

    MKN_KUL_FN_SIG_RET std::string name() const { return name_; }
    MKN_KUL_FN_SIG_RET constexpr PhysicalQuantity physicalQuantity() const { return qty_; }

    void copyData(auto const& that)
    {
        if (mkn::kul::for_N_any<dimension>(
                [&](auto i) { return this->shape()[i] != that.shape()[i]; }))
            throw std::runtime_error("Grid::copyData: Incompatible input shape");
        // the allocator's copy: on the device for unified memory, not a host loop over it
        damn::core::mem::copy<alloc_mode>(Super::data(), that.data(), Super::size());
    }

    // owning its values: usable unless empty, never set from another's
    bool isUsable() const { return field_.isUsable(); }
    bool isSettable() const { return false; }

    MKN_KUL_FN_SIG_RET auto& vector() const { return Super::vector(); }

    // the storage as shape (within its capacity): field_ too
    Grid& reshape(auto const& shape)
    {
        Super::reshape(shape);
        field_ = field_type{name_, qty_, Super::data(), Super::shape()};
        return *this;
    }

    void zero() { field_.zero(); }              // is always usable
    void fill(auto const v) { field_.fill(v); } // is always usable

    // returns view when getting address of this object, could be misleading, but convenient
    MKN_KUL_FN_SIG_RET auto operator&() { return &field_; }
    MKN_KUL_FN_SIG_RET auto operator&() const { return &field_; }

    MKN_KUL_FN_SIG_RET operator field_type&() { return field_; }
    MKN_KUL_FN_SIG_RET auto& operator*() { return field_; }
    MKN_KUL_FN_SIG_RET auto& operator*() const { return field_; }

    template<typename, typename>
    friend std::ostream& operator<<(std::ostream& out, Grid const&);

private:
    // resetting the storage or resizing its vector would leave field_ on the old values
    using Super::reset;
    using Super::vector;

    std::string name_{"No Name"};
    PhysicalQuantity qty_;
    field_type field_{name_, qty_, Super::data(), Super::shape()};
};




template<typename Arr, typename PQ>
inline std::ostream& operator<<(std::ostream& out, Grid<Arr, PQ> const& f)
{
    out << *f;
    return out;
}

template<typename Arr, typename PQ>
inline auto sum_field(Grid<Arr, PQ> const& f)
{
    return sum_field(*f);
}

template<typename Arr, typename PQ>
inline auto sum_not_nan(Grid<Arr, PQ> const& f)
{
    return sum_not_nan(*f);
}


} // namespace damn::core

#endif
