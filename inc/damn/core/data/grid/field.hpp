#ifndef DAMN_CORE_DATA_GRID_FIELD_HPP
#define DAMN_CORE_DATA_GRID_FIELD_HPP

#include "damn/core/data/ndarray/ndarray_view.hpp"
#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/math.hpp"
#include "mkn/kul/meta.hpp"
#include "mkn/kul/std/array.hpp"

// #include <stdexcept>

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include <version>

namespace damn::core
{

template<typename PhysicalQuantity, typename Data_t = double>
struct FieldOpts
{
    using physical_quantity_type = PhysicalQuantity;
    using value_type             = Data_t;

    std::size_t dimension;
    damn::AllocatorMode alloc_mode = damn::AllocatorMode::CPU;
};


} // namespace damn::core

namespace damn::core::basic
{

template<auto opts> // NO STRINGS OR STD LIB!
class Field : public damn::core::NdArrayView<opts.dimension, typename decltype(opts)::value_type>
{
    using FieldOpts = decltype(opts);

public:
    using physical_quantity_type     = FieldOpts::physical_quantity_type;
    using value_type                 = typename FieldOpts::value_type;
    using Super                      = damn::core::NdArrayView<opts.dimension, value_type>;
    auto constexpr static alloc_mode = opts.alloc_mode;
    auto constexpr static dimension  = opts.dimension;

    // a null view: not usable, e.g. a part of a view that is absent at runtime
    Field()
        : Super{nullptr, mkn::kul::ConstArray<std::uint32_t, opts.dimension>()}
        , qty_{}
    {
    }

    Field(physical_quantity_type qty, value_type* data = nullptr,
          std::array<std::uint32_t, opts.dimension> const& dims
          = mkn::kul::ConstArray<std::uint32_t, opts.dimension>())
        : Super{data, dims}
        , qty_{qty}
    {
    }

    MKN_KUL_FN_SIG_RET auto& physicalQuantity() const DAMN_ALL { return qty_; }

    bool isUsable() const DAMN_ALL { return Super::data() != nullptr; }
    bool isSettable() const DAMN_ALL { return !isUsable(); }

    auto& operator*() { return super(); }
    auto& operator*() const { return super(); }

    Super& super() DAMN_ALL { return *this; }
    Super const& super() const DAMN_ALL { return *this; }

    template<auto>
    friend std::ostream& operator<<(std::ostream& out, Field const&);


protected:
    physical_quantity_type qty_;
};

} // namespace damn::core::basic

namespace damn::core
{
//! a named, multidimensional (1, 2 or 3D) scalar field of a physical quantity
template<std::size_t dim, typename PhysicalQuantity, typename Data_t = double,
         auto alloc_mode_ = damn::AllocatorMode::CPU>
class Field : public basic::Field<FieldOpts<PhysicalQuantity, Data_t>{dim, alloc_mode_}>
{
    static_assert(std::is_same_v<decltype(alloc_mode_), damn::AllocatorMode>);

public:
    using Super = basic::Field<FieldOpts<PhysicalQuantity, Data_t>{dim, alloc_mode_}>;
    auto constexpr static dimension  = dim;
    auto constexpr static alloc_mode = alloc_mode_;
    using value_type                 = Data_t;
    using physical_quantity_type     = PhysicalQuantity;


    Field(std::string const& name, PhysicalQuantity qty, value_type* data = nullptr,
          std::array<std::uint32_t, dim> const& dims = mkn::kul::ConstArray<std::uint32_t, dim>())
        : Super{qty, data, dims}
        , name_{name}
    {
    }

    Field(Field const& source)            = default;
    Field(Field&& source)                 = default;
    Field& operator=(Field&& source)      = default;
    Field& operator=(Field const& source) = default;

    auto& operator=(Field* src)
    {
        setBuffer(src);
        return *this;
    }


    MKN_KUL_FN_SIG_RET auto& name() const { return name_; }

    void copyData(Field const& source) { Super::fill_from(source); }

    void setBuffer(std::nullptr_t /*ptr*/) DAMN_ALL { setBuffer(static_cast<Field*>(nullptr)); }

    template<typename FieldLike>
    void setBuffer(FieldLike* const field) DAMN_ALL
    {
        auto data = field ? field->data() : nullptr;
        if (data)
        {
            assert(field->name() == this->name());
            Super::setShape(field->shape());
        }
        Super::setBuffer(data);
    }

    void setData(Data_t* const data) DAMN_ALL { Super::setBuffer(data); }

    bool isUsable() const DAMN_ALL { return Super::data() != nullptr; }
    bool isSettable() const DAMN_ALL { return !isUsable(); }


    template<typename... Args>
    MKN_KUL_FN_SIG_RET auto& operator()(Args&&... args) DAMN_ALL
    {
        if constexpr (alloc_mode == damn::AllocatorMode::CPU)
        {
            DAMN_DEBUG_DO(                                                                  //
                if (!isUsable()) throw std::runtime_error("Field is not usable: " + name_); //
            )
        }

        return super()(args...);
    }
    template<typename... Args>
    MKN_KUL_FN_SIG_RET auto const& operator()(Args&&... args) const DAMN_ALL
    {
        return super()(args...);
    }

    auto& operator*() { return super(); }
    auto& operator*() const { return super(); }



private:
    std::string name_{"No Name"};

    Super& super() DAMN_ALL { return *this; }
    Super const& super() const DAMN_ALL { return *this; }
};


template<typename FieldLike_t, typename Data_t>
auto make_field_from(FieldLike_t const& field, Data_t* data)
{
    using Field_t
        = Field<FieldLike_t::dimension, typename FieldLike_t::physical_quantity_type, Data_t>;

    return Field_t{field.name(), field.physicalQuantity(), data, field.shape()};
}


// an ndarray that knows its physical quantity - excludes plain NdArrayView/NdArrayVector
template<typename T>
concept is_field_c = damn::core::is_ndarray_c<T>
                     and damn::core::HasPhysicalQuantity<std::remove_cvref_t<T> const&>;

template<typename T>
inline constexpr bool is_field_v = is_field_c<T>;




void print_1d_field(auto& out, auto const& comp)
{
    auto const& shape = comp.shape();

    std::size_t idx = -1;
    for (std::size_t i = 0; i < shape[0]; ++i)
        out << comp.data()[++idx] << ", ";
    out << std::endl;
}

void print_2d_field(auto& out, auto const& comp)
{
    auto const& shape = comp.shape();

    std::size_t idx = -1;
    for (std::size_t i = 0; i < shape[0]; ++i)
    {
        for (std::size_t j = 0; j < shape[1]; ++j)
            out << comp.data()[++idx] << ", ";

        out << std::endl;
    }
    out << std::endl;
}

void print_3d_field(auto& out, auto const& comp)
{
    auto const& shape = comp.shape();

    std::size_t idx = -1;
    for (std::size_t i = 0; i < shape[0]; ++i)
    {
        for (std::size_t j = 0; j < shape[1]; ++j)
        {
            for (std::size_t k = 0; k < shape[2]; ++k)
                out << comp.data()[++idx] << ", ";

            out << std::endl;
        }
        out << std::endl;
    }
    out << std::endl;
}



template<auto opts>
inline std::ostream& operator<<(std::ostream& out, basic::Field<opts> const& f)
{
    // out << f.name() << std::endl;

    if constexpr (opts.dimension == 1)
        print_1d_field(out, f);
    if constexpr (opts.dimension == 2)
        print_2d_field(out, f);
    if constexpr (opts.dimension == 3)
        print_3d_field(out, f);

    return out;
}

template<auto opts>
inline auto sum_field(basic::Field<opts> const& f)
{
    return mkn::kul::math::sum(f);
}

template<auto opts>
inline auto sum_not_nan(basic::Field<opts> const& f)
{
    typename basic::Field<opts>::value_type s = 0;
    for (auto const& v : f)
        if (!std::isnan(v))
            s += v;
    return s;
}


template<auto opts>
void check_field(basic::Field<opts> const& /*f*/, auto const& /*layout*/)
{
}


template<auto opts>
void check_field(basic::Field<opts> const& f)
{
#if DAMN_DEBUG
    for (auto const& v : f)
    {
        if (std::isnan(v))
        {
            DAMN_LOG_LINE_SS("\n" << f);
        }
        assert(not std::isnan(v));
        // assert(v == 0 or std::abs(v) > 1e-40);
    }
#endif // DAMN_DEBUG
}


template<typename Field_t>
void check_field(std::vector<Field_t> const& vec)
{
#if DAMN_DEBUG
    for (auto const& f : vec)
        check_field(mkn::kul::deref(f));
#endif // DAMN_DEBUG
}


} // namespace damn::core


#endif
