#ifndef DAMN_CORE_GEOMETRY_CENTERING_HPP
#define DAMN_CORE_GEOMETRY_CENTERING_HPP

// where a value sits along a direction of a cell box: on the nodes (primal, at cell faces) or
//  between them (dual, at cell centres): doc/core/geometry/centering.md

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace damn::core
{
enum class Centering : std::uint8_t { primal = 0, dual = 1 };

template<std::size_t dim>
using Centerings = std::array<Centering, dim>;

MKN_KUL_FN_SIG_RET constexpr Centering flip(Centering c) DAMN_ALL;
// 1 for dual: a dual direction has one value less than a primal one, and sits half a cell up
MKN_KUL_FN_SIG_RET constexpr std::uint32_t dual_offset(Centering c) DAMN_ALL;

template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr Centerings<dim> primal_centering() DAMN_ALL;
template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr Centerings<dim> dual_centering() DAMN_ALL;

// a field, or anything else carrying a client's quantity
template<typename T>
concept HasPhysicalQuantity = requires(T t) { t.physicalQuantity(); };

// centering<dim>(x): x's centering per direction. A client's quantities give theirs by overloads
//  found by ADL; a centering is its own, what carries a quantity its quantity's
template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr Centerings<dim> centering(Centerings<dim> const& c) DAMN_ALL;
template<std::size_t dim, HasPhysicalQuantity HasQuantity>
MKN_KUL_FN_SIG_RET constexpr auto centering(HasQuantity const& has_quantity) DAMN_ALL;
// each component's centering (an array of quantities: a vector's, a tensor's)
template<std::size_t dim, typename Components>
MKN_KUL_FN_SIG_RET constexpr auto components_centering(Components const& components) DAMN_ALL;
} // namespace damn::core


namespace damn::core
{
constexpr Centering flip(Centering const c) DAMN_ALL
{
    return c == Centering::primal ? Centering::dual : Centering::primal;
}

constexpr std::uint32_t dual_offset(Centering const c) DAMN_ALL
{
    return c == Centering::dual ? 1 : 0;
}

template<std::size_t dim>
constexpr Centerings<dim> primal_centering() DAMN_ALL
{
    Centerings<dim> c{};
    c.fill(Centering::primal);
    return c;
}

template<std::size_t dim>
constexpr Centerings<dim> dual_centering() DAMN_ALL
{
    Centerings<dim> c{};
    c.fill(Centering::dual);
    return c;
}

template<std::size_t dim>
constexpr Centerings<dim> centering(Centerings<dim> const& c) DAMN_ALL
{
    return c;
}

template<std::size_t dim, HasPhysicalQuantity HasQuantity>
constexpr auto centering(HasQuantity const& has_quantity) DAMN_ALL
{
    return centering<dim>(has_quantity.physicalQuantity());
}

template<std::size_t dim, typename Components>
constexpr auto components_centering(Components const& components) DAMN_ALL
{
    std::array<Centerings<dim>, std::tuple_size_v<Components>> out{};
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = centering<dim>(components[i]);
    return out;
}
} // namespace damn::core

#endif // DAMN_CORE_GEOMETRY_CENTERING_HPP
