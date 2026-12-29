#ifndef DAMN_AMR_CARTESIAN_YEE_HPP
#define DAMN_AMR_CARTESIAN_YEE_HPP

// the Yee centerings of a Cartesian staggered grid: nodes, cells, a face and an edge per
//  direction: doc/core/geometry/centering.md

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/centering.hpp"

#include <cassert>
#include <cstddef>

namespace damn::amr::cartesian::yee
{
// primal everywhere (values on the nodes)
template<std::size_t dim = 3>
MKN_KUL_FN_SIG_RET constexpr core::Centerings<dim> node() DAMN_ALL;
// dual everywhere (cell averages)
template<std::size_t dim = 3>
MKN_KUL_FN_SIG_RET constexpr core::Centerings<dim> cell() DAMN_ALL;
// the face normal to d (< dim): primal along d, dual across (a normal component, a flux through it)
template<std::size_t dim = 3>
MKN_KUL_FN_SIG_RET constexpr core::Centerings<dim> face(std::size_t d) DAMN_ALL;
// the edge along d (< dim): dual along d, primal across (a tangential component)
template<std::size_t dim = 3>
MKN_KUL_FN_SIG_RET constexpr core::Centerings<dim> edge(std::size_t d) DAMN_ALL;
} // namespace damn::amr::cartesian::yee


namespace damn::amr::cartesian::yee
{
template<std::size_t dim>
constexpr core::Centerings<dim> node() DAMN_ALL
{
    return core::primal_centering<dim>();
}

template<std::size_t dim>
constexpr core::Centerings<dim> cell() DAMN_ALL
{
    return core::dual_centering<dim>();
}

template<std::size_t dim>
constexpr core::Centerings<dim> face(std::size_t const d) DAMN_ALL
{
    assert(d < dim);
    auto c = cell<dim>();
    c[d]   = core::Centering::primal;
    return c;
}

template<std::size_t dim>
constexpr core::Centerings<dim> edge(std::size_t const d) DAMN_ALL
{
    assert(d < dim);
    auto c = node<dim>();
    c[d]   = core::Centering::dual;
    return c;
}
} // namespace damn::amr::cartesian::yee

#endif // DAMN_AMR_CARTESIAN_YEE_HPP
