#ifndef DAMN_CORE_GEOMETRY_COORDINATES_HPP
#define DAMN_CORE_GEOMETRY_COORDINATES_HPP

// the physical coordinates of every point of an AMR box, one vector per direction, with the AMR
//  index of each entry in the same order: doc/core/geometry/centering.md

#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/centered_box.hpp" // IWYU pragma: keep (coordinate: a dependent call)
#include "damn/core/geometry/centering.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/span.hpp"

#include "mkn/kul/for.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace damn::core
{
template<typename Type, std::size_t dim>
struct Box;

template<std::size_t dim>
struct CoordinateVectors
{
    std::array<std::vector<double>, dim> xyz;
    std::vector<Point<int, dim>> points;

    auto size() const { return points.size(); }
    // a span per direction
    auto spans() const;
};

template<std::size_t dim>
CoordinateVectors<dim> coordinate_vectors(std::array<double, dim> const& dx,
                                          Box<int, dim> const& amr,
                                          Centerings<dim> const& centering);
} // namespace damn::core


namespace damn::core
{
template<std::size_t dim>
auto CoordinateVectors<dim>::spans() const
{
    return mkn::kul::for_N<dim, mkn::kul::for_N_R_mode::make_array>(
        [&](auto i) { return make_span(xyz[i]); });
}

template<std::size_t dim>
CoordinateVectors<dim> coordinate_vectors(std::array<double, dim> const& dx,
                                          Box<int, dim> const& amr,
                                          Centerings<dim> const& centering)
{
    CoordinateVectors<dim> cv;
    cv.points.reserve(amr.size());
    for (auto& x : cv.xyz)
        x.reserve(amr.size());

    for_each_point(amr, [&](auto const& p) {
        Point<int, dim> const point{p};
        auto const x = coordinate(dx, point, centering);
        for (std::size_t i = 0; i < dim; ++i)
            cv.xyz[i].emplace_back(x[i]);
        cv.points.emplace_back(point);
    });
    return cv;
}
} // namespace damn::core

#endif // DAMN_CORE_GEOMETRY_COORDINATES_HPP
