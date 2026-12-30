#ifndef DAMN_AMR_CARTESIAN_PATCH_SHAPE_HPP
#define DAMN_AMR_CARTESIAN_PATCH_SHAPE_HPP

// how a level's boxes are chopped into patches, as the client's input gives it (the client parses
//  its input, damn takes this): doc/amr/decompose.md

#include "damn/core/geometry/box.hpp"

#include "damn/amr/hierarchy.hpp"

#include "damn/input/amr.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/std/array.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace damn::amr::cartesian
{
template<std::size_t dim>
struct PatchShape
{
    using Size = std::array<std::size_t, dim>;

    // per level, a size per class of cells (doc/amr/decompose.md#coupling); 0: as the rest
    Size largest{};                // a patch's, in the level's cells: the decoupled rest's
    std::vector<Size> per_level{}; // per level, else largest
    std::vector<Size> coupled{}; // the coupled class; coupling off: the cells under the finer level
    std::vector<Size> edge{};    // the edge class
    Size smallest = mkn::kul::ConstArray<std::size_t, dim>(3); // a patch's, cells
};

// a size as box coordinates (signed: a box reaches below 0)
template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr std::array<int, dim>
as_cells(std::array<std::size_t, dim> const& size);

// amr resolved (damn::input::resolved): largest_patch_size, else each level's domain (level 0's
//  cells on a refined level cut its boxes in 2^dim per level); smallest_patch_size
template<std::size_t dim>
MKN_KUL_FN_SIG_RET PatchShape<dim> patch_shape_from(damn::input::Amr const& amr,
                                                    damn::amr::Hierarchy<dim> const& boxes);



template<std::size_t dim>
constexpr std::array<int, dim> as_cells(std::array<std::size_t, dim> const& size)
{
    std::array<int, dim> cells{};
    for (std::size_t d = 0; d < dim; ++d)
        cells[d] = static_cast<int>(size[d]);
    return cells;
}

template<std::size_t dim>
PatchShape<dim> patch_shape_from(damn::input::Amr const& amr,
                                 damn::amr::Hierarchy<dim> const& boxes)
{
    using Size         = PatchShape<dim>::Size;
    auto const size_of = [](auto const& cells, std::string const& name) {
        Size size{};
        for (std::size_t i = 0; i < dim; ++i)
        {
            if (cells[i] < 1)
                throw std::runtime_error("patch_shape_from: " + name + " above 0 per direction");
            size[i] = static_cast<std::size_t>(cells[i]);
        }
        return size;
    };
    PatchShape<dim> shape{.largest  = size_of(boxes.domain.shape().toArray(), "the domain"),
                          .smallest = size_of(amr.smallest_patch_size, "smallest_patch_size")};
    if (!amr.largest_patch_size.empty())
        shape.largest = size_of(amr.largest_patch_size, "largest_patch_size");
    else
        for (auto [ln, box] = std::pair{0, boxes.domain}; ln < boxes.max_levels; ++ln)
        {
            shape.per_level.push_back(size_of(box.shape().toArray(), "a level's domain"));
            if (ln + 1 < boxes.max_levels)
                box = damn::core::refine(box, boxes.ratio);
        }
    return shape;
}

} // namespace damn::amr::cartesian

#endif // DAMN_AMR_CARTESIAN_PATCH_SHAPE_HPP
