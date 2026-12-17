#ifndef DAMN_AMR_CARTESIAN_PATCH_SHAPE_HPP
#define DAMN_AMR_CARTESIAN_PATCH_SHAPE_HPP

// how a level's boxes are chopped into patches, as the client's input gives it (the client parses
//  its input, damn takes this): doc/amr/decompose.md

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/std/array.hpp"

#include <array>
#include <cstddef>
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



template<std::size_t dim>
constexpr std::array<int, dim> as_cells(std::array<std::size_t, dim> const& size)
{
    std::array<int, dim> cells{};
    for (std::size_t d = 0; d < dim; ++d)
        cells[d] = static_cast<int>(size[d]);
    return cells;
}

} // namespace damn::amr::cartesian

#endif // DAMN_AMR_CARTESIAN_PATCH_SHAPE_HPP
