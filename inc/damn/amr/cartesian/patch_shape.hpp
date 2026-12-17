#ifndef DAMN_AMR_CARTESIAN_PATCH_SHAPE_HPP
#define DAMN_AMR_CARTESIAN_PATCH_SHAPE_HPP

// how a level's boxes are chopped into patches, as the client's input gives it (the client parses
//  its input, damn takes this): doc/amr/decompose.md

#include "mkn/kul/std/array.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace damn::amr::cartesian
{
template<std::size_t dim>
struct PatchShape
{
    std::array<int, dim> largest{};                  // a patch's, in the level's cells
    std::vector<std::array<int, dim>> per_level{};   // per level, else largest
    std::vector<std::array<int, dim>> under_finer{}; // per level, under the finer level; 0: none
    std::array<int, dim> smallest = mkn::kul::ConstArray<int, dim>(3); // a patch's, cells
};

} // namespace damn::amr::cartesian

#endif // DAMN_AMR_CARTESIAN_PATCH_SHAPE_HPP
