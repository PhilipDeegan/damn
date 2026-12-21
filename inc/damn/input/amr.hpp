#ifndef DAMN_INPUT_AMR_HPP
#define DAMN_INPUT_AMR_HPP

#include "damn/core/one_of.hpp"

#include "damn/input/grid.hpp"
#include "mkn/kul/dao.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

// a simulation's mesh refinement as input (doc/input.md): how many levels, patch sizes, nesting,
//  and refinement by given boxes or by tagging
namespace damn::input
{

enum class Clustering : std::uint8_t { tile, berger };
enum class Refinement : std::uint8_t { boxes, tagging };

} // namespace damn::input


template<>
struct mkn::kul::dao::names<damn::input::Clustering>
{
    static constexpr std::string_view of[] = {"tile", "berger"};
};
template<>
struct mkn::kul::dao::names<damn::input::Refinement>
{
    static constexpr std::string_view of[] = {"boxes", "tagging"};
};


namespace damn::input
{

struct BoxInput
{
    std::vector<int> lower{}, upper{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"lower", self.lower, dao::required},
                          dao::kv{"upper", self.upper, dao::required}};
    }
};

// per level from level 0, the boxes of it refined: a level more each
struct RefinementBoxes
{
    std::vector<std::vector<BoxInput>> levels{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"levels", self.levels}};
    }
};

// what to refine found each regrid: the method by name (the model's taggers), its threshold
struct Tagging
{
    std::string method = "default";
    double threshold   = 0.1;

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"method", self.method}, dao::kv{"threshold", self.threshold}};
    }
};

struct Amr
{
    // boxes: 1 + the levels given boxes, unset; tagging: 1 when unset
    std::optional<int> max_nbr_levels{};
    // per dimension, or one for every dimension
    std::vector<int> smallest_patch_size{}, largest_patch_size{}, nesting_buffer{};
    int tag_buffer        = 1;
    Clustering clustering = Clustering::tile;
    int refinement_order  = 2; // field prolongation: linear, the only one
    core::OneOf<Refinement, RefinementBoxes, Tagging> refinement
        = core::OneOf<Refinement, RefinementBoxes, Tagging>::of<Refinement::boxes>();

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"max_nbr_levels", self.max_nbr_levels},
                          dao::kv{"smallest_patch_size", self.smallest_patch_size},
                          dao::kv{"largest_patch_size", self.largest_patch_size},
                          dao::kv{"nesting_buffer", self.nesting_buffer},
                          dao::kv{"tag_buffer", self.tag_buffer},
                          dao::kv{"clustering", self.clustering},
                          dao::kv{"refinement_order", self.refinement_order},
                          dao::kv{"refinement", self.refinement}};
    }

    // whether levels past 0 may exist
    MKN_KUL_FN_SIG_RET bool refines() const;
};

// amr for grid (resolved): max_nbr_levels set; smallest_patch_size per dimension (3 unless
//  given), largest_patch_size per dimension if given, nesting_buffer per dimension (1 unless
//  given) if levels past 0 may exist else empty; checked
Amr resolved(Amr amr, Grid const& grid, std::string const& where = "AMR");

} // namespace damn::input


namespace damn::input::detail
{

// per dimension: as is, or one value for every dimension
inline std::vector<int> per_dimension(std::vector<int> values, std::size_t const dim,
                                      std::string const& where, std::string const& name)
{
    if (values.size() == 1)
        values.assign(dim, values[0]);
    if (values.size() != dim)
        fail(where, name + " must be size " + std::to_string(dim));
    return values;
}

} // namespace damn::input::detail


namespace damn::input
{

inline bool Amr::refines() const
{
    if (refinement.mode == Refinement::boxes)
        return !refinement.get<Refinement::boxes>().levels.empty();
    return max_nbr_levels.value_or(1) > 1;
}

inline Amr resolved(Amr amr, Grid const& grid, std::string const& where)
{
    std::size_t const dim = grid.dimension();
    auto const& cells     = grid.cells;

    amr.smallest_patch_size = detail::per_dimension(
        amr.smallest_patch_size.empty() ? std::vector<int>{3} : amr.smallest_patch_size, dim, where,
        "smallest_patch_size");
    for (std::size_t i = 0; i < dim; ++i)
    {
        if (amr.smallest_patch_size[i] <= 2)
            detail::fail(where, "smallest_patch_size must be > 2");
        if (amr.smallest_patch_size[i] > cells[i])
            detail::fail(where, "smallest_patch_size must be at most the cells");
    }
    if (!amr.largest_patch_size.empty())
    {
        amr.largest_patch_size
            = detail::per_dimension(amr.largest_patch_size, dim, where, "largest_patch_size");
        for (std::size_t i = 0; i < dim; ++i)
        {
            if (amr.largest_patch_size[i] <= 0)
                detail::fail(where, "largest_patch_size must be > 0");
            if (amr.largest_patch_size[i] > cells[i])
                detail::fail(where, "largest_patch_size must be at most the cells");
            if (amr.largest_patch_size[i] < amr.smallest_patch_size[i])
                detail::fail(where, "largest_patch_size must be at least smallest_patch_size");
        }
    }

    if (amr.refinement.mode == Refinement::boxes)
    {
        auto const& levels = amr.refinement.get<Refinement::boxes>().levels;
        amr.max_nbr_levels = 1 + static_cast<int>(levels.size());
        for (auto const& boxes : levels)
            for (auto const& box : boxes)
                if (box.lower.size() != dim or box.upper.size() != dim)
                    detail::fail(where, "refinement boxes of " + std::to_string(dim) + " dims");
    }
    else
        amr.max_nbr_levels = amr.max_nbr_levels.value_or(1);
    if (*amr.max_nbr_levels < 1)
        detail::fail(where, "max_nbr_levels must be >= 1");

    if (!amr.refines())
        amr.nesting_buffer.clear(); // no effect without levels past 0
    else
    {
        amr.nesting_buffer = detail::per_dimension(amr.nesting_buffer.empty() ? std::vector<int>{1}
                                                                              : amr.nesting_buffer,
                                                   dim, where, "nesting_buffer");
        for (std::size_t i = 0; i < dim; ++i)
        {
            if (amr.nesting_buffer[i] < 1)
                detail::fail(where, "nesting_buffer must be >= 1 with refinement levels");
            if (2 * amr.nesting_buffer[i] > amr.smallest_patch_size[i])
                detail::fail(where, "nesting_buffer must be at most half smallest_patch_size");
            if (amr.nesting_buffer[i] > cells[i])
                detail::fail(where, "nesting_buffer must be at most the cells");
        }
    }
    if (amr.tag_buffer < 0)
        detail::fail(where, "tag_buffer must be >= 0");
    if (amr.refinement_order != 2)
        detail::fail(where, "refinement_order must be 2 (linear)");
    return amr;
}

} // namespace damn::input

#endif /* DAMN_INPUT_AMR_HPP */
