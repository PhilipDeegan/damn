#ifndef DAMN_INPUT_AMR_HPP
#define DAMN_INPUT_AMR_HPP

#include "damn/core/one_of.hpp"

#include "damn/input/grid.hpp"
#include "mkn/kul/dao.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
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

// a criterion's own value for a quantity, by name (the model's: reltol...)
struct TaggingParameter
{
    std::string name{};
    double value = 0;

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"name", self.name, dao::required},
                          dao::kv{"value", self.value, dao::required}};
    }
};

// a quantity tagged on, by name (the model's), its threshold and the criterion's parameters
struct TaggedQuantity
{
    std::string name{};
    double threshold = 0.1;
    std::vector<TaggingParameter> parameters{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"name", self.name, dao::required},
                          dao::kv{"threshold", self.threshold},
                          dao::kv{"parameters", self.parameters}};
    }
};

// what to refine found each regrid: the criterion by name (the models' taggers), the quantities
//  tagged on (none: the model's default one at threshold); tag_boxes, per level from 1 its boxes
//  (that level's cells) supplied for initialization instead of tags
struct Tagging
{
    std::string method = "default";
    double threshold   = 0.1;
    std::vector<TaggedQuantity> quantities{};
    std::vector<std::vector<BoxInput>> tag_boxes{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"method", self.method}, dao::kv{"threshold", self.threshold},
                          dao::kv{"quantities", self.quantities},
                          dao::kv{"tag_boxes", self.tag_boxes}};
    }
};

struct Amr
{
    // tagging: as given; boxes: 1 + the levels given boxes (resolved)
    int max_nbr_levels = 1;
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

// amr for grid (resolved): max_nbr_levels the boxes' if given boxes; smallest_patch_size per
// dimension (3 unless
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
    return max_nbr_levels > 1;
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
        if (cells[i] != 0 and amr.smallest_patch_size[i] > cells[i]) // 0: invariant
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
            if (cells[i] != 0 and amr.largest_patch_size[i] > cells[i])
                detail::fail(where, "largest_patch_size must be at most the cells");
            if (amr.largest_patch_size[i] < amr.smallest_patch_size[i])
                detail::fail(where, "largest_patch_size must be at least smallest_patch_size");
        }
    }

    auto const check_boxes = [&](auto const& levels, std::string const& what) {
        for (auto const& boxes : levels)
            for (auto const& box : boxes)
            {
                if (box.lower.size() != dim or box.upper.size() != dim)
                    detail::fail(where, what + " of " + std::to_string(dim) + " dims");
                for (std::size_t i = 0; i < dim; ++i)
                    if (box.lower[i] > box.upper[i])
                        detail::fail(where, what + ": lower above upper");
            }
    };
    if (amr.refinement.mode == Refinement::boxes)
    {
        auto const& levels = amr.refinement.get<Refinement::boxes>().levels;
        amr.max_nbr_levels = 1 + static_cast<int>(levels.size());
        check_boxes(levels, "refinement boxes");
    }
    if (amr.max_nbr_levels < 1)
        detail::fail(where, "max_nbr_levels must be >= 1");
    if (amr.refinement.mode == Refinement::tagging)
    {
        auto const& t = amr.refinement.get<Refinement::tagging>();
        if (!std::isfinite(t.threshold))
            detail::fail(where, "tagging threshold must be finite");
        for (auto const& q : t.quantities)
        {
            if (q.name.empty() or !std::isfinite(q.threshold))
                detail::fail(where, "a tagged quantity needs a name and a finite threshold");
            for (auto const& p : q.parameters)
                if (p.name.empty() or !std::isfinite(p.value))
                    detail::fail(where, "tagged quantity " + q.name
                                            + ": a parameter needs a name and a finite value");
        }
        if (static_cast<int>(t.tag_boxes.size()) >= amr.max_nbr_levels)
            detail::fail(where, "tag_boxes for more levels than max_nbr_levels - 1");
        check_boxes(t.tag_boxes, "tag_boxes");
    }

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
            if (amr.nesting_buffer[i] > amr.smallest_patch_size[i] / 2)
                detail::fail(where, "nesting_buffer must be at most half smallest_patch_size");
            if (cells[i] != 0 and amr.nesting_buffer[i] > cells[i])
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
