#ifndef DAMN_AMR_LEVEL_FIELD_HPP
#define DAMN_AMR_LEVEL_FIELD_HPP

// a field's values over a level, every rank's: boxes are what moves (a patch's domain box and its
//  values in C order), points are derived from them where needed: doc/amr/level_field.md

#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/box_spans.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/def.hpp"
#include "damn/comm/gather.hpp"
#include "damn/comm/reduce.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace damn::amr
{
// disjoint boxes covering the level's points once, each box's values in C order, box after box;
//  per direction whether the field is dual there (a point at (index + 1/2) cells)
template<std::size_t dim>
struct LevelField
{
    std::vector<damn::core::Box<int, dim>> boxes;
    std::vector<double> values;
    std::array<bool, dim> dual{};
};

// a level's patches added one by one, gathered over the ranks, then made disjoint: where patches
//  share points (primal borders), the first one added (rank by rank) keeps them
template<std::size_t dim>
class LevelFieldBuilder
{
public:
    using Box_t = damn::core::Box<int, dim>;

    // a patch's box and its values: value_at(point) for each, in C order
    void add(Box_t const& box, auto&& value_at);
    void dual(std::size_t const d, bool const is) { dual_[d] |= is; }
    // every rank's boxes and values on every rank (collective)
    void gather(damn::comm::Comm const& comm = damn::comm::world());
    LevelField<dim> build() const;

private:
    std::vector<Box_t> boxes_;
    std::vector<double> values_; // each box's, C order
    std::array<int, dim> dual_{};
};



template<std::size_t dim>
void LevelFieldBuilder<dim>::add(Box_t const& box, auto&& value_at)
{
    auto const before = values_.size();
    try
    {
        damn::core::for_each_point(box, [&](auto const& p) { values_.push_back(value_at(p)); });
        boxes_.push_back(box);
    }
    catch (...) // the builder as it was: no box without all its values
    {
        values_.resize(before);
        throw;
    }
}

template<std::size_t dim>
void LevelFieldBuilder<dim>::gather(damn::comm::Comm const& comm)
{
    if (comm.size() == 1)
        return;
    damn::comm::all_reduce(std::span{dual_}, damn::comm::Op::max, comm);
    auto boxes  = damn::comm::all_gather_flat(std::span<Box_t const>{boxes_}, comm);
    auto values = damn::comm::all_gather_flat(std::span<double const>{values_}, comm);
    boxes_      = std::move(boxes);
    values_     = std::move(values);
}

template<std::size_t dim>
LevelField<dim> LevelFieldBuilder<dim>::build() const
{
    LevelField<dim> out;
    for (std::size_t d = 0; d < dim; ++d)
        out.dual[d] = dual_[d] != 0;
    std::size_t first = 0; // box i's first value
    for (std::size_t i = 0; i < boxes_.size(); ++i)
    {
        auto const& box = boxes_[i];
        std::vector<Box_t> pieces{box}; // what the boxes before it leave of it
        for (std::size_t j = 0; j < i; ++j)
        {
            if (!(box * boxes_[j])) // disjoint, most pairs: no pieces made
                continue;
            std::vector<Box_t> left;
            for (auto const& piece : pieces)
                for (auto const& rest : piece.remove(boxes_[j]))
                    left.push_back(rest);
            pieces = std::move(left);
        }
        auto const shape = box.shape();
        for (auto const& piece : pieces)
        {
            out.boxes.push_back(piece);
            damn::core::for_each_point(piece, [&](auto const& p) {
                std::size_t at = 0; // p's place in box, C order
                for (std::size_t d = 0; d < dim; ++d)
                    at = at * static_cast<std::size_t>(shape[d])
                         + static_cast<std::size_t>(p[d] - box.lower[d]);
                out.values.push_back(values_[first + at]);
            });
        }
        first += box.size();
    }
    return out;
}

} // namespace damn::amr

#endif // DAMN_AMR_LEVEL_FIELD_HPP
