#ifndef DAMN_CORE_GEOMETRY_BOX_HPP
#define DAMN_CORE_GEOMETRY_BOX_HPP

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/logger.hpp"
#include "damn/core/memory/span.hpp"

#include "mkn/kul/for.hpp"
#include "mkn/kul/limits.hpp"
#include "mkn/kul/math.hpp"
#include "mkn/kul/std/array.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>


namespace damn::core
{
namespace
{
    template<std::size_t dim, typename Point>
    void constexpr verify(Point const& lower, Point const& upper)
    {
        for (std::uint16_t i = 0; i < dim; ++i)
            if (lower[i] > upper[i])
            {
                DAMN_LOG_LINE_STR("Invalid box " + std::to_string(lower) + "-"
                                  + std::to_string(upper));
                std::abort();
            }
    }
} // namespace

template<typename Type, std::size_t dim>
struct BoxPieces;

template<typename Type, std::size_t dim>
struct Box
{
    using value_type                = Type;
    static constexpr auto dimension = dim;

    using Point_t = Point<Type, dim>;


    Point_t lower{mkn::kul::ConstArray<Type, dim>()};
    Point_t upper{mkn::kul::ConstArray<Type, dim>()};


    Box()                      = default;
    Box(Box const&)            = default;
    Box(Box&&)                 = default;
    Box& operator=(Box const&) = default;
    Box& operator=(Box&&)      = default;


    constexpr Box(std::array<Type, dim> const& _lower, std::array<Type, dim> const& _upper)
        : lower{_lower}
        , upper{_upper}
    {
        DAMN_DEBUG_DO(verify<dim>(lower, upper));
    }

    template<typename T>
    Box(Point<T, dim> const& _lower, Point<T, dim> const& _upper)
        : lower{_lower}
        , upper{_upper}
    {
        DAMN_DEBUG_DO(verify<dim>(lower, upper));
    }

    template<typename T2>
    MKN_KUL_FN_SIG_RET bool operator==(Box<T2, dim> const& box) const
    {
        return box.lower == lower && box.upper == upper;
    }
    MKN_KUL_FN_SIG_RET bool operator!=(Box const& other) const { return !(*this == other); }

    MKN_KUL_FN_SIG_RET auto operator*(Box const& other) const
    {
        Box intersection{other};
        for (auto idim = 0u; idim < dim; ++idim)
        {
            intersection.lower[idim] = mkn::kul::max_of(lower[idim], other.lower[idim]);
            intersection.upper[idim] = mkn::kul::min_of(upper[idim], other.upper[idim]);
            if (intersection.lower[idim] > intersection.upper[idim])
                return std::optional<Box>{std::nullopt};
        }
        return std::optional<Box>{intersection};
    }


    MKN_KUL_FN_SIG_RET auto
    unsafe_intersection(Box const& other) const DAMN_ALL // no optional on gpu
    {
        Box intersection{other};
        for (auto idim = 0u; idim < dim; ++idim)
        {
            intersection.lower[idim] = mkn::kul::max_of(lower[idim], other.lower[idim]);
            intersection.upper[idim] = mkn::kul::min_of(upper[idim], other.upper[idim]);
            assert(intersection.lower[idim] < intersection.upper[idim]);
        }
        return intersection;
    }


    template<typename Modifier>
    constexpr auto& grow(Modifier const& size) DAMN_ALL
    {
        lower -= size;
        upper += size;
        return *this;
    }

    template<typename Modifier>
    auto& shrink(Modifier const& size) DAMN_ALL
    {
        lower += size;
        upper -= size;
        return *this;
    }


    MKN_KUL_FN_SIG_RET constexpr auto shape() const DAMN_ALL { return upper - lower + 1; }
    MKN_KUL_FN_SIG_RET std::size_t size() const DAMN_ALL
    {
        return mkn::kul::math::product(shape());
    }



    MKN_KUL_FN_SIG_RET constexpr static std::size_t nbrRemainBoxes()
    {
        if constexpr (dim == 1)
        {
            return 2;
        }
        else if constexpr (dim == 2)
        {
            return 4;
        }
        else
            return 6;
    }


    // this less that: at most 2 * dim disjoint boxes, on the stack, in a fixed order (per
    //  direction the slab below that, then above it, the rest narrowed to it along that
    //  direction): every rank and run agrees on it
    BoxPieces<Type, dim> remove(Box const& that) const DAMN_ALL;
    Box merge(Box const& that) const;
    Box remove_edge(Box const& that) const;
};


template<typename T, std::size_t s>
Box(Point<T, s> lower, Point<T, s> upper) -> Box<T, s>;


// a box less another (Box::remove): at most 2 * dim boxes, nothing allocated
template<typename Type, std::size_t dim>
struct BoxPieces
{
    std::array<Box<Type, dim>, 2 * dim> boxes{};
    std::size_t n = 0;

    void push_back(Box<Type, dim> const& box) DAMN_ALL { boxes[n++] = box; }
    MKN_KUL_FN_SIG_RET std::size_t size() const DAMN_ALL { return n; }
    MKN_KUL_FN_SIG_RET bool empty() const DAMN_ALL { return n == 0; }
    MKN_KUL_FN_SIG_RET auto* data() const DAMN_ALL { return boxes.data(); }
    MKN_KUL_FN_SIG_RET auto* begin() const DAMN_ALL { return boxes.data(); }
    MKN_KUL_FN_SIG_RET auto* end() const DAMN_ALL { return boxes.data() + n; }
    MKN_KUL_FN_SIG_RET auto& operator[](std::size_t const i) const DAMN_ALL { return boxes[i]; }
};



template<template<typename, std::size_t> typename Point, typename Type, std::size_t dim>
MKN_KUL_FN_SIG_RET bool isIn(Point<Type, dim> const& point, Box<Type, dim> const& box) DAMN_ALL
{
    for (std::size_t iDim = 0; iDim < dim; ++iDim)
        if (point[iDim] < box.lower[iDim] || point[iDim] > box.upper[iDim])
            return false;
    return true;
}


// point in any of boxes
template<Spannable Boxes>
MKN_KUL_FN_SIG_RET bool DAMN_ALL isIn(auto const& point, Boxes const& boxes)
{
    for (auto const& box : boxes)
        if (isIn(point, box))
            return true;
    return false;
}



template<typename Type, std::size_t dim, typename OType>
constexpr Box<Type, dim> grow(Box<Type, dim> const& box, std::array<Type, dim> const& by) DAMN_ALL
{
    auto copy{box};
    copy.grow(by);
    return copy;
}


template<typename Type, std::size_t dim, typename OType>
constexpr Box<Type, dim> grow(Box<Type, dim> const& box, OType const& size) DAMN_ALL
{
    auto copy{box};
    copy.grow(size);
    return copy;
}

template<typename Type, std::size_t dim, typename T2>
MKN_KUL_FN_SIG_RET Box<Type, dim> shrink(Box<Type, dim> const& box, T2 const& size) DAMN_ALL
{
    auto copy{box};
    copy.shrink(size);
    return copy;
}


template<typename Type, std::size_t dim, typename Shifter>
MKN_KUL_FN_SIG_RET Box<Type, dim> shift(Box<Type, dim> const& box, Shifter const& offset)
{
    auto copy{box};
    copy.lower += offset;
    copy.upper += offset;
    return copy;
}



template<std::uint8_t idx, typename Type, std::size_t dim>
MKN_KUL_FN_SIG_RET Box<Type, dim> shift_idx(Box<Type, dim> const& box, Type const& offset)
{
    auto copy{box};
    copy.lower[idx] += offset;
    copy.upper[idx] += offset;
    return copy;
}

// boxes ordered by their lower corner, then their upper one, direction by direction: a
//  translation invariant order (shifting both boxes alike keeps it)
template<typename Type, std::size_t dim>
MKN_KUL_FN_SIG_RET bool lexicographic_less(Box<Type, dim> const& a, Box<Type, dim> const& b)
{
    for (std::size_t i = 0; i < dim; ++i)
        if (a.lower[i] != b.lower[i])
            return a.lower[i] < b.lower[i];
    for (std::size_t i = 0; i < dim; ++i)
        if (a.upper[i] != b.upper[i])
            return a.upper[i] < b.upper[i];
    return false;
}


template<typename Type, std::size_t dim>
auto& operator<<(std::ostream& os, Box<Type, dim> const& box)
{
    os << "Box<Type," << dim << "> : ( ";
    for (auto& c : box.lower)
        os << c << " ";
    os << ")-->( ";
    for (auto& c : box.upper)
        os << c << " ";
    os << ")";
    return os;
}



template<typename Type, std::size_t dim>
BoxPieces<Type, dim> Box<Type, dim>::remove(Box const& that) const DAMN_ALL
{
    BoxPieces<Type, dim> out;
    auto box = *this;
    for (std::size_t d = 0; d < dim; ++d)
        if (that.upper[d] < box.lower[d] or that.lower[d] > box.upper[d])
        {
            out.push_back(box); // no overlap
            return out;
        }
    for (std::size_t d = 0; d < dim; ++d)
    {
        if (box.lower[d] < that.lower[d])
        {
            auto below     = box;
            below.upper[d] = that.lower[d] - 1;
            out.push_back(below);
            box.lower[d] = that.lower[d];
        }
        if (box.upper[d] > that.upper[d])
        {
            auto above     = box;
            above.lower[d] = that.upper[d] + 1;
            out.push_back(above);
            box.upper[d] = that.upper[d];
        }
    }
    return out;
}


template<typename Type, std::size_t dim>
Box<Type, dim> Box<Type, dim>::merge(Box<Type, dim> const& to_merge) const
{
    Box<Type, dim> merged{*this};
    for (std::size_t i = 0; i < dim; ++i)
    {
        merged.lower[i] = mkn::kul::min_of(merged.lower[i], to_merge.lower[i]);
        merged.upper[i] = mkn::kul::max_of(merged.upper[i], to_merge.upper[i]);
    }
    return merged;
}

template<typename Type, std::size_t dim>
Box<Type, dim> Box<Type, dim>::remove_edge(Box<Type, dim> const& to_remove) const
{
    auto const remaining = this->remove(to_remove);

    if (remaining.size() == 0)
        return *this;
    if (remaining.size() == 1)
        return remaining[0];

    Box<Type, dim> leftover{mkn::kul::ConstArray<Type, dim>(mkn::kul::max_v<Type>),
                            mkn::kul::ConstArray<Type, dim>(mkn::kul::min_v<Type>)};

    for (auto const& rem : remaining)
        leftover = leftover.merge(rem);

    return leftover;
}

template<typename Boxes>
bool any_overlaps(Boxes const& boxes)
{
    for (std::size_t i = 0; i < boxes.size() - 1; ++i)
        for (std::size_t j = i + 1; j < boxes.size(); ++j)
            if (auto overlap = boxes[i] * boxes[j])
                return true;
    return false;
}

template<typename Boxes>
bool any_overlaps(Boxes const& boxes, typename Boxes::value_type const& box)
{
    for (std::size_t i = 0; i < boxes.size(); ++i)
        if (auto overlap = boxes[i] * box)
            return true;
    return false;
}


template<typename BoxHavers, typename Accessor>
bool any_overlaps_in(BoxHavers const& havers, Accessor&& fn)
{
    if (havers.size())
        for (std::size_t i = 0; i < havers.size() - 1; ++i)
            for (std::size_t j = i + 1; j < havers.size(); ++j)
                if (auto overlap = fn(havers[i]) * fn(havers[j]))
                    return true;
    return false;
}




template<typename Boxes, typename Box>
bool all_overlaps(Boxes const& boxes, Box const& box)
{
    std::uint32_t overlaps = 0;
    for (std::size_t i = 0; i < boxes.size(); ++i)
        if (auto overlap = boxes[i] * box)
            ++overlaps;
    return overlaps == boxes.size();
}

template<typename Boxes>
Boxes distinct_overlaps(Boxes& boxes)
{
    for (std::size_t i = 0; i < boxes.size() - 1; ++i)
    {
        auto const& a = boxes[i];

        for (std::size_t j = i + 1; j < boxes.size(); ++j)
        {
            auto const& b = boxes[j];

            if (auto overlap = a * b)
            {
                auto remaining0 = a.remove(b);
                auto remaining1 = b.remove(a);

                boxes.insert(boxes.end(), remaining0.begin(), remaining0.end());
                boxes.insert(boxes.end(), remaining1.begin(), remaining1.end());

                boxes[i] = *overlap;
                boxes.erase(boxes.begin() + j);

                return distinct_overlaps(boxes); // dragons
            }
        }
    }

    return boxes;
}

template<typename Boxes, typename Box>
auto distinct_overlaps(Boxes const& boxes, Box const& box)
{
    Boxes overlaps;

    for (std::size_t i = 0; i < boxes.size(); ++i)
        if (auto overlap = boxes[i] * box)
            overlaps.emplace_back(*overlap);

    return distinct_overlaps(overlaps);
}


template<template<typename, std::size_t> typename Point_t, typename Type, std::size_t dim>
auto box_from_zero_to_upper(Point_t<Type, dim> const& upper)
{
    return core::Box<std::uint32_t, dim>{
        core::Point<std::uint32_t, dim>{mkn::kul::ConstArray<std::uint32_t, dim>()},
        core::Point<std::uint32_t, dim>{upper}};
}

template<template<typename, std::size_t> typename Point_t, typename Type, std::size_t dim>
auto box_from_zero_to_upper_minus_one(Point_t<Type, dim> const& upper) DAMN_ALL
{
    return core::Box<std::uint32_t, dim>{
        core::Point<std::uint32_t, dim>{mkn::kul::ConstArray<std::uint32_t, dim>()},
        core::Point<std::uint32_t, dim>{
            mkn::kul::generate_from([](auto& u) { return u - 1; }, upper)}};
}

template<std::size_t dim>
MKN_KUL_FN_SIG_RET auto as_unsigned(Box<int, dim> const& box) DAMN_ALL
{
    return Box<std::uint32_t, dim>{box.lower.as_unsigned(), box.upper.as_unsigned()};
}

template<template<typename, std::size_t> typename Point_t, typename Type, std::size_t dim>
MKN_KUL_FN_SIG_RET auto asBox(Point_t<Type, dim> const& point) DAMN_ALL
{
    return Box<Type, dim>{point, point};
}


// rounds towards -inf, so cell -1 coarsens to -1 for ratio 2, not 0
MKN_KUL_FN_SIG_RET constexpr int floor_div(int const a, int const b) DAMN_ALL
{
    return a / b - ((a % b != 0) and ((a < 0) != (b < 0)));
}

// per element
template<std::size_t dim>
MKN_KUL_FN_SIG_RET constexpr Point<int, dim> floor_div(Point<int, dim> p, int const b) DAMN_ALL
{
    for (std::size_t i = 0; i < dim; ++i)
        p[i] = floor_div(p[i], b);
    return p;
}

// cells of box, in the index space ratio times finer
template<std::size_t dim>
MKN_KUL_FN_SIG_RET Box<int, dim> refine(Box<int, dim> const& box, int const ratio) DAMN_ALL
{
    return Box<int, dim>{box.lower * ratio, (box.upper + 1) * ratio - 1};
}

// smallest box of the index space ratio times coarser covering box
template<std::size_t dim>
MKN_KUL_FN_SIG_RET Box<int, dim> coarsen(Box<int, dim> const& box, int const ratio) DAMN_ALL
{
    return Box<int, dim>{floor_div(box.lower, ratio), floor_div(box.upper, ratio)};
}

// fn(piece) per piece of box outside every cut (proj(cut) a box): box less each cut it overlaps
//  in turn (Box::remove), depth first, so the pieces come in the order removing the cuts one
//  after another gives; nothing allocated unless a piece goes through more than
//  detail::RemainingFrames::on_stack cuts (frames past those on the heap, the stack's use bounded).
//  cuts indexed (cuts[i]); fn returning false stops it: false then
template<typename Type, std::size_t dim, typename Proj = std::identity>
bool for_each_remaining(Box<Type, dim> const& box, auto const& cuts, auto&& fn, Proj proj = {});


} // namespace damn::core


namespace damn::core::detail
{
// for_each_remaining's walk: a piece's pieces against a cut, the next to visit, the cut after it
template<typename Type, std::size_t dim>
struct RemainingFrame
{
    BoxPieces<Type, dim> pieces;
    std::size_t next = 0, cut = 0;
};

// the walk's frames, the first on the stack and deeper ones on the heap: stack use bounded
//  however many cuts a piece goes through, nothing allocated for the first
template<typename Type, std::size_t dim>
class RemainingFrames
{
public:
    static constexpr std::size_t on_stack = 16;

    using Frame_t = RemainingFrame<Type, dim>;

    void push(Frame_t const& frame)
    {
        if (n < on_stack)
            near_[n] = frame;
        else if (n - on_stack < far_.size())
            far_[n - on_stack] = frame;
        else
            far_.push_back(frame);
        ++n;
    }
    void pop() { --n; }
    MKN_KUL_FN_SIG_RET bool empty() const { return n == 0; }
    MKN_KUL_FN_SIG_RET Frame_t& top()
    {
        return n <= on_stack ? near_[n - 1] : far_[n - 1 - on_stack];
    }

private:
    std::array<Frame_t, on_stack> near_{};
    std::vector<Frame_t> far_;
    std::size_t n = 0;
};
} // namespace damn::core::detail


namespace damn::core
{
template<typename Type, std::size_t dim, typename Proj>
bool for_each_remaining(Box<Type, dim> const& box, auto const& cuts, auto&& fn, Proj proj)
{
    detail::RemainingFrames<Type, dim> frames;
    // b from cut i on: its pieces against the first cut it overlaps a frame, else b visited
    auto const step = [&](Box<Type, dim> const& b, std::size_t i) -> bool {
        for (; i < std::size(cuts); ++i)
            if (Box<Type, dim> const cut = proj(cuts[i]); b * cut)
            {
                frames.push({b.remove(cut), 0, i + 1});
                return true;
            }
        if constexpr (std::is_void_v<decltype(fn(b))>)
        {
            fn(b);
            return true;
        }
        else
            return fn(b);
    };
    if (!step(box, 0))
        return false;
    while (!frames.empty())
    {
        auto& frame = frames.top();
        if (frame.next == frame.pieces.size())
        {
            frames.pop();
            continue;
        }
        auto const piece = frame.pieces[frame.next++];
        if (!step(piece, frame.cut)) // after frame's last use: a push may move it
            return false;
    }
    return true;
}
} // namespace damn::core


#endif
