#ifndef DAMN_CORE_EXEC_WORK_GRAPH_WEIGHTS_HPP
#define DAMN_CORE_EXEC_WORK_GRAPH_WEIGHTS_HPP

// a work graph's weights over boxes in groups sharing storage (a patch's tiles over its fields),
//  as damn::core::WorkGraph::build takes them: a NestedSpanSet, the groups its level 0, a box a
//  leaf

#include "mkn/kul/span.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

namespace damn::core
{
class GroupedWeights
{
public:
    // fanout[g]: group g's boxes, consecutive; weights(b): box b's weights, a cell each. The layout
    //  kept while the grouping and the boxes' sizes are (between regrids), the weights copied
    mkn::kul::NestedSpanSet<double const, 2> operator()(std::vector<std::size_t> const& fanout,
                                                        std::size_t boxes, auto const& weights);

private:
    std::vector<std::size_t> fanout_, leaves_, leaves_now_;
    std::shared_ptr<mkn::kul::NestedSpanLayout<2> const> layout_;
    std::vector<double> nested_;
};


mkn::kul::NestedSpanSet<double const, 2>
GroupedWeights::operator()(std::vector<std::size_t> const& fanout, std::size_t const boxes,
                           auto const& weights)
{
    leaves_now_.resize(boxes);
    for (std::size_t b = 0; b < boxes; ++b)
        leaves_now_[b] = std::size(weights(b));
    if (!layout_ or fanout != fanout_ or leaves_now_ != leaves_)
    {
        auto layout = std::make_shared<mkn::kul::NestedSpanLayout<2> const>(
            std::array<std::vector<std::size_t>, 1>{fanout}, leaves_now_);
        fanout_ = fanout, leaves_ = leaves_now_;
        layout_ = std::move(layout);
    }
    nested_.resize(layout_->size());
    for (std::size_t b = 0; b < boxes; ++b)
        std::ranges::copy(weights(b), nested_.begin() + layout_->offset(1, b));
    return {nested_.data(), layout_};
}

} // namespace damn::core

#endif // DAMN_CORE_EXEC_WORK_GRAPH_WEIGHTS_HPP
