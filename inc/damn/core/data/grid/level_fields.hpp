#ifndef DAMN_CORE_DATA_GRID_LEVEL_FIELDS_HPP
#define DAMN_CORE_DATA_GRID_LEVEL_FIELDS_HPP

// a level's fields as one: the contiguous buffers of the quantities chosen on every patch, an
//  operation on all of them at once. Unified memory: one kernel over the concatenated buffers
//  (a batch of buffers a launch, their prefix offsets passed by value: no padding, no host access
//  to the values, no allocation); host memory: per buffer.

#include "damn/core/data/grid/field_tiles.hpp"
#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/exec/fan_out.hpp"
#include "damn/core/exec/kernels.hpp"
#include "damn/core/memory/allocators.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <deque>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace damn::core
{

template<auto alloc_mode, typename T = double>
class LevelFields
{
public:
    struct Buffer
    {
        T* data;
        std::size_t size;
    };

    // a field's buffers: its data() the values (std::array of fields has one too, the fields)
    template<typename Field>
    static constexpr bool is_field = TiledField<Field> or requires(Field& f) {
        requires std::is_arithmetic_v<std::remove_cvref_t<decltype(*f.data())>>;
    };

    void add(auto& field)
        requires is_field<decltype(field)>
    {
        for_each_buffer(field, [&](T* const data, std::size_t const size) {
            if (size == 0)
                return;
            buffers_.push_back({data, size});
        });
    }
    // a tensor field's, component by component
    void add(auto& tensor_field)
        requires(!is_field<decltype(tensor_field)>)
    {
        for (auto& component : tensor_field)
            add(component);
    }

    void clear() { buffers_.clear(); }

    // ops in order on the values at each index of views, each op(values...) given every view's
    //  (T&): the views of the same buffers' shapes (the same quantities, or as many buffers of the
    //  same sizes, of the same patches). Unified memory: a launch per batch of buffers
    template<typename... Views>
    static void for_each_value(std::tuple<Views&...> const& views, auto const... ops)
    {
        static constexpr std::size_t K = sizeof...(Views);
        InOrder<std::remove_cvref_t<decltype(ops)>...> const op{ops...};
        auto const& first = std::get<0>(views);
        std::apply([&](auto const&... v) { first.check_shapes_(v...); }, views);
        auto const& buffers = first.buffers_;
        if constexpr (alloc_mode == damn::AllocatorMode::GPU_UNIFIED)
        {
            static constexpr std::size_t batch_size = Batch<K>::size;
            for (std::size_t b0 = 0; b0 < buffers.size(); b0 += batch_size)
            {
                Batch<K> batch;
                batch.n = (std::min)(batch_size, buffers.size() - b0);
                for (std::size_t b = 0; b < batch.n; ++b)
                {
                    batch.offsets[b + 1] = batch.offsets[b] + buffers[b0 + b].size;
                    [&]<std::size_t... k>(std::index_sequence<k...>) {
                        ((batch.data[k][b] = std::get<k>(views).buffers_[b0 + b].data), ...);
                    }(std::make_index_sequence<K>{});
                }
                damn::kernel::launch(batch.offsets[batch.n], [=] DAMN_ALL() {
                    auto const i = damn::kernel::idx();
                    auto const b = batch.buffer_of(i);
                    auto const j = i - batch.offsets[b];
                    [&]<std::size_t... k>(std::index_sequence<k...>) {
                        op(batch.data[k][b][j]...);
                    }(std::make_index_sequence<K>{});
                });
            }
        }
        else
        {
            // runs of a buffer's values as damn::core::fan_out's tasks: value by value, no
            //  value read by another's op
            static constexpr std::size_t run = std::size_t{1} << 14;
            // a list per depth: an op running a nested for_each_value on this thread keeps its own
            thread_local std::deque<std::vector<std::array<std::size_t, 3>>> runs_by_depth;
            thread_local std::size_t depth = 0;
            if (runs_by_depth.size() == depth)
                runs_by_depth.emplace_back();
            auto& runs = runs_by_depth[depth]; // buffer, begin, end
            struct Deeper
            {
                Deeper() { ++depth; }
                ~Deeper() { --depth; }
            } const deeper;
            runs.clear();
            for (std::size_t b = 0; b < buffers.size(); ++b)
                for (std::size_t j = 0; j < buffers[b].size; j += run)
                    runs.push_back({b, j, (std::min)(buffers[b].size, j + run)});
            auto const& all = runs; // the tasks see this thread's runs, not their own
            damn::core::fan_out(all.size(), [&](std::size_t const r) {
                auto const [b, begin, end] = all[r];
                for (std::size_t j = begin; j < end; ++j)
                    [&]<std::size_t... k>(std::index_sequence<k...>) {
                        op(std::get<k>(views).buffers_[b].data[j]...);
                    }(std::make_index_sequence<K>{});
            });
        }
    }

    LevelFields& zero()
    {
        for_each_value(std::tie(*this), [] DAMN_ALL(T & value) { value = T{0}; });
        return *this;
    }
    // this = average(a, b), value by value ((a + b) * .5, as core::average)
    LevelFields& average(LevelFields const& a, LevelFields const& b)
    {
        for_each_value(std::tie(*this, a, b),
                       [] DAMN_ALL(T & out, T const x, T const y) { out = (x + y) * .5; });
        return *this;
    }
    // this's values = op(inputs' values...), value by value (op(out, in...) assigns out)
    LevelFields& transform(auto const op, auto const&... inputs)
    {
        for_each_value(std::tie(*this, inputs...), op);
        return *this;
    }

private:
    // ops as one: each in order, on the same values
    template<typename... Ops>
    struct InOrder
    {
        void operator()(auto&...) const DAMN_ALL {}
    };
    template<typename Op, typename... Rest>
    struct InOrder<Op, Rest...>
    {
        InOrder(Op const o, Rest const... rest)
            : op{o}
            , rest{rest...}
        {
        }

        void operator()(auto&... values) const DAMN_ALL
        {
            op(values...);
            rest(values...);
        }

        Op op;
        InOrder<Rest...> rest;
    };

    // a batch of buffers as one range of values: their prefix offsets (offsets[k]: buffer k's
    //  first value in the range, offsets[n]: the total), K views' data side by side (data[k][b]),
    //  passed by value to the kernel: ~3 KB of kernel parameters
    template<std::size_t K>
    struct Batch
    {
        static constexpr std::size_t size = 384 / (K + 1);

        std::array<std::array<T*, size>, K> data{};
        std::array<std::size_t, size + 1> offsets{};
        std::size_t n = 0;

        // the buffer holding value i of the range: the last offset <= i
        std::size_t buffer_of(std::size_t const i) const DAMN_ALL
        {
            std::size_t lo = 0, hi = n; // offsets[lo] <= i < offsets[hi]
            while (hi - lo > 1)
                if (auto const mid = (lo + hi) / 2; offsets[mid] <= i)
                    lo = mid;
                else
                    hi = mid;
            return lo;
        }
    };

    void check_shapes_(auto const&... others) const
    {
        auto const same = [&](LevelFields const& o) {
            if (o.buffers_.size() != buffers_.size())
                return false;
            for (std::size_t b = 0; b < buffers_.size(); ++b)
                if (o.buffers_[b].size != buffers_[b].size)
                    return false;
            return true;
        };
        if (!(same(others) and ...))
            throw std::runtime_error("LevelFields: views of different shapes");
    }

    std::vector<Buffer> buffers_;
};

template<auto alloc_mode, typename T = double>
MKN_KUL_FN_SIG_RET auto level_of(auto&& level, auto&& quantities)
{
    LevelFields<alloc_mode, T> fields;
    level.per_patch([&](auto& patch) { quantities(patch, fields); });
    return fields;
}

// get(x) of every x visit(fn) calls fn with (a level's patches, their Ions, ...)
template<auto alloc_mode, typename T = double>
MKN_KUL_FN_SIG_RET auto fields_of(auto const& visit, auto const& get)
{
    LevelFields<alloc_mode, T> fields;
    visit([&](auto& x) { fields.add(get(x)); });
    return fields;
}

// a vector field's components each as its own view: get(x)[0], [1], [2]
template<auto alloc_mode, typename T = double>
MKN_KUL_FN_SIG_RET auto components_of(auto const& visit, auto const& get)
{
    auto const component = [&](std::size_t const c) {
        return fields_of<alloc_mode, T>(visit, [&](auto& x) -> auto& { return get(x)[c]; });
    };
    return std::array{component(0), component(1), component(2)};
}

// dst, src: the same fields in the same order: one launch per batch of buffers on unified memory,
//  no host loop over it
template<auto alloc_mode, typename T = double>
void level_copy(auto&& level, auto&& dst, auto&& src)
{
    level_of<alloc_mode, T>(level, dst)
        .transform([] DAMN_ALL(T & d, T const s) { d = s; }, level_of<alloc_mode, T>(level, src));
}

} // namespace damn::core

#endif /* DAMN_CORE_DATA_GRID_LEVEL_FIELDS_HPP */
