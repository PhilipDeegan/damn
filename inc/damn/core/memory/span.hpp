// damn's span helpers over mkn.kul's Span (mkn/kul/span.hpp)
#ifndef DAMN_CORE_MEMORY_SPAN_HPP
#define DAMN_CORE_MEMORY_SPAN_HPP


#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"

#include "mkn/kul/span.hpp"
#include "mkn/kul/std/vector.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>


namespace damn::core
{


template<typename T>
concept Spannable = requires(T t) {
    { t.size() };
    { t.data() };
    { t.begin() };
    { t.end() };
    { t[std::size_t{}] };
};



using default_span_size_t = unsigned long long int; // CUDA doesn't like std::size_t


template<typename Container_t>
auto make_span(Container_t& container)
{
    using value_type = std::remove_reference_t<decltype(*container.data())>;
    return mkn::kul::Span<value_type, default_span_size_t>{container.data(), container.size()};
}
template<typename Container_t>
auto make_span(Container_t& container, std::size_t const& size)
{
    using value_type = std::remove_reference_t<decltype(*container.data())>;
    return mkn::kul::Span<value_type, default_span_size_t>{container.data(), size};
}
template<typename Data>
auto make_span(Data* data, std::size_t const& size)
{
    return mkn::kul::Span<Data, default_span_size_t>{data, size};
}

template<typename Container_t>
auto make_const_span(Container_t const& container)
{
    return make_span(container);
}


template<typename T, std::size_t size>
auto flatten(std::vector<std::array<T, size>> const& data)
{
    assert(data.size() > 0);

    return mkn::kul::Span<T const, std::size_t>{data.data()->data(), data.size() * size};
}


template<typename T, std::size_t size>
auto flatten(std::vector<std::array<T, size>>& data)
{
    assert(data.size() > 0);

    return mkn::kul::Span<T, std::size_t>{data.data()->data(), data.size() * size};
}


template<typename V, typename T, typename SIZE = default_span_size_t>
struct ViewSpan // represent vector of T as Span of V
{
    auto constexpr static real_size = sizeof(T);
    using value_type                = std::decay_t<V>;

    ViewSpan(V* ptr_ = nullptr, SIZE s_ = 0)
        : ptr{ptr_}
        , s{s_}
    {
    }

    ViewSpan(ViewSpan&&)                 = default;
    ViewSpan(ViewSpan const&)            = default;
    ViewSpan& operator=(ViewSpan&&)      = default;
    ViewSpan& operator=(ViewSpan const&) = default;

    // V and T related by inheritance (e.g. a tile and its view base) cast properly, else hax
    template<typename P>
    auto static as(auto&& ptr) DAMN_ALL
    {
        if constexpr (requires { static_cast<P>(ptr); })
            return static_cast<P>(ptr);
        else
            return reinterpret_cast<P>(ptr);
    }

    auto hax(std::size_t const i) DAMN_ALL { return as<V*>(as<T*>(ptr) + i); }
    auto hax(std::size_t const i) const DAMN_ALL
    {
        return as<V const*>(as<T const*>(ptr) + i);
    }

    // elements that are pointers to a derived T are read as T, then converted, not read as V
    static constexpr bool upcast_ptr
        = std::is_pointer_v<V> and std::is_pointer_v<T>
          and std::is_base_of_v<std::remove_pointer_t<V>, std::remove_pointer_t<T>>;

    MKN_KUL_FN_SIG_RET decltype(auto) operator[](SIZE const i) DAMN_ALL
    {
        if constexpr (upcast_ptr)
            return static_cast<V>(as<T*>(ptr)[i]);
        else
            return *hax(i);
    }
    MKN_KUL_FN_SIG_RET decltype(auto) operator[](SIZE const i) const DAMN_ALL
    {
        if constexpr (upcast_ptr)
            return static_cast<V>(as<T const*>(ptr)[i]);
        else
            return *hax(i);
    }
    MKN_KUL_FN_SIG_RET auto data() const DAMN_ALL { return ptr; }
    MKN_KUL_FN_SIG_RET auto data() DAMN_ALL { return ptr; }
    MKN_KUL_FN_SIG_RET SIZE const& size() const DAMN_ALL { return s; }

    // host only: on the GPU use operator[]
    MKN_KUL_FN_SIG_RET auto begin() DAMN_HST { return as<T*>(ptr); }
    MKN_KUL_FN_SIG_RET auto begin() const DAMN_HST { return as<T const*>(ptr); }
    MKN_KUL_FN_SIG_RET auto end() DAMN_HST { return as<T*>(ptr) + s; }
    MKN_KUL_FN_SIG_RET auto end() const DAMN_HST { return as<T const*>(ptr) + s; }

    V* ptr = nullptr;
    SIZE s = 0;
};

} // namespace damn::core

#endif // DAMN_CORE_MEMORY_SPAN_HPP
