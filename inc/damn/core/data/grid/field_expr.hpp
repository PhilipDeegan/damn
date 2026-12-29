#ifndef DAMN_CORE_DATA_GRID_FIELD_EXPR_HPP
#define DAMN_CORE_DATA_GRID_FIELD_EXPR_HPP

// lazy pointwise field expressions: B - dt * curl(E) builds a small tree of views, evaluated
// once per point by assign(dst, box, expr); nothing is materialised. Stencils (Partial, curl,
// ...) are leaves that read shifted points; everything else is pointwise. An expression is plain
// views and scalars, so it is trivially copyable to the device.

#include "damn/core/data/grid/eval_on_box.hpp"
#include "damn/core/data/ndarray/ndarray_view.hpp"
#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/geometry/box_spans.hpp"
#include "damn/core/geometry/point.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/for.hpp"

#include <cstddef>
#include <type_traits>

namespace damn::core
{
template<typename T>
concept Expr = requires { typename std::remove_cvref_t<T>::expr_tag; };

template<typename T>
concept ExprOperand = Expr<T> or std::is_arithmetic_v<std::remove_cvref_t<T>>;
} // namespace damn::core


namespace damn::core::expr
{
template<std::size_t dim, typename T>
struct Leaf
{
    using expr_tag = void;

    damn::core::NdArrayView<dim, T const> view;

    template<typename I>
    MKN_KUL_FN_SIG_RET auto operator()(damn::core::Point<I, dim> const& i) const DAMN_ALL
    {
        return mkn::kul::for_N_fold<dim>([&](auto... d) { return view(i[d]...); });
    }
};

template<typename T>
struct Scalar
{
    using expr_tag = void;

    T value;

    MKN_KUL_FN_SIG_RET T operator()(auto const&) const DAMN_ALL { return value; }
};

struct Plus
{
    MKN_KUL_FN_SIG_RET auto operator()(auto const a, auto const b) const DAMN_ALL { return a + b; }
};
struct Minus
{
    MKN_KUL_FN_SIG_RET auto operator()(auto const a, auto const b) const DAMN_ALL { return a - b; }
};
struct Times
{
    MKN_KUL_FN_SIG_RET auto operator()(auto const a, auto const b) const DAMN_ALL { return a * b; }
};
struct Divides
{
    MKN_KUL_FN_SIG_RET auto operator()(auto const a, auto const b) const DAMN_ALL { return a / b; }
};

template<typename Op, typename L, typename R>
struct Binary
{
    using expr_tag = void;

    L l;
    R r;

    MKN_KUL_FN_SIG_RET auto operator()(auto const& i) const DAMN_ALL { return Op{}(l(i), r(i)); }
};

template<typename E>
struct Negate
{
    using expr_tag = void;

    E e;

    MKN_KUL_FN_SIG_RET auto operator()(auto const& i) const DAMN_ALL { return -e(i); }
};

template<typename T>
MKN_KUL_FN_SIG_RET auto lift(T const& t)
{
    if constexpr (Expr<T>)
        return t;
    else
        return Scalar<T>{t};
}

template<typename Op>
MKN_KUL_FN_SIG_RET auto binary(auto const& a, auto const& b)
{
    using L = decltype(lift(a));
    using R = decltype(lift(b));
    return Binary<Op, L, R>{lift(a), lift(b)};
}

// the operators beside the expressions, found by ADL

template<ExprOperand A, ExprOperand B>
    requires(Expr<A> or Expr<B>)
MKN_KUL_FN_SIG_RET auto operator+(A const& a, B const& b)
{
    return expr::binary<expr::Plus>(a, b);
}

template<ExprOperand A, ExprOperand B>
    requires(Expr<A> or Expr<B>)
MKN_KUL_FN_SIG_RET auto operator-(A const& a, B const& b)
{
    return expr::binary<expr::Minus>(a, b);
}

template<ExprOperand A, ExprOperand B>
    requires(Expr<A> or Expr<B>)
MKN_KUL_FN_SIG_RET auto operator*(A const& a, B const& b)
{
    return expr::binary<expr::Times>(a, b);
}

template<ExprOperand A, ExprOperand B>
    requires(Expr<A> or Expr<B>)
MKN_KUL_FN_SIG_RET auto operator/(A const& a, B const& b)
{
    return expr::binary<expr::Divides>(a, b);
}

template<Expr E>
MKN_KUL_FN_SIG_RET auto operator-(E const& e)
{
    return expr::Negate<E>{e};
}
} // namespace damn::core::expr


namespace damn::core
{
// a field as an expression leaf (a view, no ownership)
template<typename Field>
MKN_KUL_FN_SIG_RET auto of(Field const& f)
{
    if constexpr (requires { Field::is_c_ordered; })
        static_assert(Field::is_c_ordered, "of: a leaf reads in C order");
    using T = std::remove_cv_t<std::remove_reference_t<decltype(*f.data())>>;
    return expr::Leaf<Field::dimension, T>{{f.data(), f.shape()}};
}


// dst = e at every point of box (dst's local index space)
template<typename Dst, Expr E>
void assign(Dst& dst, auto const& box, E const& e)
{
    auto const fn = [] DAMN_ALL(auto const& ijk, auto& d, auto const& ex) { d(ijk) = ex(ijk); };

    if constexpr (Dst::alloc_mode == damn::AllocatorMode::CPU)
        damn::core::for_each_point(box, [&](auto const& ijk) { fn(ijk, dst, e); });
    else
        gpu::eval_on_box(fn, box, dst, e);
}
} // namespace damn::core

#endif // DAMN_CORE_DATA_GRID_FIELD_EXPR_HPP
