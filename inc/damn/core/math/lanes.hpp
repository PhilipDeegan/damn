#ifndef DAMN_CORE_MATH_LANES_HPP
#define DAMN_CORE_MATH_LANES_HPP

// lanes of doubles, the operations a push or a per cell kernel does on them, one policy per kind:
//  Plain (fixed arrays, loops the compiler may vectorise, every build) and Avx (mkn::avx's, builds
//  with it: damn::CompileOptions::WithMknAVX). Code on lanes names the policy, never the library

#include "damn/core/def.hpp"
#include "damn/core/def/damn_config.hpp"
#include "damn/core/def/detail/mkn_avx.hpp"

#include <array>
#include <cmath>
#include <cstdlib>

namespace damn::core::lanes
{

// Plain: L doubles, L booleans
template<std::size_t L>
struct PlainV
{
    std::array<double, L> v;
};
template<std::size_t L>
struct PlainM
{
    std::array<bool, L> m;
};

#define DAMN_LANES_OP(op)                                                                          \
    template<std::size_t L>                                                                        \
    DAMN_ALWAYS_INLINE PlainV<L> operator op(PlainV<L> const& a, PlainV<L> const& b)               \
    {                                                                                              \
        PlainV<L> r;                                                                               \
        for (std::size_t l = 0; l < L; ++l)                                                        \
            r.v[l] = a.v[l] op b.v[l];                                                             \
        return r;                                                                                  \
    }
DAMN_LANES_OP(+)
DAMN_LANES_OP(-)
DAMN_LANES_OP(*)
DAMN_LANES_OP(/)
#undef DAMN_LANES_OP

template<std::size_t L>
DAMN_ALWAYS_INLINE PlainV<L>& operator+=(PlainV<L>& a, PlainV<L> const& b)
{
    for (std::size_t l = 0; l < L; ++l)
        a.v[l] += b.v[l];
    return a;
}

template<std::size_t L>
DAMN_ALWAYS_INLINE PlainM<L> operator&(PlainM<L> const& a, PlainM<L> const& b)
{
    PlainM<L> r;
    for (std::size_t l = 0; l < L; ++l)
        r.m[l] = a.m[l] and b.m[l];
    return r;
}
template<std::size_t L>
DAMN_ALWAYS_INLINE PlainM<L> operator|(PlainM<L> const& a, PlainM<L> const& b)
{
    PlainM<L> r;
    for (std::size_t l = 0; l < L; ++l)
        r.m[l] = a.m[l] or b.m[l];
    return r;
}

// found by argument dependent lookup: a caller's unqualified floor and abs
template<std::size_t L>
DAMN_ALWAYS_INLINE PlainV<L> floor(PlainV<L> const& a)
{
    PlainV<L> r;
    for (std::size_t l = 0; l < L; ++l)
        r.v[l] = std::floor(a.v[l]);
    return r;
}
template<std::size_t L>
DAMN_ALWAYS_INLINE PlainV<L> abs(PlainV<L> const& a)
{
    PlainV<L> r;
    for (std::size_t l = 0; l < L; ++l)
        r.v[l] = std::abs(a.v[l]);
    return r;
}

template<std::size_t L_>
struct Plain
{
    static constexpr std::size_t L  = L_;
    using V                         = PlainV<L>;
    using M                         = PlainM<L>;
    static constexpr bool int_lanes = true; // cells stored back per lane

    DAMN_ALWAYS_INLINE static V bc(double const x)
    {
        V r;
        r.v.fill(x);
        return r;
    }
    DAMN_ALWAYS_INLINE static V load(double const* const p)
    {
        V r;
        for (std::size_t l = 0; l < L; ++l)
            r.v[l] = p[l];
        return r;
    }
    DAMN_ALWAYS_INLINE static void store(double* const p, V const& a)
    {
        for (std::size_t l = 0; l < L; ++l)
            p[l] = a.v[l];
    }
    // the lanes of m read, the others 0 (their memory untouched)
    DAMN_ALWAYS_INLINE static V mask_load(M const& m, double const* const p)
    {
        V r;
        for (std::size_t l = 0; l < L; ++l)
            r.v[l] = m.m[l] ? p[l] : 0.;
        return r;
    }
    DAMN_ALWAYS_INLINE static void mask_store(M const& m, double* const p, V const& a)
    {
        for (std::size_t l = 0; l < L; ++l)
            if (m.m[l])
                p[l] = a.v[l];
    }
    DAMN_ALWAYS_INLINE static M lt(V const& a, V const& b)
    {
        M r;
        for (std::size_t l = 0; l < L; ++l)
            r.m[l] = a.v[l] < b.v[l];
        return r;
    }
    DAMN_ALWAYS_INLINE static M gt(V const& a, V const& b) { return lt(b, a); }
    DAMN_ALWAYS_INLINE static M not_(M const& a)
    {
        M r;
        for (std::size_t l = 0; l < L; ++l)
            r.m[l] = !a.m[l];
        return r;
    }
    DAMN_ALWAYS_INLINE static bool any(M const& a)
    {
        bool r = false;
        for (std::size_t l = 0; l < L; ++l)
            r = r or a.m[l];
        return r;
    }
    DAMN_ALWAYS_INLINE static V select(M const& m, V const& a, V const& b)
    {
        V r;
        for (std::size_t l = 0; l < L; ++l)
            r.v[l] = m.m[l] ? a.v[l] : b.v[l];
        return r;
    }
    DAMN_ALWAYS_INLINE static V abs(V const& a) { return lanes::abs(a); }
    // a column of n cells (n <= L) as lanes, the rest 0; full blocks stored back
    DAMN_ALWAYS_INLINE static V load_cells(int const* const p, std::size_t const n)
    {
        V r;
        for (std::size_t l = 0; l < L; ++l)
            r.v[l] = l < n ? static_cast<double>(p[l]) : 0.;
        return r;
    }
    DAMN_ALWAYS_INLINE static void store_cells(int* const p, V const& c)
    {
        for (std::size_t l = 0; l < L; ++l)
            p[l] = static_cast<int>(c.v[l]);
    }
};

} // namespace damn::core::lanes


#if DAMN_HAVE_MKN_AVX // mkn/avx.hpp through damn_config.hpp

namespace damn::core::lanes
{
// Avx: mkn::avx's lanes, L of its widths (2, 4, 8)
template<std::size_t L_>
struct Avx
{
    static constexpr std::size_t L  = L_;
    using V                         = mkn::avx::Type<double, L>;
    using M                         = mkn::avx::Mask<double, L>;
    static constexpr bool int_lanes = L >= 4; // mkn::avx's int32 lanes: 4, 8

    DAMN_ALWAYS_INLINE static V bc(double const x) { return V{mkn::avx::load<double, L>(x)}; }
    DAMN_ALWAYS_INLINE static V load(double const* const p)
    {
        return mkn::avx::unaligned_load<double, L>(p);
    }
    DAMN_ALWAYS_INLINE static void store(double* const p, V const& a)
    {
        mkn::avx::unaligned_store(p, a);
    }
    DAMN_ALWAYS_INLINE static V mask_load(M const& m, double const* const p)
    {
        return mkn::avx::mask_load(m, p);
    }
    DAMN_ALWAYS_INLINE static void mask_store(M const& m, double* const p, V const& a)
    {
        mkn::avx::mask_store(m, p, a);
    }
    DAMN_ALWAYS_INLINE static M lt(V const& a, V const& b) { return mkn::avx::lt(a, b); }
    DAMN_ALWAYS_INLINE static M gt(V const& a, V const& b) { return mkn::avx::gt(a, b); }
    DAMN_ALWAYS_INLINE static M not_(M const& a)
    {
        return mkn::avx::gt(mkn::avx::select(a, bc(0.), bc(1.)), bc(.5));
    }
    DAMN_ALWAYS_INLINE static bool any(M const& a) { return mkn::avx::any(a); }
    DAMN_ALWAYS_INLINE static V select(M const& m, V const& a, V const& b)
    {
        return mkn::avx::select(m, a, b);
    }
    DAMN_ALWAYS_INLINE static V abs(V const& a) { return mkn::avx::abs(a); }
    // int32 lanes for a full block (a partial one could read past the array), else per lane
    DAMN_ALWAYS_INLINE static V load_cells(int const* const p, std::size_t const n)
    {
        if constexpr (int_lanes)
            if (n == L)
                return mkn::avx::to_double(mkn::avx::unaligned_load<std::int32_t, L>(p));
        double t[L];
        for (std::size_t l = 0; l < L; ++l)
            t[l] = l < n ? static_cast<double>(p[l]) : 0.;
        return load(t);
    }
    DAMN_ALWAYS_INLINE static void store_cells(int* const p, V const& c)
    {
        if constexpr (int_lanes)
            mkn::avx::unaligned_store(p, mkn::avx::to_int32(c));
        else
        {
            double t[L];
            store(t, c);
            for (std::size_t l = 0; l < L; ++l)
                p[l] = static_cast<int>(t[l]);
        }
    }
};
} // namespace damn::core::lanes

#else // !DAMN_HAVE_MKN_AVX

namespace damn::core::lanes
{
// asked for in a build without mkn.avx: an error, not plain lanes in its place
template<std::size_t L>
struct Avx
{
    static_assert(L == 0 and damn::CompileOptions::WithMknAVX,
                  "lanes::Avx needs a build with mkn.avx (-w mkn.avx)");
};
} // namespace damn::core::lanes

#endif // DAMN_HAVE_MKN_AVX

namespace damn::core::lanes
{
// the build's lanes: mkn::avx's widest with mkn.avx, else plain ones of 8
#if DAMN_HAVE_MKN_AVX
using Build = Avx<mkn::avx::Options::N<double>()>;
#else
using Build = Plain<8>;
#endif
} // namespace damn::core::lanes

#endif // DAMN_CORE_MATH_LANES_HPP
