#ifndef DAMN_CORE_MATH_FIXED_FMA_HPP
#define DAMN_CORE_MATH_FIXED_FMA_HPP

// sums of products rounded by one rule, not the compiler's: with FMA contraction (gcc's default for
//  C++, with -march=native) a product may or may not be fused with its sum, differently per inlined
//  copy of a loop, so the same deposit or gather ends an ulp apart in different call sites

#include "damn/core/def.hpp" // DAMN_ALWAYS_INLINE
#include "damn/core/def/damn_config.hpp"

#include <cmath>

namespace damn::core
{

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || defined(__FP_FAST_FMA)            \
    || defined(FP_FAST_FMA) || defined(__FMA__)
#define DAMN_HAVE_FAST_FMA 1
#else
#define DAMN_HAVE_FAST_FMA 0
#endif

// a*b + c fused; without FMA hardware the plain expression (nothing to fuse, and std::fma would be
//  a slow library call)
template<typename T>
DAMN_ALWAYS_INLINE T mul_add(T const a, T const b, T const c) DAMN_ALL
{
#if DAMN_HAVE_FAST_FMA
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}

// a*b + c*d, c*d fused and a*b rounded first: the compiler may fuse either product, differently
//  in a vectorised loop and its scalar remainder (two copies of a node shared between patches end
//  1 ulp apart)
template<typename T>
DAMN_ALWAYS_INLINE T sum_of_products(T const a, T const b, T const c, T const d) DAMN_ALL
{
    return mul_add(c, d, a * b);
}

} // namespace damn::core

#endif // DAMN_CORE_MATH_FIXED_FMA_HPP
