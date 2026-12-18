#ifndef DAMN_CORE_DEF_HPP
#define DAMN_CORE_DEF_HPP

#include "damn/core/def/damn_config.hpp" // IWYU pragma: keep

#include "mkn/kul/lang/cpp/compiler/def.hpp"        // IWYU pragma: export
#include "mkn/kul/lang/cpp/compiler/def/inline.hpp" // IWYU pragma: export

#include <cassert>
#include <type_traits>

// aliases of mkn.kul's, until their users move to kul's
#define DAMN_LAMBDA_ALWAYS_INLINE MKN_KUL_LAMBDA_ALWAYS_INLINE
#define DAMN_ALWAYS_INLINE MKN_KUL_ALWAYS_INLINE

#if !defined(NDEBUG) || defined(DAMN_FORCE_DEBUG_DO)
#define DAMN_DEBUG_DO(...) __VA_ARGS__
#define DAMN_DEBUG 1
#else
#define DAMN_DEBUG_DO(...)
#define DAMN_DEBUG 0
#endif

// heavy checks, opt in in any build (-g 0 too): doc/core/def.md
#if !defined(DAMN_SUPER_DEBUG)
#define DAMN_SUPER_DEBUG 0
#endif
#if DAMN_SUPER_DEBUG
#define DAMN_SUPER_DEBUG_DO(...) __VA_ARGS__
#else
#define DAMN_SUPER_DEBUG_DO(...)
#endif


#if !defined(DAMN_UNDEF_ASSERT)
// Cuda can fail to compile with assertions
#define DAMN_ASSERT(...) assert(__VA_ARGS__)
#else
#define DAMN_ASSERT(...)
#endif


#define DAMN_TO_STR_IMPL(x) #x
#define DAMN_TO_STR(x) DAMN_TO_STR_IMPL(x)
#define DAMN_TOKEN_PASTE(x, y) x##y
#define DAMN_STR_CAT(x, y) DAMN_TOKEN_PASTE(x, y)


namespace damn::core
{

MKN_KUL_FN_SIG_RET bool isUsable(auto const&... args)
{
    static_assert(sizeof...(args) > 0);
    auto constexpr check = [](auto const& arg) {
        if constexpr (std::is_pointer_v<std::decay_t<decltype(arg)>>)
            return arg != nullptr;
        else
            return arg.isUsable();
    };
    return (check(args) && ...);
}


MKN_KUL_FN_SIG_RET bool isSettable(auto const&... args)
{
    static_assert(sizeof...(args) > 0);
    auto constexpr check = [](auto const& arg) {
        if constexpr (std::is_pointer_v<std::decay_t<decltype(arg)>>)
            return arg == nullptr;
        else
            return arg.isSettable();
    };
    return (check(args) && ...);
}

} // namespace damn::core




#endif // DAMN_CORE_DEF_HPP
