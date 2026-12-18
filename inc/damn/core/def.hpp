#ifndef DAMN_CORE_DEF_HPP
#define DAMN_CORE_DEF_HPP

#include "damn/core/def/damn_config.hpp" // IWYU pragma: keep

#include "mkn/kul/lang/cpp/compiler/def.hpp"        // IWYU pragma: export
#include "mkn/kul/lang/cpp/compiler/def/inline.hpp" // IWYU pragma: export

#include <cassert>
#include <type_traits>
#include <utility> // IWYU pragma: keep (DAMN_DAO_FN: std::forward)

// aliases of mkn.kul's, until their users move to kul's
#define DAMN_LAMBDA_ALWAYS_INLINE MKN_KUL_LAMBDA_ALWAYS_INLINE
#define DAMN_ALWAYS_INLINE MKN_KUL_ALWAYS_INLINE

// fn(Dao const&) also callable as fn(args...): doc/core/def.md
// Dao is a template name deduced from the braces: it cannot be parenthesised
// a DAO of DAOs is filled flat (brace elision), which clang's -Wmissing-braces flags
#if defined(__clang__)
#define DAMN_DAO_ELISION_BEGIN_                                                                    \
    _Pragma("clang diagnostic push") _Pragma("clang diagnostic ignored \"-Wmissing-braces\"")
#define DAMN_DAO_ELISION_END_ _Pragma("clang diagnostic pop")
#else
#define DAMN_DAO_ELISION_BEGIN_
#define DAMN_DAO_ELISION_END_
#endif
// NOLINTBEGIN(bugprone-macro-parentheses)
#define DAMN_DAO_FN_IMPL_(attr, spec, fn, Dao, check)                                              \
    DAMN_DAO_ELISION_BEGIN_                                                                        \
    attr spec decltype(auto) fn(auto&& first, auto&&... args)                                      \
        requires(not std::is_same_v<std::decay_t<decltype(first)>,                                 \
                                    decltype(Dao{std::forward<decltype(first)>(first),             \
                                                 std::forward<decltype(args)>(args)...})>)         \
    {                                                                                              \
        using Result_t [[maybe_unused]] = decltype(fn(                                             \
            Dao{std::forward<decltype(first)>(first), std::forward<decltype(args)>(args)...}));    \
        static_assert(check, #fn ": DAMN_DAO_RET_FN for a function returning void, use "           \
                                 "DAMN_DAO_FN");                                                   \
        return fn(                                                                                 \
            Dao{std::forward<decltype(first)>(first), std::forward<decltype(args)>(args)...});     \
    }                                                                                              \
    DAMN_DAO_ELISION_END_
#define DAMN_DAO_FN(spec, fn, Dao) DAMN_DAO_FN_IMPL_(, spec, fn, Dao, true)
#define DAMN_DAO_RET_FN(spec, fn, Dao)                                                             \
    DAMN_DAO_FN_IMPL_([[nodiscard]], spec, fn, Dao, not std::is_void_v<Result_t>)
// NOLINTEND(bugprone-macro-parentheses)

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
