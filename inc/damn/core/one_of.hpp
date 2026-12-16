#ifndef DAMN_CORE_ONE_OF_HPP
#define DAMN_CORE_ONE_OF_HPP

#include "damn/core/def.hpp"

#include "mkn/kul/dao.hpp"

#include <array>
#include <cstddef>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>

namespace damn::core
{

template<typename Mode>
concept NamedMode = std::is_enum_v<Mode> and requires { mkn::kul::dao::names<Mode>::of; };

// a spec with modes (doc/core/one_of.md): a DAO per mode, in Mode's order; mode is the index of
//  the active one. Others may be held too, so the active mode can change at run time
template<NamedMode Mode, typename... Daos>
    requires(sizeof...(Daos) > 0)
struct OneOf
{
    static constexpr std::size_t size = sizeof...(Daos);
    static_assert(std::size(mkn::kul::dao::names<Mode>::of) == size,
                  "OneOf: a DAO per name of Mode");

    template<Mode m>
    using Dao_t = std::tuple_element_t<static_cast<std::size_t>(m), std::tuple<Daos...>>;

    Mode mode{};
    std::tuple<std::optional<Daos>...> specs{};

    // m active, its DAO dao
    template<Mode m>
    static OneOf of(Dao_t<m> dao = {})
    {
        OneOf one;
        one.template set<m>(std::move(dao));
        return one;
    }

    template<Mode m>
    OneOf& set(Dao_t<m> dao = {})
    {
        std::get<index_(m)>(specs) = std::move(dao);
        mode                       = m;
        return *this;
    }

    // the active mode by name: one of Mode's names, else throws naming them
    OneOf& select(std::string_view const name)
    {
        Mode m{};
        mkn::kul::dao::parse(std::string{name}, m, "OneOf");
        mode = m;
        return *this;
    }

    static constexpr std::string_view name_of(Mode const m)
    {
        return mkn::kul::dao::names<Mode>::of[index_(m)];
    }
    MKN_KUL_FN_SIG_RET std::string_view name() const { return name_of(mode); }

    template<Mode m>
    MKN_KUL_FN_SIG_RET bool holds() const
    {
        return std::get<index_(m)>(specs).has_value();
    }

    // m's DAO, throws if none is held
    template<Mode m>
    auto& get()
    {
        return get_<m>(*this);
    }
    template<Mode m>
    auto& get() const
    {
        return get_<m>(*this);
    }

    // fn(the active mode's DAO): a table of a function per mode, indexed by mode
    decltype(auto) operator()(auto&& fn)
    {
        return visit_(*this, fn, std::make_index_sequence<size>{});
    }
    decltype(auto) operator()(auto&& fn) const
    {
        return visit_(*this, fn, std::make_index_sequence<size>{});
    }

private:
    template<Mode m, typename Self>
    static auto& get_(Self& self)
    {
        auto& held = std::get<index_(m)>(self.specs);
        if (!held)
            throw std::runtime_error(std::string{"OneOf: no spec for mode "}
                                     + std::string{name_of(m)});
        return *held;
    }

    static constexpr std::size_t index_(Mode const m) { return static_cast<std::size_t>(m); }

    template<typename Self, typename Fn, std::size_t... I>
    static decltype(auto) visit_(Self& self, Fn& fn, std::index_sequence<I...>)
    {
        using R = std::invoke_result_t<Fn&, decltype(*std::get<0>(self.specs))>;
        static_assert(
            (std::is_same_v<R, std::invoke_result_t<Fn&, decltype(*std::get<I>(self.specs))>>
             and ...),
            "OneOf: fn returns one type for every mode");
        using Fn_t = R (*)(Self&, Fn&);
        static constexpr std::array<Fn_t, size> table{
            +[](Self& s, Fn& f) -> R { return f(s.template get<static_cast<Mode>(I)>()); }...};
        auto const i = index_(self.mode);
        if (i >= size)
            throw std::runtime_error("OneOf: mode out of range");
        return table[i](self, fn);
    }
};

} // namespace damn::core

#endif /*DAMN_CORE_ONE_OF_HPP*/
