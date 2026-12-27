#ifndef DAMN_CORE_OVERLOADS_HPP
#define DAMN_CORE_OVERLOADS_HPP

namespace damn::core
{
// one visitor from several callables, e.g. std::visit(overloads{[](A&) {}, [](B&) {}}, v)
template<typename... Ts>
struct overloads : Ts...
{
    using Ts::operator()...;
};

} // namespace damn::core

#endif /* DAMN_CORE_OVERLOADS_HPP */
