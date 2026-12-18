#ifndef DAMN_AMR_COPY_DAO_HPP
#define DAMN_AMR_COPY_DAO_HPP

// a copy's arguments as a tree: what kind (op), along what (Route: the neighbours' links, the
//  resource pairs), between which resources (Resources: the level's data, how it is reached).
//  Functions take the node they use; a copy is also callable with the leaves as plain arguments,
//  in order (DAMN_DAO_FN): doc/amr/copy.md#arguments

#include <concepts>
#include <cstddef>
#include <ranges>
#include <vector>

namespace damn::amr
{
struct ResourcePair;
template<std::size_t dim>
struct Neighbours;

// resources by name, or the caller's accessors (no lookup): doc/amr/copy.md
struct ByName
{
};
inline constexpr ByName by_name{};

// by name, or accessors one per resource pair
template<typename Access>
concept Accessors = std::same_as<Access, ByName> or std::ranges::sized_range<Access const>;

// how a level's resources are reached: its data, by name or by accessors one per pair
template<typename LevelData_, Accessors Access = ByName>
struct Resources
{
    static constexpr auto dim = LevelData_::dimension;
    using LevelData_t         = LevelData_;
    using Access_t            = Access;

    LevelData_& ld;
    Access const& access = by_name;
};

// what moves along which links: the neighbours, and the resource pairs
template<std::size_t dim_>
struct Route
{
    static constexpr auto dim = dim_;

    Neighbours<dim_>& n;
    std::vector<ResourcePair> const& pairs;
};

// a copy: Op_ a CopyOp, its region and arrival
template<typename Op_, typename Route_, typename Resources_>
struct CopyDAO
{
    static constexpr auto region  = Op_::region;
    static constexpr auto arrival = Op_::arrival;
    static constexpr auto dim     = Route_::dim;
    using Op_t                    = Op_;
    using Route_t                 = Route_;
    using Resources_t             = Resources_;

    Op_ op;
    Route_ route;
    Resources_ res;
};

// from the leaves
template<typename Op_t, typename LevelData_, Accessors Access>
CopyDAO(Op_t, Neighbours<LevelData_::dimension>&, std::vector<ResourcePair> const&, LevelData_&,
        Access const&)
    -> CopyDAO<Op_t, Route<LevelData_::dimension>, Resources<LevelData_, Access>>;

template<typename Op_t, typename LevelData_>
CopyDAO(Op_t, Neighbours<LevelData_::dimension>&, std::vector<ResourcePair> const&, LevelData_&)
    -> CopyDAO<Op_t, Route<LevelData_::dimension>, Resources<LevelData_>>;

} // namespace damn::amr

#endif // DAMN_AMR_COPY_DAO_HPP
