#ifndef DAMN_AMR_FIELD_ACCESS_HPP
#define DAMN_AMR_FIELD_ACCESS_HPP

// damn's copies reach a patch's fields through accessors, not by name: no name built or
//  compared per patch and piece: doc/amr/field_access.md
// the grids' addresses are kept: patches are not movable, populations held by unique_ptr

#include "damn/core/data/grid/field_tiles.hpp"

#include "damn/amr/field_resource.hpp"
#include "damn/amr/level_map.hpp"
#include "damn/amr/neighbours.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::amr
{
// a patch's grid as its grid table holds them: the grid, or its view (a Grid's operator&)
template<typename Patch>
auto table_entry(Patch& patch, auto& grid)
{
    static_assert(!damn::core::TiledField<std::remove_cvref_t<decltype(grid)>>,
                  "field accessors: untiled grids (a tiled patch's copies go by name, leased)");
    using Entry = std::decay_t<decltype(patch.grid_table_)>::value_type;
    if constexpr (std::is_same_v<Entry, std::remove_reference_t<decltype(grid)>*>)
        return std::addressof(grid);
    else
        return static_cast<Entry>(&grid);
}

// filled on first use, by one thread: fill_grid_tables before copies run in parallel
template<typename Patch>
auto& grid_table(Patch& patch)
{
    if (patch.grid_table_.empty())
    {
        std::decay_t<decltype(patch.grid_table_)> table;
        for_each_fixed_field_grid(
            patch, [&](auto const&, auto& grid) { table.push_back(table_entry(patch, grid)); });
        patch.grid_table_ = std::move(table);
    }
    return patch.grid_table_;
}

// every patch's grid table of a level data, before its copies by accessors
void fill_grid_tables(auto& ld)
{
    for (auto& patch : ld.data)
        grid_table(*patch);
}

struct GridAt
{
    std::size_t index = 0;
    std::string scratch{}; // not empty: the scratch grid of that name, not the table's
};

template<std::uint32_t gw>
struct FieldAccess
{
    GridAt src_at, dst_at;

    static auto& grid_of(auto& patch, GridAt const& at)
        requires requires { patch.scratch; }
    {
        if (!at.scratch.empty())
            return *table_entry(patch, patch.scratch.at(at.scratch));
        assert(!patch.grid_table_.empty()); // fill_grid_tables
        return *patch.grid_table_[at.index];
    }
    static auto& grid_of(auto& patch, GridAt const& at)
        requires(!requires { patch.scratch; })
    {
        assert(!patch.grid_table_.empty()); // fill_grid_tables
        return *patch.grid_table_[at.index];
    }

    // data: a LevelData's patch data (a patch behind a unique_ptr)
    auto src(auto& data) const { return field_resource<gw>(grid_of(*data, src_at)); }
    auto dst(auto& data) const { return field_resource<gw>(grid_of(*data, dst_at)); }
};

// name's place on a patch: its grid table index, or its scratch grid; none if it is no field
inline auto grid_at_of(auto& patch)
{
    std::map<std::string, std::size_t, std::less<>> index;
    std::size_t k = 0;
    for_each_fixed_field_grid(patch, [&](auto const& name, auto&) { index.emplace(name, k++); });
    return [index = std::move(index), &patch](std::string const& name) -> std::optional<GridAt> {
        if (auto const it = index.find(name); it != index.end())
            return GridAt{it->second, {}};
        if constexpr (requires { patch.scratch; })
            if (!name.empty() and patch.scratch.contains(name))
                return GridAt{0, name};
        return std::nullopt;
    };
}

template<std::uint32_t gw>
std::vector<FieldAccess<gw>> field_access(auto& patch,
                                          std::vector<damn::amr::ResourcePair> const& pairs)
{
    auto const at_of = grid_at_of(patch);
    auto const at    = [&](std::string const& name) {
        if (auto const at = at_of(name))
            return *at;
        throw std::runtime_error("damn::amr::field_access: no field " + name);
    };
    std::vector<FieldAccess<gw>> access;
    access.reserve(pairs.size());
    for (auto const& pair : pairs)
        access.push_back({at(pair.src), at(pair.dst)});
    return access;
}

// a coarse and a fine level's field ghost widths
struct FieldGhostWidths
{
    std::uint32_t coarse = 0, fine = 0;
};

template<FieldGhostWidths gws>
struct LevelFieldAccess
{
    static constexpr std::uint32_t cgw = gws.coarse, fgw = gws.fine;

    GridAt coarse_at, coarse_new_at, fine_at;

    // data: a LevelData's patch data (a patch behind a unique_ptr)
    auto coarse(auto& data) const
    {
        return field_resource<cgw>(FieldAccess<cgw>::grid_of(*data, coarse_at));
    }
    auto coarse_new(auto& data) const
    {
        return field_resource<cgw>(FieldAccess<cgw>::grid_of(*data, coarse_new_at));
    }
    auto fine(auto& data) const
    {
        return field_resource<fgw>(FieldAccess<fgw>::grid_of(*data, fine_at));
    }
};

template<FieldGhostWidths gws>
std::optional<std::vector<LevelFieldAccess<gws>>>
level_field_access(auto& coarse_patch, auto& fine_patch,
                   std::vector<damn::amr::LevelPair> const& pairs)
{
    auto const coarse_at = grid_at_of(coarse_patch);
    auto const fine_at   = grid_at_of(fine_patch);
    std::vector<LevelFieldAccess<gws>> access;
    access.reserve(pairs.size());
    for (auto const& pair : pairs)
    {
        auto const c = coarse_at(pair.coarse);
        auto const f = fine_at(pair.fine);
        auto const n = pair.coarse_new.empty() ? c : coarse_at(pair.coarse_new);
        if (!c or !f or !n)
            return std::nullopt; // a particle array, say: by name
        access.push_back({*c, *n, *f});
    }
    return access;
}

} // namespace damn::amr

#endif // DAMN_AMR_FIELD_ACCESS_HPP
