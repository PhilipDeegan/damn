#ifndef DAMN_INPUT_GRID_HPP
#define DAMN_INPUT_GRID_HPP

#include "mkn/kul/dao.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/limits.hpp"

#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

// a simulation's domain as input (doc/input.md): per dimension its cells and mesh size, two of
//  cells, dl and domain_size given, the third derived (resolved)
namespace damn::input
{

struct Grid
{
    std::vector<int> cells{};
    std::vector<double> dl{};
    std::vector<double> domain_size{};
    std::vector<double> origin{}; // 0 per dimension when empty
    std::vector<bool> periodic{}; // periodic per dimension when empty

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"cells", self.cells}, dao::kv{"dl", self.dl},
                          dao::kv{"domain_size", self.domain_size}, dao::kv{"origin", self.origin},
                          dao::kv{"periodic", self.periodic}};
    }
    static void check(Grid const& grid, std::string const& where);

    MKN_KUL_FN_SIG_RET std::size_t dimension() const
    {
        return cells.empty() ? domain_size.size() : cells.size();
    }
};

// grid with cells, dl, origin and periodic set per dimension: from domain_size and dl, cells are
//  the whole cells that fit and dl the domain over them; checked first
Grid resolved(Grid grid, std::string const& where = "grid");

} // namespace damn::input


namespace damn::input::detail
{

inline void fail(std::string const& where, std::string const& what)
{
    throw std::runtime_error("damn::input: " + where + ": " + what);
}

} // namespace damn::input::detail


namespace damn::input
{

inline void Grid::check(Grid const& grid, std::string const& where)
{
    bool const c = !grid.cells.empty(), d = !grid.dl.empty(), s = !grid.domain_size.empty();
    if ((c + d + s) != 2)
        detail::fail(where, "two of cells, dl and domain_size");
    std::size_t const dim = grid.dimension();
    if (dim < 1 or dim > 3)
        detail::fail(where, "1 to 3 dimensions, not " + std::to_string(dim));
    for (auto const n : {grid.cells.size(), grid.dl.size(), grid.domain_size.size(),
                         grid.origin.size(), grid.periodic.size()})
        if (n != 0 and n != dim)
            detail::fail(where, "every per dimension list of " + std::to_string(dim));
    for (std::size_t i = 0; i < grid.cells.size(); ++i)
    {
        if (grid.cells[i] < 0)
            detail::fail(where, "cells must be >= 0");
        if (grid.cells[i] != 0 and grid.cells[i] < 10)
            detail::fail(where, "cells in non-invariant directions must be >= 10");
        if (d and grid.cells[i] == 0 and grid.dl[i] != 0)
            detail::fail(where, "dl must be 0 for invariant directions");
    }
    for (auto const v : grid.dl)
        if (v < 0)
            detail::fail(where, "dl must be >= 0");
    if (s and d)
        for (std::size_t i = 0; i < dim; ++i)
            if (grid.domain_size[i] < grid.dl[i])
                detail::fail(where, "dl must be smaller than domain_size");
}

inline Grid resolved(Grid grid, std::string const& where)
{
    Grid::check(grid, where);
    std::size_t const dim = grid.dimension();
    if (grid.cells.empty())
    {
        grid.cells.resize(dim);
        for (std::size_t i = 0; i < dim; ++i)
        {
            if (grid.domain_size[i] == 0 and grid.dl[i] == 0)
                continue; // invariant: no cells
            if (!(grid.dl[i] > 0))
                detail::fail(where, "dl must be > 0 where the domain has a size");
            double const n = grid.domain_size[i] / grid.dl[i];
            if (!(n <= mkn::kul::max_v<int>))
                detail::fail(where, "domain_size / dl: more cells than an int holds");
            grid.cells[i] = static_cast<int>(n);
            grid.dl[i]    = grid.domain_size[i] / grid.cells[i];
        }
    }
    else if (grid.dl.empty())
    {
        grid.dl.resize(dim);
        for (std::size_t i = 0; i < dim; ++i)
            if (grid.cells[i] != 0)
                grid.dl[i] = grid.domain_size[i] / grid.cells[i];
            else if (grid.domain_size[i] != 0) // invariant: dl 0
                detail::fail(where, "domain_size must be 0 for invariant directions");
    }
    grid.domain_size.clear(); // cells and dl say it
    if (grid.origin.empty())
        grid.origin.assign(dim, 0.);
    if (grid.periodic.empty())
        grid.periodic.assign(dim, true);
    Grid::check(Grid{.cells = grid.cells, .dl = grid.dl}, where); // the derived cells too
    return grid;
}

} // namespace damn::input

#endif /* DAMN_INPUT_GRID_HPP */
