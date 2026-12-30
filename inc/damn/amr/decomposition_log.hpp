#ifndef DAMN_AMR_DECOMPOSITION_LOG_HPP
#define DAMN_AMR_DECOMPOSITION_LOG_HPP

// a decomposition log's state: where it is written, how often, the last hierarchy it wrote, and
//  the patches' busy time since; its lines: damn/mpi/decomposition_log.hpp,
//  doc/amr/decomposition_log.md

// IWYU pragma: no_forward_declare damn::core::Box
// IWYU pragma: no_include "damn/core/geometry/box_spans.hpp"

#include "damn/core/def.hpp"
#include "damn/core/geometry/box.hpp" // IWYU pragma: keep (Box)

#include "damn/amr/hierarchy.hpp"

#include <array>
#include <cstddef>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace damn::amr
{
template<std::size_t dim>
struct DecompositionLog
{
    using Key_t = std::array<int, 2 * dim>;

    std::string path{};                   // empty: off
    int every = 0;                        // a line every so many steps, changed or not (0: none)
    std::optional<Hierarchy<dim>> last{}; // the last line's

    // busy time: seconds of each patch's work, by level and patch box, since the last line
    bool timing    = false;
    int steps_then = 0; // the steps at the last line
    std::vector<std::map<Key_t, double>> busy{};

    double& busy_of(std::size_t ln, core::Box<int, dim> const& box);

    // throws if every < 0
    MKN_KUL_FN_SIG_RET static DecompositionLog from(std::string const& path, int every);
};

// a box as the busy time's key: its lower corner, then its upper
template<std::size_t dim>
MKN_KUL_FN_SIG_RET std::array<int, 2 * dim> key_of(core::Box<int, dim> const& box);

// the log's file truncated on rank 0 if it is on
template<std::size_t dim>
void open_log(DecompositionLog<dim> const& log, int rank);



template<std::size_t dim>
DecompositionLog<dim> DecompositionLog<dim>::from(std::string const& path, int const every)
{
    if (every < 0)
        throw std::runtime_error("damn::amr::DecompositionLog: every must be >= 0");
    DecompositionLog log;
    log.path  = path;
    log.every = every;
    return log;
}

template<std::size_t dim>
double& DecompositionLog<dim>::busy_of(std::size_t const ln, core::Box<int, dim> const& box)
{
    if (busy.size() <= ln)
        busy.resize(ln + 1);
    return busy[ln][key_of(box)];
}

template<std::size_t dim>
std::array<int, 2 * dim> key_of(core::Box<int, dim> const& box)
{
    std::array<int, 2 * dim> key{};
    for (std::size_t i = 0; i < dim; ++i)
    {
        key[i]       = box.lower[i];
        key[dim + i] = box.upper[i];
    }
    return key;
}

template<std::size_t dim>
void open_log(DecompositionLog<dim> const& log, int const rank)
{
    if (!log.path.empty() and rank == 0)
        std::ofstream{log.path, std::ios::trunc};
}

} // namespace damn::amr

#endif // DAMN_AMR_DECOMPOSITION_LOG_HPP
