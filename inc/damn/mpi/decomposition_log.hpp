#ifndef DAMN_MPI_DECOMPOSITION_LOG_HPP
#define DAMN_MPI_DECOMPOSITION_LOG_HPP

// a decomposition log's file and lines (damn/amr/decomposition_log.hpp):
//  doc/amr/decomposition_log.md
// collective: the busy times are summed over the ranks and rank 0's write agreed on, so every
//  rank calls them at the same points

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy
// IWYU pragma: no_forward_declare damn::amr::Patch
// IWYU pragma: no_include "damn/amr/copy.hpp"

#include "damn/core/geometry/box.hpp" // IWYU pragma: keep (Box)
#include "damn/core/logger.hpp"

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/decomposition_log.hpp"
#include "damn/amr/hierarchy.hpp" // IWYU pragma: keep (Patch)
#include "damn/amr/metrics.hpp"
#include "damn/amr/regrid.hpp"
#include "damn/amr/topology.hpp"

#include "damn/comm/def.hpp"
#include "damn/comm/reduce.hpp"

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace damn::mpi
{
// what a line is about: the event at time t, the run's step
struct LogEvent
{
    std::string event;
    double t    = 0;
    int step    = 0;
    bool always = false; // else only if the decomposition changed since the last line
    std::vector<double> const& cell_width;
};

// the log's file truncated on rank 0 if it is on; throws on every rank if it cannot be
template<std::size_t dim>
void open_log(amr::DecompositionLog<dim> const& log, amr::cartesian::Hierarchy<dim> const& h);

// a line if the log is on (and, unless always, the decomposition changed): every level's patches,
//  weights, metrics within reach (the cells about a patch its work reads), busy time since the
//  last line (a level removed since: its own), the migration from the last line's. weights_of(ln,
//  boxes): level ln's boxes' weights, every rank's the same and whole (rank 0's are written);
//  fields(os): the client's own keys, each `,"key":value`. Throws on every rank if rank 0's
//  write fails, the log as it was
template<std::size_t dim>
void record(amr::DecompositionLog<dim>& log, amr::cartesian::Hierarchy<dim> const& h,
            LogEvent const& at, int reach, auto&& weights_of, auto&& fields);

} // namespace damn::mpi

namespace damn::mpi::detail
{
// every rank throws (what) unless rank 0's ok
void agree(bool ok, int n_ranks, std::string const& what);
// a JSON array of a range of numbers
void json_array(std::ostream& os, auto const& values);
// {"Self": n, ...} of a per Distance count
void json_distances(std::ostream& os, auto const& counts);
} // namespace damn::mpi::detail

namespace damn::mpi
{

template<std::size_t dim>
void open_log(amr::DecompositionLog<dim> const& log, amr::cartesian::Hierarchy<dim> const& h)
{
    if (log.path.empty())
        return;
    bool ok = true;
    if (h.rank == 0)
        ok = std::ofstream{log.path, std::ios::trunc}.good();
    detail::agree(ok, h.n_ranks, "damn::mpi::open_log: cannot write " + log.path);
}

template<std::size_t dim>
void record(amr::DecompositionLog<dim>& log, amr::cartesian::Hierarchy<dim> const& h,
            LogEvent const& at, int const reach, auto&& weights_of, auto&& fields)
{
    auto& d = log;
    if (d.path.empty())
        return;
    auto const same = [&] {
        if (!d.last or d.last->levels.size() != h.boxes.levels.size())
            return false;
        for (std::size_t ln = 0; ln < h.boxes.levels.size(); ++ln)
            if (!amr::same_decomposition(d.last->levels[ln], h.boxes.levels[ln]))
                return false;
        return true;
    };
    if (!at.always and same())
        return;
    DAMN_LOG_SCOPE(1, "damn::mpi::record");

    // busy time per patch (its owner's) and per rank, summed / gathered over the ranks: the
    //  levels now and the last line's (every rank's the same), a level removed since too
    auto const now_levels  = h.boxes.levels.size();
    auto const busy_levels = std::max(now_levels, d.last ? d.last->levels.size() : std::size_t{0});
    std::vector<std::vector<double>> busy(busy_levels), busy_rank(busy_levels);
    for (std::size_t ln = 0; ln < busy_levels; ++ln)
    {
        static std::vector<amr::Patch<dim>> const none;
        auto const& patches // the decomposition the work ran on
            = d.last and ln < d.last->levels.size() ? d.last->levels[ln].patches : none;
        busy[ln].assign(patches.size(), 0.);
        double mine = 0;
        if (ln < d.busy.size())
        {
            for (std::size_t i = 0; i < patches.size(); ++i)
                if (patches[i].rank == h.rank)
                    if (auto const it = d.busy[ln].find(amr::key_of(patches[i].box));
                        it != d.busy[ln].end())
                        busy[ln][i] = it->second;
            for (auto const& [_, s] : d.busy[ln])
                mine += s;
        }
        busy_rank[ln].assign(static_cast<std::size_t>(h.n_ranks), 0.);
        busy_rank[ln][static_cast<std::size_t>(h.rank)] = mine;
        if (h.n_ranks > 1)
        {
            comm::all_reduce(std::span{busy[ln]}, comm::Op::sum);
            comm::all_reduce(std::span{busy_rank[ln]}, comm::Op::sum);
        }
    }
    auto const busy_steps = at.step - d.steps_then;

    std::vector<std::vector<double>> weights(now_levels);
    std::vector<core::Box<int, dim>> boxes;
    for (std::size_t ln = 0; ln < h.boxes.levels.size(); ++ln)
    {
        boxes.clear();
        for (auto const& p : h.boxes.levels[ln].patches)
            boxes.push_back(p.box);
        weights[ln] = weights_of(ln, boxes);
    }

    bool ok = true;
    if (h.rank == 0)
    {
        auto const metrics = amr::metrics(h.boxes, h.topology, reach, weights);
        std::ostringstream os;
        os.precision(17);
        os << std::boolalpha;
        os << R"({"event":")" << at.event << R"(","t":)" << at.t << R"(,"step":)" << at.step
           << R"(,"domain":[)";
        detail::json_array(os, h.boxes.domain.lower.toArray());
        os << ',';
        detail::json_array(os, h.boxes.domain.upper.toArray());
        os << R"(],"periodic":)";
        detail::json_array(os, h.boxes.periodic);
        os << R"(,"ratio":)" << h.boxes.ratio << R"(,"dl":)";
        detail::json_array(os, at.cell_width);
        os << R"(,"reach":)" << reach;
        fields(os);
        os << R"(,"busy_steps":)" << busy_steps << R"(,"nodes":)";
        std::vector<int> nodes;
        for (auto const& r : h.topology.ranks)
            nodes.push_back(r.node);
        detail::json_array(os, nodes);

        os << R"(,"levels":[)";
        for (std::size_t ln = 0; ln < h.boxes.levels.size(); ++ln)
        {
            auto const& m = metrics[ln];
            os << (ln ? "," : "") << R"({"level":)" << ln << R"(,"patches":[)";
            std::size_t ghost_box_cells = 0;
            bool first                  = true;
            for (auto const& p : h.boxes.levels[ln].patches)
            {
                os << (first ? "" : ",") << '[';
                detail::json_array(os, p.box.lower.toArray());
                os << ',';
                detail::json_array(os, p.box.upper.toArray());
                os << ',' << p.rank << ']';
                first = false;
                ghost_box_cells += core::grow(p.box, reach).size() - p.box.size();
            }
            os << R"(],"weights":)";
            detail::json_array(os, weights[ln]);
            os << R"(,"metrics":{"cells":)" << m.cells << R"(,"smallest_patch":)"
               << m.smallest_patch << R"(,"imbalance":)" << m.imbalance() << R"(,"weight":)";
            detail::json_array(os, m.weight);
            os << R"(,"ghost_box_cells":)" << ghost_box_cells;
            os << R"(,"busy":)";
            detail::json_array(os, busy[ln]);
            os << R"(,"busy_rank":)";
            detail::json_array(os, busy_rank[ln]);
            os << R"(,"ghost_cells":)";
            detail::json_distances(os, m.ghost_cells);
            os << R"(,"coarse_cells":)";
            detail::json_distances(os, m.coarse_cells);
            os << "}}";
        }
        os << ']';
        if (busy_levels > now_levels)
        {
            os << R"(,"removed_levels":[)";
            for (std::size_t ln = now_levels; ln < busy_levels; ++ln)
            {
                os << (ln > now_levels ? "," : "") << R"({"level":)" << ln << R"(,"busy":)";
                detail::json_array(os, busy[ln]);
                os << R"(,"busy_rank":)";
                detail::json_array(os, busy_rank[ln]);
                os << '}';
            }
            os << ']';
        }

        if (d.last)
        {
            os << R"(,"migration":[)";
            auto const moves = amr::migration(*d.last, h.boxes, h.topology);
            for (std::size_t i = 0; i < moves.size(); ++i)
            {
                os << (i ? "," : "") << R"({"level":)" << moves[i].level << R"(,"moved":)";
                detail::json_distances(os, moves[i].moved);
                os << R"(,"refined":)";
                detail::json_distances(os, moves[i].refined);
                os << '}';
            }
            os << ']';
        }
        os << "}\n";
        std::ofstream out{d.path, std::ios::app};
        out << os.str();
        out.close();
        ok = !out.fail();
    }
    detail::agree(ok, h.n_ranks, "damn::mpi::record: cannot append to " + d.path);
    d.busy.clear();
    d.steps_then = at.step;
    d.last       = h.boxes;
}

} // namespace damn::mpi

namespace damn::mpi::detail
{

inline void agree(bool const ok, int const n_ranks, std::string const& what)
{
    auto const all = n_ranks > 1 ? comm::all_reduce(static_cast<int>(ok), comm::Op::min)
                                 : static_cast<int>(ok);
    if (!all)
        throw std::runtime_error(what);
}

void json_array(std::ostream& os, auto const& values)
{
    os << '[';
    bool first = true;
    for (auto const& v : values)
    {
        os << (first ? "" : ",") << v;
        first = false;
    }
    os << ']';
}

void json_distances(std::ostream& os, auto const& counts)
{
    os << '{';
    for (std::size_t i = 0; i < counts.size(); ++i)
        os << (i ? "," : "") << '"' << amr::to_string(static_cast<amr::Distance>(i))
           << "\":" << counts[i];
    os << '}';
}

} // namespace damn::mpi::detail

#endif // DAMN_MPI_DECOMPOSITION_LOG_HPP
