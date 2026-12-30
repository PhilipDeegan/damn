#ifndef DAMN_AMR_REBALANCE_CHECK_HPP
#define DAMN_AMR_REBALANCE_CHECK_HPP

#include "damn/core/def.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace damn::amr
{
// asked once per step: whether level 0 is rebalanced. Workloads are only gathered (collective)
//  when a check is due; every rank holds the same state so they agree on when. After a balanced
//  check the interval grows by backoff up to max_interval, after a rebalance it restarts from
//  interval
struct CoarsestRebalanceCheck
{
    std::size_t first = 200, backoff = 2, max_interval = 1000;
    double tolerance = 0.05;
    std::size_t interval{std::max<std::size_t>(first, 1)};
    std::size_t steps_to_next_check = 0;

    MKN_KUL_FN_SIG_RET static bool imbalanced(std::vector<double> const& workloads,
                                              double const tolerance)
    {
        if (workloads.empty())
            return false;
        double total = 0;
        for (auto const w : workloads)
            total += w;
        if (total <= 0)
            return false;
        auto const average = total / static_cast<double>(workloads.size());
        return *std::max_element(workloads.begin(), workloads.end()) / average - 1 > tolerance;
    }

    MKN_KUL_FN_SIG_RET bool operator()(auto&& gather_workloads)
    {
        if (steps_to_next_check > 0)
        {
            --steps_to_next_check;
            return false;
        }
        bool const rebalance = imbalanced(gather_workloads(), tolerance);
        if (rebalance)
            interval = std::max<std::size_t>(first, 1);
        steps_to_next_check = interval - 1;
        if (!rebalance)
        {
            auto const cap  = std::max<std::size_t>(max_interval, 1);
            auto const grow = std::max<std::size_t>(backoff, 1);
            interval        = interval > cap / grow ? cap : std::min(interval * grow, cap);
        }
        return rebalance;
    }
};


// when level 0 is rebalanced: by hand (at step 0 with on_init, then every `every` steps) or
//  automatically (check). Never if not active, or on one rank
struct RebalanceSchedule
{
    bool active = false, automatic = false, on_init = false;
    std::size_t every = 0;
    std::optional<CoarsestRebalanceCheck> check{}; // active and automatic

    // check's first one due at step 0 with on_init, else after its interval
    MKN_KUL_FN_SIG_RET static RebalanceSchedule from(bool active, bool automatic, bool on_init,
                                                     std::size_t every,
                                                     CoarsestRebalanceCheck check);

    // due at the run's step steps; automatic: gather_workloads() when a check is due (collective,
    //  every rank agrees when)
    MKN_KUL_FN_SIG_RET bool due(int steps, int n_ranks, auto&& gather_workloads);
};

// what a rebalance keeps, it only moving data: values (per quantity, every rank's, one per point,
//  the same for any decomposition) and sums (counts, totals)
struct RebalanceKept
{
    std::vector<std::vector<double>> values;
    std::vector<double> sums;
};

// throws what changed from before to after, the rebalance at time t
void check_kept(RebalanceKept const& before, RebalanceKept const& after, double t);



inline RebalanceSchedule RebalanceSchedule::from(bool const active, bool const automatic,
                                                 bool const on_init, std::size_t const every,
                                                 CoarsestRebalanceCheck check)
{
    RebalanceSchedule s{
        .active = active, .automatic = automatic, .on_init = on_init, .every = every};
    if (active and automatic)
    {
        check.steps_to_next_check = on_init ? 0 : check.interval;
        s.check.emplace(check);
    }
    return s;
}

bool RebalanceSchedule::due(int const steps, int const n_ranks, auto&& gather_workloads)
{
    if (!active or n_ranks == 1)
        return false;
    if (!automatic)
        return (steps == 0 and on_init)
               or (every > 0 and steps > 0 and steps % static_cast<int>(every) == 0);
    return (*check)(gather_workloads);
}

inline void check_kept(RebalanceKept const& before, RebalanceKept const& after, double const t)
{
    auto const close = [](double const a, double const b) {
        return std::abs(a - b) <= 1e-12 * std::max(1., std::abs(a));
    };
    std::string changed;
    if (after.values.size() != before.values.size())
        changed += " (the quantities)";
    for (std::size_t k = 0; k < std::min(after.values.size(), before.values.size()); ++k)
    {
        auto const& a = before.values[k];
        auto const& b = after.values[k];
        bool same     = a.size() == b.size();
        for (std::size_t i = 0; same and i < a.size(); ++i)
            same = close(a[i], b[i]);
        if (!same)
            changed += " values#" + std::to_string(k);
    }
    if (after.sums.size() != before.sums.size())
        changed += " (the sums)";
    for (std::size_t k = 0; k < std::min(after.sums.size(), before.sums.size()); ++k)
        if (!close(before.sums[k], after.sums[k]))
            changed += " sums#" + std::to_string(k);
    if (!changed.empty())
        throw std::runtime_error("damn::amr::check_kept: the rebalance at t " + std::to_string(t)
                                 + " changed" + changed);
}

} // namespace damn::amr

#endif // DAMN_AMR_REBALANCE_CHECK_HPP
