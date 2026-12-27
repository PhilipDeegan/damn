#ifndef DAMN_AMR_STEPPER_HPP
#define DAMN_AMR_STEPPER_HPP

// a hierarchy's time steps, constant or adaptive, over TimeRefinement's substeps:
//  doc/amr/stepper.md

#include "damn/amr/hierarchy.hpp"
#include "damn/amr/time_refinement.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace damn::amr
{
enum class StepMode : std::uint8_t { constant = 0, adaptive = 1 };

// what a restart keeps of the clock
struct StepClock
{
    StepMode mode          = StepMode::constant;
    double dt              = 0;
    double start           = 0;
    std::uint64_t steps    = 0;
    double compensation    = 0;
    double first_level0_dt = -1; // adaptive: the shrink limit's reference
};

// where the run is in time
struct Stepping
{
    double dt       = 0; // this step's
    double t        = 0;
    double start    = 0; // the job's: a restart's time
    int steps       = 0; // the run's
    int steps_taken = 0; // this job's

    // constant: start + n * dt; adaptive: a Kahan sum
    double clock_start        = 0;
    std::uint64_t clock_steps = 0;
    double compensation       = 0;

    std::vector<int> level_steps;              // per level > 0: its substeps in the coarser step
    std::vector<std::vector<double>> substeps; // per level: its substeps' dts in the last advance
    std::vector<double> level_dts;             // per level: constant its table's, adaptive its last
    double first_level0_dt = -1;               // adaptive: the shrink limit's reference
};

// level ln's stable dt over the ranks at t, the adaptive run stops checked
struct StableDt
{
    void* self;
    double (*fn)(void* self, std::size_t ln, double t);

    double operator()(std::size_t const ln, double const t) const { return fn(self, ln, t); }
};

// level ln's next dt after step; time_ratios: each level's substeps in its coarser level's step
struct LevelStepAt
{
    std::size_t ln;
    Step const& step;
    int max_levels;
    std::vector<int> const& time_ratios;
};

struct StepSpec;
} // namespace damn::amr

namespace damn::amr::steps::constant
{
double next_dt(StepSpec const& spec, Stepping const& s, StableDt const& stable);
double level_dt(StepSpec const& spec, Stepping& s, LevelStepAt const& at, StableDt const& stable);
double end_of(Stepping const& s);
void end_step(Stepping& s, double end);
bool finished(StepSpec const& spec, Stepping const& s);
bool resumes(StepSpec const& spec, StepClock const& saved);
} // namespace damn::amr::steps::constant

namespace damn::amr::steps::adaptive
{
double next_dt(StepSpec const& spec, Stepping const& s, StableDt const& stable);
double level_dt(StepSpec const& spec, Stepping& s, LevelStepAt const& at, StableDt const& stable);
double end_of(Stepping const& s);
void end_step(Stepping& s, double end);
bool finished(StepSpec const& spec, Stepping const& s);
bool resumes(StepSpec const& spec, StepClock const& saved);
} // namespace damn::amr::steps::adaptive

namespace damn::amr
{
// the steps: constant, dt each, step_count of them; adaptive, each level's stable dt up to
//  final_time. The mode's functions chosen once (constant_steps, adaptive_steps)
struct StepSpec
{
    StepMode mode     = StepMode::constant;
    double dt         = 0;
    double final_time = 0;
    int step_count    = 0;
    // adaptive run stops: a finer level's stable dt more than this many times smaller than its
    //  coarser level's; level 0's more than that many times smaller than the run's first
    int fine_level_substeps_max = 1000;
    int level0_dt_shrink_max    = 1000;

    double (*next_dt)(StepSpec const&, Stepping const&, StableDt const&) = steps::constant::next_dt;
    double (*level_dt)(StepSpec const&, Stepping&, LevelStepAt const&, StableDt const&)
        = steps::constant::level_dt;
    double (*end_of)(Stepping const&)                  = steps::constant::end_of;
    void (*end_step)(Stepping&, double)                = steps::constant::end_step;
    bool (*finished)(StepSpec const&, Stepping const&) = steps::constant::finished;
    bool (*resumes)(StepSpec const&, StepClock const&) = steps::constant::resumes;
};

MKN_KUL_FN_SIG_RET StepSpec constant_steps(double dt, int step_count);
MKN_KUL_FN_SIG_RET StepSpec adaptive_steps(double final_time, int fine_level_substeps_max = 1000,
                                           int level0_dt_shrink_max = 1000);

// steps a hierarchy: the clock, the substeps' split (TimeRefinement) and what a restart keeps;
//  the levels' work the ops':
//   bound(ln) -> double         level ln's stable dt over the ranks (not above 0: non-finite)
//   advance(ln, step), prepare_step(ln, t), first_step(ln, t, coarse_t, coarse_dt),
//   last_step(ln), synchronize(ln, t), after_step(ln, t, last): TimeRefinement's hooks
template<std::size_t dim>
class Stepper
{
public:
    struct Restored
    {
        double time = 0;
        int steps   = 0;
        std::optional<StepClock> clock{};
        std::optional<TimeRefinementState> split{};
    };

    void set(StepSpec const& spec);
    MKN_KUL_FN_SIG_RET StepSpec const& spec() const { return spec_; }
    MKN_KUL_FN_SIG_RET Stepping const& time() const { return stepping_; }
    MKN_KUL_FN_SIG_RET bool finished() const { return spec_.finished(spec_, stepping_); }

    // from time().start: the levels' dts and the split afresh, a restored clock continued if the
    //  spec resumes it; the first step's dt (time().dt)
    void start(auto& ops);
    // a level 0 step, the split made from split on the first; its dt
    template<typename Lattice>
    MKN_KUL_FN_SIG_RET double advance(Hierarchy<dim, Lattice> const& h, auto& ops,
                                      TimeRefinementOptions const& split);

    MKN_KUL_FN_SIG_RET StepClock clock_state() const;
    MKN_KUL_FN_SIG_RET std::optional<TimeRefinementState> split_state() const
    {
        return split_ ? std::optional{split_->state()} : std::nullopt;
    }
    void restore(Restored const& r);

private:
    template<typename Ops>
    struct Hooks;

    template<typename Ops>
    MKN_KUL_FN_SIG_RET static StableDt stable_(Hooks<Ops>& hooks);
    MKN_KUL_FN_SIG_RET double stable_dt_(std::size_t ln, double t, auto& ops);

    StepSpec spec_{};
    Stepping stepping_{};
    std::optional<TimeRefinement<dim>> split_;
    std::optional<StepClock> restored_clock_;
    std::optional<TimeRefinementState> restored_split_;
    int max_levels_ = 1;
    std::vector<int> time_ratios_{};
};
} // namespace damn::amr

namespace damn::amr::detail
{
MKN_KUL_FN_SIG_RET std::string at_level(std::size_t ln, double t);
} // namespace damn::amr::detail


namespace damn::amr
{
inline StepSpec constant_steps(double const dt, int const step_count)
{
    return {.mode = StepMode::constant, .dt = dt, .step_count = step_count};
}

inline StepSpec adaptive_steps(double const final_time, int const fine_level_substeps_max,
                               int const level0_dt_shrink_max)
{
    return {.mode                    = StepMode::adaptive,
            .final_time              = final_time,
            .fine_level_substeps_max = fine_level_substeps_max,
            .level0_dt_shrink_max    = level0_dt_shrink_max,
            .next_dt                 = steps::adaptive::next_dt,
            .level_dt                = steps::adaptive::level_dt,
            .end_of                  = steps::adaptive::end_of,
            .end_step                = steps::adaptive::end_step,
            .finished                = steps::adaptive::finished,
            .resumes                 = steps::adaptive::resumes};
}

template<std::size_t dim>
template<typename Ops>
struct Stepper<dim>::Hooks
{
    Stepper& self;
    Ops& ops;

    void advance(int const ln, Step const& step)
    {
        auto const l = static_cast<std::size_t>(ln);
        auto& s      = self.stepping_;
        s.substeps.resize(std::max(s.substeps.size(), l + 1));
        s.substeps[l].push_back(step.dt);
        s.level_steps.resize(std::max(s.level_steps.size(), l + 1));
        ++s.level_steps[l];
        ops.advance(ln, step);
    }
    double next_dt(int const ln, Step const& step)
    {
        return self.spec_.level_dt(
            self.spec_, self.stepping_,
            {static_cast<std::size_t>(ln), step, self.max_levels_, self.time_ratios_},
            stable_(*this));
    }
    double level_dt(int const ln, double const t, double const coarse_dt)
    {
        return next_dt(ln, {.t = t, .dt = 0, .coarse_t = t, .coarse_dt = coarse_dt});
    }
    void prepare_step(int const ln, double const t)
    {
        if constexpr (requires { ops.prepare_step(ln, t); })
            ops.prepare_step(ln, t);
    }
    void first_step(int const ln, double const t, double const ct, double const cdt)
    {
        auto const l = static_cast<std::size_t>(ln);
        auto& s      = self.stepping_;
        s.level_steps.resize(std::max(s.level_steps.size(), l + 1));
        s.level_steps[l] = 0; // SAMRAI counts a level's steps within the coarser level's step
        if constexpr (requires { ops.first_step(ln, t, ct, cdt); })
            ops.first_step(ln, t, ct, cdt);
    }
    void last_step(int const ln)
    {
        if constexpr (requires { ops.last_step(ln); })
            ops.last_step(ln);
    }
    void synchronize(int const ln, double const t)
    {
        if constexpr (requires { ops.synchronize(ln, t); })
            ops.synchronize(ln, t);
    }
    void after_step(int const ln, double const t, bool const last)
    {
        if constexpr (requires { ops.after_step(ln, t, last); })
            ops.after_step(ln, t, last);
    }
};

template<std::size_t dim>
void Stepper<dim>::set(StepSpec const& spec)
{
    spec_        = spec;
    stepping_    = Stepping{};
    stepping_.dt = spec.dt;
}

template<std::size_t dim>
void Stepper<dim>::start(auto& ops)
{
    auto& s = stepping_;
    s.level_dts.clear();
    s.first_level0_dt = -1;
    split_.reset();
    s.t = s.start;
    if (restored_clock_ and spec_.resumes(spec_, *restored_clock_))
    {
        s.clock_start     = restored_clock_->start;
        s.clock_steps     = restored_clock_->steps;
        s.compensation    = restored_clock_->compensation;
        s.first_level0_dt = restored_clock_->first_level0_dt;
    }
    else
    {
        s.clock_start  = s.t;
        s.clock_steps  = 0;
        s.compensation = 0;
        restored_split_.reset(); // its levels' dt bounds are the old steps'
    }
    restored_clock_.reset();
    Hooks<std::remove_reference_t<decltype(ops)>> hooks{*this, ops};
    s.dt = spec_.next_dt(spec_, s, stable_(hooks));
}

template<std::size_t dim>
template<typename Lattice>
double Stepper<dim>::advance(Hierarchy<dim, Lattice> const& h, auto& ops,
                             TimeRefinementOptions const& split)
{
    auto& s     = stepping_;
    max_levels_ = h.max_levels;
    time_ratios_.assign(static_cast<std::size_t>(std::max(max_levels_, 1)),
                        split.time_ratio > 0 ? split.time_ratio : h.ratio);
    for (std::size_t l = 0; l < std::min(time_ratios_.size(), split.time_ratios.size()); ++l)
        if (split.time_ratios[l] > 0)
            time_ratios_[l] = split.time_ratios[l];
    Hooks<std::remove_reference_t<decltype(ops)>> hooks{*this, ops};
    s.dt = spec_.next_dt(spec_, s, stable_(hooks));
    if (!(s.dt > 0))
        throw std::runtime_error("damn::amr::Stepper: a zero-length step"
                                 + detail::at_level(0, s.t));
    if (!split_)
    {
        split_.emplace(split);
        if (restored_split_)
            split_->restore(*restored_split_);
        restored_split_.reset();
    }
    s.substeps.clear();
    double const end = spec_.end_of(s);
    split_->advance_to(h, hooks, s.t, end);
    spec_.end_step(s, end);
    ++s.steps;
    ++s.steps_taken;
    return s.dt;
}

template<std::size_t dim>
StepClock Stepper<dim>::clock_state() const
{
    return {.mode            = spec_.mode,
            .dt              = stepping_.dt,
            .start           = stepping_.clock_start,
            .steps           = stepping_.clock_steps,
            .compensation    = stepping_.compensation,
            .first_level0_dt = stepping_.first_level0_dt};
}

template<std::size_t dim>
void Stepper<dim>::restore(Restored const& r)
{
    stepping_.start       = r.time;
    stepping_.t           = r.time;
    stepping_.steps       = r.steps;
    stepping_.steps_taken = 0;
    restored_clock_       = r.clock;
    restored_split_       = r.split;
}

template<std::size_t dim>
template<typename Ops>
StableDt Stepper<dim>::stable_(Hooks<Ops>& hooks)
{
    return {&hooks, [](void* p, std::size_t const ln, double const t) {
                auto& h = *static_cast<Hooks<Ops>*>(p);
                return h.self.stable_dt_(ln, t, h.ops);
            }};
}

template<std::size_t dim>
double Stepper<dim>::stable_dt_(std::size_t const ln, double const t, auto& ops)
{
    auto& s   = stepping_;
    double dt = 0;
    if constexpr (requires { ops.bound(ln); })
        dt = ops.bound(ln);
    else
        throw std::runtime_error("damn::amr::Stepper: adaptive steps need the ops' bound(ln)");
    if (!(dt > 0) or !std::isfinite(dt))
        throw std::runtime_error("damn::amr::Stepper: no finite stable dt"
                                 + detail::at_level(ln, t));
    if (s.level_dts.size() <= ln)
        s.level_dts.resize(ln + 1, -1);
    auto const too_small
        = [&](auto const limit_name, int const limit, auto const& than, double const reference) {
              std::ostringstream ss;
              ss << std::setprecision(17) << "damn::amr::Stepper: stable dt"
                 << detail::at_level(ln, t) << " is " << dt << ", more than " << limit_name << " = "
                 << limit << " times smaller than " << than << " (" << reference << ")";
              return std::runtime_error(ss.str());
          };
    if (ln == 0)
    {
        if (s.first_level0_dt < 0)
            s.first_level0_dt = dt;
        else if (!(s.first_level0_dt <= spec_.level0_dt_shrink_max * dt))
            throw too_small("level0_dt_shrink_max", spec_.level0_dt_shrink_max, "the run's first",
                            s.first_level0_dt);
    }
    else if (auto const coarser = s.level_dts[ln - 1];
             !(coarser <= spec_.fine_level_substeps_max * dt))
        throw too_small("fine_level_substeps_max", spec_.fine_level_substeps_max,
                        "on level " + std::to_string(ln - 1), coarser);
    return s.level_dts[ln] = dt;
}
} // namespace damn::amr


namespace damn::amr::steps::constant
{
inline double next_dt(StepSpec const& spec, Stepping const&, StableDt const&)
{
    return spec.dt;
}

inline double level_dt(StepSpec const& spec, Stepping& s, LevelStepAt const& at, StableDt const&)
{
    if (s.level_dts.empty())
    {
        s.level_dts.push_back(spec.dt);
        for (int l = 1; l < at.max_levels; ++l)
            s.level_dts.push_back(s.level_dts.back()
                                  / at.time_ratios.at(static_cast<std::size_t>(l)));
    }
    return s.level_dts.at(at.ln);
}

inline double end_of(Stepping const& s)
{
    return s.clock_start + static_cast<double>(s.clock_steps + 1) * s.dt;
}

inline void end_step(Stepping& s, double const end)
{
    ++s.clock_steps;
    s.t = end;
}

inline bool finished(StepSpec const& spec, Stepping const& s)
{
    return s.steps_taken >= spec.step_count;
}

inline bool resumes(StepSpec const& spec, StepClock const& saved)
{
    return saved.mode == StepMode::constant and saved.dt == spec.dt;
}
} // namespace damn::amr::steps::constant

namespace damn::amr::steps::adaptive
{
inline double next_dt(StepSpec const& spec, Stepping const& s, StableDt const& stable)
{
    return std::min(stable(0, s.t), spec.final_time - s.t + s.compensation);
}

inline double level_dt(StepSpec const&, Stepping&, LevelStepAt const& at, StableDt const& stable)
{
    if (at.ln == 0)
        return at.step.dt;
    return std::min(at.step.coarse_dt, stable(at.ln, at.step.t + at.step.dt));
}

inline double end_of(Stepping const& s)
{
    return s.t + (s.dt - s.compensation);
}

inline void end_step(Stepping& s, double const end)
{
    ++s.clock_steps;
    s.compensation = (end - s.t) - (s.dt - s.compensation);
    s.t            = end;
}

inline bool finished(StepSpec const& spec, Stepping const& s)
{
    return !(s.t < spec.final_time);
}

inline bool resumes(StepSpec const&, StepClock const& saved)
{
    return saved.mode == StepMode::adaptive;
}
} // namespace damn::amr::steps::adaptive


namespace damn::amr::detail
{
inline std::string at_level(std::size_t const ln, double const t)
{
    std::ostringstream ss;
    ss << std::setprecision(17) << " on level " << ln << " at t = " << t;
    return ss.str();
}
} // namespace damn::amr::detail

#endif // DAMN_AMR_STEPPER_HPP
