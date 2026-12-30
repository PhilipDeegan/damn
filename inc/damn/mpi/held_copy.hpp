#ifndef DAMN_MPI_HELD_COPY_HPP
#define DAMN_MPI_HELD_COPY_HPP

// a level's copy held over a step's stages, some patches at a time: each patch's values taken at
//  its done (Copy::release_at_done), each destination completed apart (wait), on a lane of its
//  own. Host resources only: doc/mpi/held_copy.md

// IWYU pragma: no_forward_declare damn::amr::cartesian::Hierarchy

#include "damn/amr/cartesian/hierarchy.hpp"
#include "damn/amr/leases.hpp"
#include "damn/amr/level_data.hpp"
#include "damn/amr/neighbours.hpp"
#include "damn/amr/untiled.hpp"

#include "damn/comm/comm.hpp"
#include "damn/mpi/copy.hpp"
#include "damn/mpi/outbox.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::mpi
{
class HeldCopy
{
public:
    virtual ~HeldCopy() = default;

    // the patches' (local indices) sources final: their values taken, the patches free after but
    //  as destinations of a reduction (sums, maxima: wait reduces onto their values then)
    virtual void done(std::span<std::size_t const> patches) = 0;
    // the patches written by the copy (throws if one of them, or a local source of one, is not
    //  done)
    virtual void wait(std::span<std::size_t const> patches) = 0;
    // wait(patches) would not wait: their sources done here, their messages in (polled for)
    MKN_KUL_FN_SIG_RET virtual bool ready(std::span<std::size_t const> patches) = 0;
    // every patch done (now, if not yet), every destination written
    virtual void finish() = 0;
};

// level ln's copy (how) of pairs in ld, by access, held on lane; the pairs, access and level
//  outlive it
template<std::size_t dim>
std::unique_ptr<HeldCopy> held_copy(amr::cartesian::Hierarchy<dim>& h, std::size_t ln, auto how,
                                    std::vector<amr::ResourcePair> const& pairs, auto const& access,
                                    auto& ld, Lane lane);
} // namespace damn::mpi

namespace damn::mpi::detail
{
// the Copy that held_copy's arguments make
template<typename How, typename Access, typename LD>
using mpi_copy_t
    = decltype(Copy{std::declval<How>(), std::declval<damn::amr::Neighbours<LD::dimension>&>(),
                    std::declval<std::vector<damn::amr::ResourcePair> const&>(),
                    std::declval<LD&>(), std::declval<Access const&>(), damn::comm::world(),
                    Lane::level});

// the pairs, access and level outlive it (the client's)
template<typename How, typename Access, typename LD>
class Held final : public HeldCopy
{
public:
    Held(How how, damn::amr::Neighbours<LD::dimension>& n,
         std::vector<damn::amr::ResourcePair> const& pairs, Access const& access, LD& ld,
         Lane lane);

    void done(std::span<std::size_t const> patches) override;
    void wait(std::span<std::size_t const> patches) override;
    bool ready(std::span<std::size_t const> patches) override;
    void finish() override;

private:
    // tiled fields: a patch leased only while the copy reads it (done) or writes it (wait,
    //  finish), nothing held between: the level's other operations lease and release its patches
    void write_(std::span<std::size_t const> patches, bool finish);

    LD& ld_;
    std::vector<std::string> dst_{}, src_{};
    std::vector<std::uint8_t> done_{}, written_{};
    std::vector<std::size_t> rest_{}; // wait's and finish's patches
    std::optional<mpi_copy_t<How, Access, LD>> copy_{};
};

} // namespace damn::mpi::detail

namespace damn::mpi
{
template<std::size_t dim>
std::unique_ptr<HeldCopy> held_copy(amr::cartesian::Hierarchy<dim>& h, std::size_t const ln,
                                    auto const how, std::vector<amr::ResourcePair> const& pairs,
                                    auto const& access, auto& ld, Lane const lane)
{
    using Held_t = detail::Held<std::decay_t<decltype(how)>, std::decay_t<decltype(access)>,
                                std::decay_t<decltype(ld)>>;
    return std::make_unique<Held_t>(how, h.levels[ln].links.neighbours, pairs, access, ld, lane);
}
} // namespace damn::mpi

namespace damn::mpi::detail
{
template<typename How, typename Access, typename LD>
Held<How, Access, LD>::Held(How const how, damn::amr::Neighbours<LD::dimension>& n,
                            std::vector<damn::amr::ResourcePair> const& pairs, Access const& access,
                            LD& ld, Lane const lane)
    : ld_{ld}
    , done_(damn::amr::size(ld), 0)
    , written_(damn::amr::size(ld), 0)
{
    for (auto const& r : pairs)
        dst_.push_back(r.dst), src_.push_back(r.src);
    { // planned on every patch's resources (tiled: temporaries), read only: none written back
        damn::amr::Leases plan;
        plan.add(ld, dst_, damn::amr::Lease::read);
        plan.add(ld, src_, damn::amr::Lease::read);
        copy_.emplace(how, n, pairs, ld, access, damn::comm::world(), lane);
    }
    copy_->release_at_done();
}

template<typename How, typename Access, typename LD>
void Held<How, Access, LD>::done(std::span<std::size_t const> const patches)
{
    // as the copy reads them: sums' tiles summed, nothing written back
    auto constexpr read = damn::amr::lease_of<How>() == damn::amr::Lease::sum
                              ? damn::amr::Lease::read_summed
                              : damn::amr::Lease::read;
    try
    {
        damn::amr::lease_patches(ld_, patches, dst_, read);
        damn::amr::lease_patches(ld_, patches, src_, read);
        for (auto const i : patches)
        {
            copy_->done(i);
            done_[i] = 1;
        }
    }
    catch (...)
    {
        damn::amr::release_patches(ld_, patches);
        throw;
    }
    damn::amr::release_patches(ld_, patches);
}

template<typename How, typename Access, typename LD>
void Held<How, Access, LD>::wait(std::span<std::size_t const> const patches)
{
    rest_.clear(); // a written one not again: a sum would add twice
    for (auto const d : patches)
        if (!written_[d])
            rest_.push_back(d);
    for (auto const d : rest_) // before any lease: none written back unwritten
        if (!copy_->can_wait(d))
            throw std::runtime_error("damn held copy: patch " + std::to_string(d)
                                     + (done_[d] ? " has a source not done" : " is not done"));
    write_(rest_, false);
}

template<typename How, typename Access, typename LD>
bool Held<How, Access, LD>::ready(std::span<std::size_t const> const patches)
{
    copy_->poll();
    return std::ranges::all_of(patches, [&](auto const d) {
        return written_[d] or (copy_->can_wait(d) and copy_->ready(d));
    });
}

template<typename How, typename Access, typename LD>
void Held<How, Access, LD>::finish()
{
    rest_.clear();
    for (std::size_t i = 0; i < done_.size(); ++i)
        if (!done_[i])
            rest_.push_back(i);
    done(rest_);
    rest_.clear();
    for (std::size_t i = 0; i < written_.size(); ++i)
        if (!written_[i])
            rest_.push_back(i);
    write_(rest_, true);
}

template<typename How, typename Access, typename LD>
void Held<How, Access, LD>::write_(std::span<std::size_t const> const patches, bool const finish)
{
    damn::amr::lease_patches(ld_, patches, dst_, damn::amr::lease_of<How>());
    try
    {
        if (finish)
            copy_->finish();
        else
            for (auto const d : patches)
                copy_->wait(d);
    }
    catch (...)
    {
        damn::amr::release_patches(ld_, patches);
        throw;
    }
    damn::amr::release_patches(ld_, patches);
    for (auto const d : patches)
        written_[d] = 1;
}

} // namespace damn::mpi::detail

#endif // DAMN_MPI_HELD_COPY_HPP
