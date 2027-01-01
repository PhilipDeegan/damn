#ifndef DAMN_AMR_LEASES_HPP
#define DAMN_AMR_LEASES_HPP

// tiled fields: damn's schedules work on leased untiled temporaries, a level's box copies
//  collected over its patches and run at once (one launch on the GPU): doc/amr/leases.md.
//  Untiled patches lease nothing. A patch's grids come from its for_each_field_grid (found with
//  the patch type)

#include "damn/core/data/grid/field_tiles.hpp"

#include "damn/amr/copy_dao.hpp"
#include "damn/amr/untiled.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::amr
{
// tiled fields come with untiled temporaries for whole patch operations
template<typename Patch>
concept TiledFieldsPatch = requires {
    typename std::decay_t<Patch>::Grid_t;
    typename std::decay_t<Patch>::Untiled_t;
} and damn::core::TiledField<typename std::decay_t<Patch>::Grid_t>;

// the field type a patch's field resources hold: its grids, its storage (an untiled hybrid patch's
//  views of its level's sets), a tiled patch's leased untiled temporaries
template<typename Patch>
struct resource_field
{
    using type = Patch::Grid_t;
};
template<typename Patch>
    requires(requires { typename Patch::Storage_t; } and !TiledFieldsPatch<Patch>)
struct resource_field<Patch>
{
    using type = Patch::Storage_t;
};
template<TiledFieldsPatch Patch>
struct resource_field<Patch>
{
    using type = Patch::Untiled_t::field_type;
};
template<typename Patch>
using resource_field_t = resource_field<Patch>::type;

// a level data's patches' named fields leased, then released (no patch: nothing)
void lease(auto& ld, std::vector<std::string> const& names, Lease how);
void release(auto& ld);
// those of some of its patches (local indices): a copy held over a step's stages
void lease_patches(auto& ld, std::span<std::size_t const> patches,
                   std::vector<std::string> const& names, Lease how);
void release_patches(auto& ld, std::span<std::size_t const> patches);
// every tiled field of a patch leased (a regrid moves them all)
void lease_all(auto& patch, Lease how);

// the lease a copy operation writes its destinations with: sums add, the others fill
template<typename How>
MKN_KUL_FN_SIG_RET constexpr Lease lease_of();

// the leases of one operation, released when it ends (an exception too)
class Leases
{
public:
    Leases()                         = default;
    Leases(Leases const&)            = delete;
    Leases& operator=(Leases const&) = delete;
    ~Leases();

    template<typename LD>
    void add(LD& ld, std::vector<std::string> const& names, Lease how);

private:
    // a level's release, any model's (a refine leases levels of two patch types): at most four
    //  levels' per operation, held in place
    struct Release
    {
        void (*fn)(void*);
        void* ld;
    };
    std::array<Release, 4> releases_{};
    std::size_t n_ = 0;
};

} // namespace damn::amr

namespace damn::amr::detail
{
void lease_each(auto& ld, auto& first, auto const& patches, std::vector<std::string> const& names,
                Lease how);
void lease_level(auto& ld, TiledFieldsPatch auto& first, std::vector<std::string> const& names,
                 Lease how);
void lease_level(auto& ld, auto& first, std::vector<std::string> const& names, Lease how);
void release_level(auto& ld, TiledFieldsPatch auto& first);
void release_level(auto& ld, auto& first);
void lease_patches(auto& ld, TiledFieldsPatch auto& first, std::span<std::size_t const> patches,
                   std::vector<std::string> const& names, Lease how);
void lease_patches(auto& ld, auto& first, std::span<std::size_t const> patches,
                   std::vector<std::string> const& names, Lease how);
void release_patches(auto& ld, TiledFieldsPatch auto& first, std::span<std::size_t const> patches);
void release_patches(auto& ld, auto& first, std::span<std::size_t const> patches);
void lease_all(TiledFieldsPatch auto& patch, Lease how);
void lease_all(auto& patch, Lease how);
} // namespace damn::amr::detail

namespace damn::amr
{



void lease(auto& ld, std::vector<std::string> const& names, Lease const how)
{
    if (ld.data.empty())
        return;
    detail::lease_level(ld, *ld.data[0], names, how);
}

void release(auto& ld)
{
    if (ld.data.empty())
        return;
    detail::release_level(ld, *ld.data[0]);
}

void lease_patches(auto& ld, std::span<std::size_t const> const patches,
                   std::vector<std::string> const& names, Lease const how)
{
    if (ld.data.empty() or patches.empty())
        return;
    detail::lease_patches(ld, *ld.data[0], patches, names, how);
}

void release_patches(auto& ld, std::span<std::size_t const> const patches)
{
    if (ld.data.empty() or patches.empty())
        return;
    detail::release_patches(ld, *ld.data[0], patches);
}

void lease_all(auto& patch, Lease const how)
{
    detail::lease_all(patch, how);
}

template<typename How>
constexpr Lease lease_of()
{
    if constexpr (std::is_same_v<How, std::decay_t<decltype(damn::amr::sum_borders)>>)
        return Lease::sum;
    return Lease::fill;
}

inline Leases::~Leases()
{
    for (std::size_t i = 0; i < n_; ++i)
        releases_[i].fn(releases_[i].ld);
}

template<typename LD>
void Leases::add(LD& ld, std::vector<std::string> const& names, Lease const how)
{
    if (n_ == releases_.size())
        throw std::logic_error("damn::amr::Leases: more than four leases");
    lease(ld, names, how);
    releases_[n_++] = {[](void* l) { release(*static_cast<LD*>(l)); }, std::addressof(ld)};
}

} // namespace damn::amr

namespace damn::amr::detail
{
// the patches' named fields leased, the copies into their temporaries run; one that throws, in
//  the leases or the copies, drops this call's leases (none written back, their copies discarded)
void lease_each(auto& ld, auto& first, auto const& patches, std::vector<std::string> const& names,
                Lease const how)
{
    auto& copies = std::decay_t<decltype(first)>::Untiled_t::copies();
    for (auto const i : patches)
        ld.data[i]->untiled.mark();
    try
    {
        for (auto const i : patches)
        {
            auto& patch = ld.data[i];
            for_each_field_grid(*patch, [&](std::string_view const name, auto& grid) {
                if (std::find(names.begin(), names.end(), name) != names.end())
                    patch->untiled.lease(name, grid, patch->layout, how, copies);
            });
        }
        copies.run();
    }
    catch (...)
    {
        copies.discard();
        for (auto const i : patches)
            ld.data[i]->untiled.drop_since_mark();
        throw;
    }
}

void lease_level(auto& ld, TiledFieldsPatch auto& first, std::vector<std::string> const& names,
                 Lease const how)
{
    lease_each(ld, first, std::views::iota(std::size_t{0}, ld.data.size()), names, how);
}

void lease_level(auto&, auto&, std::vector<std::string> const&, Lease) {}

void release_level(auto& ld, TiledFieldsPatch auto& first)
{
    auto& copies = std::decay_t<decltype(first)>::Untiled_t::copies();
    for (auto& patch : ld.data)
        patch->untiled.release(copies);
    copies.run();
}

void release_level(auto&, auto&) {}

void lease_patches(auto& ld, TiledFieldsPatch auto& first,
                   std::span<std::size_t const> const patches,
                   std::vector<std::string> const& names, Lease const how)
{
    lease_each(ld, first, patches, names, how);
}

void lease_patches(auto&, auto&, std::span<std::size_t const>, std::vector<std::string> const&,
                   Lease)
{
}

void release_patches(auto& ld, TiledFieldsPatch auto& first,
                     std::span<std::size_t const> const patches)
{
    auto& copies = std::decay_t<decltype(first)>::Untiled_t::copies();
    for (auto const i : patches)
        ld.data[i]->untiled.release(copies);
    copies.run();
}

void release_patches(auto&, auto&, std::span<std::size_t const>) {}

void lease_all(TiledFieldsPatch auto& patch, Lease const how)
{
    auto& copies = std::decay_t<decltype(patch)>::Untiled_t::copies();
    patch.untiled.mark();
    try
    {
        for_each_field_grid(patch, [&](std::string_view const name, auto& grid) {
            patch.untiled.lease(name, grid, patch.layout, how, copies);
        });
        copies.run();
    }
    catch (...)
    {
        copies.discard();
        patch.untiled.drop_since_mark();
        throw;
    }
}

void lease_all(auto&, Lease) {}

} // namespace damn::amr::detail

#endif // DAMN_AMR_LEASES_HPP
