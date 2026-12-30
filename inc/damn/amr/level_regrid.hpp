#ifndef DAMN_AMR_LEVEL_REGRID_HPP
#define DAMN_AMR_LEVEL_REGRID_HPP

// a level's data to its new boxes (damn/amr/regrid.hpp), its patches' tiled fields moved on leased
//  untiled temporaries (doc/amr/leases.md), the new patches then settled in their level's sets
//  (PatchStorage::settle): doc/amr/regrid.md#a-level-regridded

#include "damn/amr/leases.hpp"
#include "damn/amr/regrid.hpp"
#include "damn/amr/untiled.hpp"

#include <initializer_list>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace damn::amr
{
// one of a level's sets (a cluster's) at a regrid: its new patches made there, or in apart when
//  they did not fit
template<typename Sets>
struct RegridSettle
{
    std::shared_ptr<Sets> sets, apart;
};

// a regrid's new patches made (make) in their cluster's sets, or apart: the regrid frees the
//  dropped patches' slots in each sets and takes its apart in
template<typename Make, typename Sets>
struct RegridMake
{
    Make make;
    std::vector<RegridSettle<Sets>> settles;
    auto operator()(auto const& p) const { return make(p); }
};

// ld regridded by map (regrid), the old patches leased to read, each new one leased to fill as
//  made and written back after; a RegridMake's patches then settled
auto regrid_level(auto const& map, auto&& ld, auto const& make);

} // namespace damn::amr

namespace damn::amr::detail
{
// as regrid_level, through regrid(map, ld, make): damn::amr's or damn::mpi's
auto regrid_level(auto const& map, auto&& ld, auto const& make, auto&& regrid);
void settle(auto& ld, auto const& make);
template<typename Make, typename Sets>
void settle(auto& ld, RegridMake<Make, Sets> const& make);
} // namespace damn::amr::detail

namespace damn::amr
{
auto regrid_level(auto const& map, auto&& ld, auto const& make)
{
    return detail::regrid_level(map, std::move(ld), make, [](auto const& m, auto&& l, auto&& mk) {
        return damn::amr::regrid(m, std::move(l), mk);
    });
}

} // namespace damn::amr

namespace damn::amr::detail
{
auto regrid_level(auto const& map, auto&& ld, auto const& make, auto&& regrid)
{
    auto const made = [&](auto const& p) {
        auto patch = make(p);
        damn::amr::lease_all(*patch, Lease::fill);
        return patch;
    };
    auto out = [&] {
        try
        {
            for (auto& patch : ld.data)
                damn::amr::lease_all(*patch, Lease::read);
            return regrid(map, std::move(ld), made);
        }
        catch (...) // the old patches not taken released: none left leased
        {
            damn::amr::release(ld);
            throw;
        }
    }();
    damn::amr::release(out);
    detail::settle(out, make);
    return out;
}

void settle(auto&, auto const&) {}

template<typename Make, typename Sets>
void settle(auto& ld, RegridMake<Make, Sets> const& make)
{
    using Patch_t = std::remove_cvref_t<decltype(*ld.data[0])>;
    // the patches by their sets, once: each settle sees its sets' and apart's alone
    std::unordered_map<void const*, std::vector<Patch_t*>> of;
    for (auto& patch : ld.data)
        of[patch->binding_.sets.get()].push_back(patch.get());
    std::vector<Patch_t*> group;
    for (auto const& s : make.settles)
    {
        group.clear();
        for (void const* const key :
             {static_cast<void const*>(s.sets.get()), static_cast<void const*>(s.apart.get())})
            if (auto const it = of.find(key); key and it != of.end())
                group.insert(group.end(), it->second.begin(), it->second.end());
        Patch_t::Storage::settle(group, s.sets, s.apart);
    }
}

} // namespace damn::amr::detail

#endif // DAMN_AMR_LEVEL_REGRID_HPP
