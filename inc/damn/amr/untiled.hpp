#ifndef DAMN_AMR_UNTILED_HPP
#define DAMN_AMR_UNTILED_HPP

// untiled temporaries of a patch's tiled fields, for what works on whole patches (damn's
//  schedules): doc/amr/untiled.md
// a lease sets every value of its temporary, nothing carries over from an earlier use (no NaN
//  into a sum)

#include "damn/core/data/grid/box_copies.hpp"
#include "damn/core/data/grid/field_tiles.hpp"
#include "damn/core/data/grid/patch_layout.hpp"

#include "damn/amr/field_resource.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::amr
{
// read_summed: sum's values (its tiles summed), not written back
enum class Lease : std::uint8_t { read, fill, sum, read_summed };

template<typename Tiled>
class Untiled
{
public:
    using grid_type  = Tiled::grid_type;      // owns a temporary's memory: the pool only
    using field_type = grid_type::field_type; // a view of it: what leases hand out
    using pq_type    = Tiled::physical_quantity_type;

    // the box copies a level's leases and releases are collected in, run once per level
    static auto& copies()
    {
        return damn::core::box_copies<Tiled::alloc_mode, Tiled::dimension,
                                      typename field_type::value_type>();
    }

    field_type& lease(std::string_view const name, Tiled& tiled, auto const& layout,
                      Lease const how)
    {
        auto const before = n_active_;
        try
        {
            field_type* leased = nullptr;
            copies().run([&](auto& c) { leased = &lease(name, tiled, layout, how, c); });
            return *leased;
        }
        catch (...)
        {
            drop_to_(before);
            throw;
        }
    }

    // the temporary's values once copies run
    field_type& lease(std::string_view const name, Tiled& tiled, auto const& layout,
                      Lease const how, auto& copies)
    {
        if (auto* const leased = find(name))
            return *leased; // leased once for this operation (a name both src and dst)

        auto const pq = tiled.physicalQuantity();
        auto& pool    = pools_[pq];
        auto& used    = used_[pq];
        if (used == pool.size())
            pool.push_back(std::make_unique<grid_type>(std::string{name}, layout, pq));
        auto& tmp = **pool[used]; // the grid's view, no reallocation

        // active once whole: a throw before leaves the pool slot free, its copies the caller's
        //  to discard
        if (how == Lease::sum or how == Lease::read_summed)
            damn::core::summed_into(copies, tmp, tiled);
        else
            damn::core::owned_into(copies, tmp, tiled);
        if (n_active_ == active_.size())
            active_.emplace_back();
        auto& a      = active_[n_active_];
        a.name       = name; // the kept string's storage
        a.tiled      = std::addressof(tiled);
        a.tmp        = std::addressof(tmp);
        a.pq         = pq;
        a.write_back = how == Lease::fill or how == Lease::sum;
        ++used;
        ++n_active_;
        return tmp;
    }

    field_type* find(std::string_view const name) const
    {
        for (std::size_t i = 0; i < n_active_; ++i)
            if (active_[i].name == name)
                return active_[i].tmp;
        return nullptr;
    }

    MKN_KUL_FN_SIG_RET bool leased() const { return n_active_ > 0; }

    void release()
    {
        copies().run([&](auto& c) { release(c); });
    }

    // the leases since mark() dropped, none written back (a level's leases that failed partway),
    //  their temporaries free for the next lease: their copies run or discarded first
    void mark() { marked_ = n_active_; }
    void drop_since_mark() { drop_to_(marked_); }

    // the temporaries are reused by the next lease: run copies before it
    void release(auto& copies)
    {
        for (std::size_t i = 0; i < n_active_; ++i)
            if (auto const& a = active_[i]; a.write_back)
                damn::core::into_tile_ghosts(copies, *a.tiled, *a.tmp);
        n_active_ = 0;
        for (auto& entry : used_) // the entries kept: leased again every step
            entry.second = 0;
    }

private:
    void drop_to_(std::size_t const n)
    {
        while (n_active_ > n)
            --used_[active_[--n_active_].pq];
    }

    struct Active
    {
        std::string name;
        Tiled* tiled    = nullptr;
        field_type* tmp = nullptr;
        pq_type pq{};
        bool write_back = false;
    };

    std::map<pq_type, std::vector<std::unique_ptr<grid_type>>> pools_;
    std::map<pq_type, std::size_t> used_;
    std::vector<Active> active_; // [0, n_active_): this operation's, the rest kept for reuse
    std::size_t n_active_ = 0;
    std::size_t marked_   = 0;
};

// a patch's untiled temporaries when its grids are tiled, else a placeholder that holds none
template<typename Grid_t>
struct NotTiled
{
    using field_type = Grid_t;
    Grid_t* find(std::string_view) const { return nullptr; }
    bool leased() const { return false; }
    void release() {}
};
template<typename Grid_t>
using UntiledFor_t = std::conditional_t<damn::core::is_field_tile_set_v<Grid_t>, Untiled<Grid_t>,
                                        NotTiled<Grid_t>>;

// fn(an untiled field of field's values): the field itself when it is not tiled, else a
//  temporary of its tiles' values, for an occasional whole patch read (diagnostics)
template<damn::core::TiledField Field>
void with_untiled(Field const& field, auto&& fn)
{
    using Grid_t      = typename Field::grid_type;
    auto const layout = damn::core::sub_layout(field()[0].layout(), field.box());
    Grid_t tmp{field.name(), layout, field.physicalQuantity()};
    Untiled<Field>::copies().run([&](auto& c) { damn::core::owned_into(c, *tmp, field); });
    fn(std::as_const(*tmp));
}
void with_untiled(auto const& field, auto&& fn)
    requires(!damn::core::TiledField<decltype(field)>)
{
    fn(field);
}

// fn(an untiled field of field's values) then those values back into field: a tiled field's
//  every tile ghost box (outer and inner ghosts), an untiled field is passed itself
template<damn::core::TiledField Field>
void modify_untiled(Field& field, auto&& fn)
{
    using Grid_t      = typename Field::grid_type;
    auto const layout = damn::core::sub_layout(field()[0].layout(), field.box());
    Grid_t tmp{field.name(), layout, field.physicalQuantity()};
    auto& copies = Untiled<Field>::copies();
    copies.run([&](auto& c) { damn::core::owned_into(c, *tmp, field); });
    fn(*tmp);
    copies.run([&](auto& c) { damn::core::into_tile_ghosts(c, field, *tmp); });
}
void modify_untiled(auto& field, auto&& fn)
    requires(!damn::core::TiledField<decltype(field)>)
{
    fn(field);
}

// fn(name, the field resource damn sees for a patch's grid): a tiled grid's leased untiled
//  temporary (none outside a lease), an untiled grid itself
template<std::uint32_t gw>
void field_resource_for(auto const& untiled, std::string_view const name,
                        damn::core::TiledField auto&, auto&& fn)
{
    using Field_t = typename std::decay_t<decltype(untiled)>::field_type;
    auto r        = FieldResource<Field_t, gw>{untiled.find(name)};
    fn(name, r);
}
template<std::uint32_t gw>
void field_resource_for(auto const&, std::string_view const name, auto& grid, auto&& fn)
    requires(!damn::core::TiledField<decltype(grid)>)
{
    auto r = field_resource<gw>(grid);
    fn(name, r);
}

// fn(std::array{&rx, &ry, &rz}): field resources over a vector's three component grids, untiled
//  (tiled ones: copies of their tiles, written back into every tile ghost box after fn)
template<std::uint32_t gw>
void with_untiled_resources(auto& grids, auto&& fn)
{
    modify_untiled(grids[0], [&](auto& x) {
        modify_untiled(grids[1], [&](auto& y) {
            modify_untiled(grids[2], [&](auto& z) {
                auto rx = field_resource<gw>(x);
                auto ry = field_resource<gw>(y);
                auto rz = field_resource<gw>(z);
                fn(std::array{&rx, &ry, &rz});
            });
        });
    });
}

} // namespace damn::amr

#endif // DAMN_AMR_UNTILED_HPP
