#ifndef DAMN_AMR_PATCH_STORAGE_HPP
#define DAMN_AMR_PATCH_STORAGE_HPP

// a model's patch fields over the patch's slices of its level's sets (LevelSets), whatever the
//  model: doc/amr/level_sets.md

#include "damn/amr/level_sets.hpp"
#include "damn/amr/level_sets_resolver.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::amr
{
template<typename Scalar>
struct SetSpec;

// opts: what its level's sets are laid out for; Types: a model's types (its Layout_t, Grid_t,
//  Field_t), Qty its scalar quantities, Stores its per patch stores (LevelSets)
template<LevelSetsOptions opts, typename Types, typename Qty, SlotStore... Stores>
struct PatchStorage
{
    using Layout_t = Types::Layout_t;
    using Grid_t   = Types::Grid_t;
    using Field_t  = Types::Field_t;

    // a field's storage, over its slice: a view (untiled), a tile set over it (tiled: its tiles
    //  one after another in the slice)
    static constexpr bool tiled = opts.tiled;
    using Storage_t             = std::conditional_t<tiled, Grid_t, Field_t>;

    // the level's sets a patch is laid out in (its per patch stores too), and its place there
    using Sets_t = LevelSets<opts, Qty, Stores...>;
    struct Binding
    {
        std::shared_ptr<Sets_t> sets;
        std::size_t index = 0;
    };

    // sets laid out on these patches' layouts (a level's local patches, in its order), their per
    //  patch stores these
    static std::shared_ptr<Sets_t> make_sets(std::vector<SetSpec<Qty>> specs,
                                             std::vector<Layout_t> const& layouts, Stores... stores)
    {
        auto sets = std::make_shared<Sets_t>(std::move(specs), std::move(stores)...);
        sets->layout(layouts);
        return sets;
    }

    // the set's field named field on the patch bound by binding, its storage named view_name (a
    //  view's own name, as setBuffer checks)
    static Storage_t store(Binding const& binding, Layout_t const& layout, std::string const& field,
                           std::string const& view_name, Qty const qty)
        requires(tiled)
    {
        auto const slice = binding.sets->slice(field, binding.index);
        return Storage_t{view_name, layout, qty, typename Grid_t::Memory{slice.data, slice.size}};
    }
    static Storage_t store(Binding const& binding, Layout_t const& layout, std::string const& field,
                           std::string const& view_name, Qty const qty)
        requires(!tiled)
    {
        auto const slice = binding.sets->slice(field, binding.index);
        return Storage_t{view_name, qty, slice.data, alloc_shape(layout, qty)};
    }

    // storage made by store() over its field's slice on the patch bound by binding, where the
    //  sets lay it out now (they moved its values): in place, its address kept (grid tables)
    static void restore(Storage_t& storage, Binding const& binding, Layout_t const& layout,
                        std::string const& field)
        requires(tiled)
    {
        auto const slice = binding.sets->slice(field, binding.index);
        auto const name  = storage.name();
        auto const qty   = storage.physicalQuantity();
        static_assert(std::is_nothrow_move_constructible_v<Storage_t>);
        Storage_t fresh{name, layout, qty, typename Grid_t::Memory{slice.data, slice.size}};
        // std::addressof: the grid's operator& gives its field's address
        std::destroy_at(std::addressof(storage));
        std::construct_at(std::addressof(storage), std::move(fresh));
    }
    static void restore(Storage_t& storage, Binding const& binding, Layout_t const&,
                        std::string const& field)
        requires(!tiled)
    {
        storage.setData(binding.sets->slice(field, binding.index).data);
    }

    // a level's patches after a regrid (patches: its unique_ptrs), for one of its sets (a
    //  cluster's): the slots of sets no patch is at any more freed (the dropped patches', their
    //  slices read by the regrid until now), the patches made in apart (they did not fit) taken
    //  in, their values and stores with them (packed if they do not fit the free space), its
    //  patches then bound where their slices are (doc/amr/level_sets.md)
    static void settle(auto& patches, std::shared_ptr<Sets_t> const& sets,
                       std::shared_ptr<Sets_t> const& apart)
    {
        if (!sets)
            return;
        std::vector<bool> kept(sets->slots(), false);
        for (auto const& patch : patches)
            if (patch->binding_.sets == sets)
                kept[patch->binding_.index] = true;
        for (std::size_t slot = 0; slot < kept.size(); ++slot)
            if (sets->used(slot) and !kept[slot])
                sets->free(slot);

        if (!apart)
            return;
        std::vector<std::size_t> from;
        std::vector<Binding*> bound;
        for (auto& patch : patches)
            if (patch->binding_.sets == apart)
            {
                from.push_back(patch->binding_.index);
                bound.push_back(&patch->binding_);
            }
        auto const slots = sets->take(*apart, from);
        for (std::size_t i = 0; i < slots.size(); ++i)
            *bound[i] = Binding{sets, slots[i]};
        for (auto& patch : patches)
            if (patch->binding_.sets == sets)
                patch->bind();
    }
};

} // namespace damn::amr

#endif // DAMN_AMR_PATCH_STORAGE_HPP
