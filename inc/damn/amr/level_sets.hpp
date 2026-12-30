#ifndef DAMN_AMR_LEVEL_SETS_HPP
#define DAMN_AMR_LEVEL_SETS_HPP

// a model's sets on a level: an arena per set, every field's region laid out as its centering's
//  layout (each patch's place: LevelSetsResolver per case), the same in every field of the
//  centering whatever its set or quantity; and the stores a model keeps per patch beside them
//  (its particle arrays), slot for slot: doc/amr/level_sets.md


#include "damn/core/data/grid/patch_layout.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/geometry/box.hpp"

#include "damn/amr/level_arena.hpp"
#include "damn/amr/level_sets_resolver.hpp"
#include "damn/amr/set_spec.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace damn::amr
{
// a store a model keeps per patch beside its fields, slot for slot (its particle arrays): the
//  slots there are, a slot's freed, and patches taken in from another store at slots from, to
//  slots to. take does not throw: it moves arrays between slots there are (resized before), the
//  sets' values already moved
template<typename Store>
concept SlotStore = requires(Store& s, std::vector<std::size_t> const& slots) {
    s.resize(std::size_t{});
    s.free(std::size_t{});
    s.take(s, slots, slots);
};

// opts: what the sets are laid out for (LevelSetsOptions, through LevelSetsResolver what its
//  patches lay out); Scalar: the fields' quantities, their centering by centering<dim>(qty) (ADL,
//  damn/core/geometry/centering.hpp); Stores: per patch stores beside the fields, none or more
template<LevelSetsOptions opts, typename Scalar, SlotStore... Stores>
class LevelSets
{
public:
    static constexpr std::size_t dimension = opts.dim;
    static constexpr auto alloc_mode       = opts.alloc_mode;
    using Scalar_t                         = Scalar;
    static constexpr std::size_t n_stores  = sizeof...(Stores);
    template<std::size_t S = 0>
    using Store_t = std::tuple_element_t<S, std::tuple<Stores...>>;

    using Arena      = LevelArena<opts.alloc_mode>;
    using Slice      = Arena::Slice;
    using Spec       = SetSpec<Scalar>;
    using Resolver   = level_sets_resolver_t<opts>;
    using Tiles      = Resolver::Tiles;
    using Centerings = Tiles::Centerings;
    using Box_t      = damn::core::Box<int, dimension>;
    using SpanLayout = Resolver::SpanLayout; // a centering's: its patches, in memory order
    using Spans      = Resolver::Spans;

    static constexpr std::size_t n_centerings = Tiles::n_centerings;

    // a field's place: its set, its index in the set, its centering's index (Tiles::index_of)
    struct Where
    {
        std::size_t set, field, centering;
    };

    // stores: the per patch stores, empty (every slot unmade until a patch makes its own)
    explicit LevelSets(std::vector<Spec> specs, Stores... stores)
        : specs_{std::move(specs)}
        , stores_{std::move(stores)...}
    {
        for (std::size_t s = 0; s < specs_.size(); ++s)
        {
            arenas_.emplace_back(specs_[s].fields.size());
            for (std::size_t f = 0; f < specs_[s].fields.size(); ++f)
            {
                using damn::core::centering; // a client's quantities': by ADL
                auto const c = Tiles::index_of(centering<dimension>(specs_[s].fields[f].qty));
                centered_[c] = true;
                if (!where_.emplace(specs_[s].fields[f].name, Where{s, f, c}).second)
                    throw std::runtime_error("LevelSets: " + specs_[s].fields[f].name
                                             + " in two sets");
            }
        }
    }

    // every set on the level's local patches (their layouts, in the level's order: patch p at
    //  slot p); the sets that grew keep their previous memory until release_previous
    template<typename Layout>
    void layout(std::vector<Layout> const& layouts)
    {
        auto const patches = patches_(layouts);
        auto staged        = stage_([&] {
            boxes_.assign(layouts.size(), {});
            for (auto& laid : laid_)
                laid.entries.clear();
            for (std::size_t p = 0; p < patches.size(); ++p)
                add_(p, patches[p]);
            for (std::size_t c = 0; c < n_centerings; ++c)
                build_(c);
        });
        for (std::size_t s = 0; s < arenas_.size(); ++s)
            std::ignore = arenas_[s].reserve(staged.capacity, std::move(staged.grown[s]));
        capacity_ = staged.capacity;
    }

    // more patches (a regrid's new ones) in the free space of every set, the patches there
    //  staying where they are: their slots, or none (nothing placed) if they do not all fit
    template<typename Layout>
    std::optional<std::vector<std::size_t>> place(std::vector<Layout> const& layouts)
    {
        auto const slots = fit_(patches_(layouts));
        if (slots)
            for_each_store([&](auto, auto& store) { store.resize(this->slots()); });
        return slots;
    }

    // the slot's slices free again (a patch gone): free space in every centering's layout
    void free(std::size_t const slot)
    {
        for (std::size_t c = 0; c < n_centerings; ++c)
            if (centered_[c])
            {
                auto& entries = laid_[c].entries;
                auto const i  = laid_[c].node[slot];
                // up to the next node's aligned start: the padding is free space too
                entries[i] = {none, Resolver::free_space(aligned_(laid_[c].layout->size(0, i)))};
                // merged with the free space either side, none at the end
                auto const lo = i > 0 and entries[i - 1].slot == none ? i - 1 : i;
                auto hi       = i + 1;
                while (hi < entries.size() and entries[hi].slot == none)
                    ++hi;
                if (hi == entries.size())
                    entries.erase(entries.begin() + lo, entries.end());
                else if (hi - lo > 1)
                {
                    auto const from = laid_[c].layout->offset(0, lo);
                    auto const end  = laid_[c].layout->offset(0, hi - 1)
                                      + aligned_(laid_[c].layout->size(0, hi - 1));
                    entries.erase(entries.begin() + lo + 1, entries.begin() + hi);
                    entries[lo] = {none, Resolver::free_space(end - from)};
                }
                build_(c);
            }
        boxes_[slot].clear();
        for_each_store([&](auto, auto& store) { store.free(slot); });
    }

    MKN_KUL_FN_SIG_RET bool used(std::size_t const slot) const
    {
        return slot < boxes_.size() and !boxes_[slot].empty();
    }
    MKN_KUL_FN_SIG_RET std::size_t slots() const { return boxes_.size(); }

    // the patches at those slots of other sets of the same specs (a regrid's new patches, laid
    //  out apart) brought in, a move set's values and their particle arrays with them: into the
    //  free space if they all fit, else every set packed (the patches here moved too, the memory
    //  grown if need be). Their slots here, in order; a patch here keeps its slot, its offsets
    //  may change
    std::vector<std::size_t> take(LevelSets& other, std::vector<std::size_t> const& from)
    {
        if (other.specs_.size() != specs_.size())
            throw std::runtime_error("LevelSets::take: other sets");
        std::vector<Patch> incoming;
        for (auto const slot : from)
            incoming.push_back(other.patch_(slot));

        std::vector<std::vector<typename Arena::Move>> moves(arenas_.size());
        std::optional<std::vector<std::size_t>> slots;
        auto staged = stage_([&] {
            slots = fit_(incoming);
            if (!slots)
                slots = pack_(incoming, moves);
            for (std::size_t i = 0; i < from.size(); ++i)
                for (std::size_t s = 0; s < arenas_.size(); ++s)
                    for (std::size_t f = 0; f < arenas_[s].fields(); ++f)
                    {
                        auto const c      = centering_(s, f);
                        auto const theirs = other.spans_(s, f).at(other.laid_[c].node[from[i]]);
                        moves[s].push_back({f, theirs.data(),
                                            laid_[c].layout->offset(0, laid_[c].node[(*slots)[i]]),
                                            theirs.size()});
                    }
        });
        for (std::size_t s = 0; s < arenas_.size(); ++s)
            arenas_[s].move(staged.capacity, moves[s], std::move(staged.grown[s]));
        capacity_ = staged.capacity;
        for_each_store([&](auto const s, auto& store) {
            store.take(std::get<s>(other.stores_), from, *slots);
        });
        return *slots;
    }

    // set name's values, every patch's, to 0: one fill (LevelArena::zero)
    void zero(std::string const& name)
    {
        for (std::size_t s = 0; s < specs_.size(); ++s)
            if (specs_[s].name == name)
                return arenas_[s].zero();
        throw std::runtime_error("LevelSets: no set " + name);
    }
    // set name's values of the patch at slot to 0, its slices of the set's fields only (the sets
    //  shared with patches outside the caller's: a coupling cluster's)
    void zero(std::string const& name, std::size_t const slot)
    {
        for (std::size_t s = 0; s < specs_.size(); ++s)
            if (specs_[s].name == name)
            {
                for (std::size_t f = 0; f < specs_[s].fields.size(); ++f)
                {
                    auto const span = spans_(s, f).at(laid_[centering_(s, f)].node[slot]);
                    arenas_[s].zero({span.data(), Resolver::slice_size(span.size())});
                }
                return;
            }
        throw std::runtime_error("LevelSets: no set " + name);
    }

    void release_previous()
    {
        for (auto& arena : arenas_)
            arena.release_previous();
    }

    MKN_KUL_FN_SIG_RET bool has(std::string const& name) const { return where_.contains(name); }

    MKN_KUL_FN_SIG_RET Where where(std::string const& name) const
    {
        auto const it = where_.find(name);
        if (it == where_.end())
            throw std::runtime_error("LevelSets: no field " + name);
        return it->second;
    }

    // field name's values as its centering's layout: spans(name).at(node(slot, c)) the patch at
    //  slot
    MKN_KUL_FN_SIG_RET Spans spans(std::string const& name)
    {
        auto const w = where(name);
        return spans_(w.set, w.field);
    }
    // the patch at slot's node in centering c's layout
    MKN_KUL_FN_SIG_RET std::size_t node(std::size_t const slot, Centerings const& c) const
    {
        return laid_[Tiles::index_of(c)].node[slot];
    }
    // centering c's layout
    MKN_KUL_FN_SIG_RET SpanLayout const& layout(Centerings const& c) const
    {
        return *laid_[Tiles::index_of(c)].layout;
    }
    // the patch at slot's tile boxes (LevelTileSet's)
    MKN_KUL_FN_SIG_RET std::vector<Box_t> const& tiles(std::size_t const slot) const
    {
        return boxes_[slot];
    }

    // field name's slice on the patch at slot
    MKN_KUL_FN_SIG_RET Slice slice(std::string const& name, std::size_t const slot)
    {
        auto const w    = where(name);
        auto const span = spans_(w.set, w.field).at(laid_[w.centering].node[slot]);
        return {span.data(), Resolver::slice_size(span.size())};
    }
    // field name's values on the patch at slot: its slice without alignment padding
    MKN_KUL_FN_SIG_RET std::size_t values(std::string const& name, std::size_t const slot)
    {
        auto const w = where(name);
        return spans_(w.set, w.field).at(laid_[w.centering].node[slot]).size();
    }
    // field name's region as far as the patches reach (size()): their slices and the space
    //  between them
    MKN_KUL_FN_SIG_RET Slice region(std::string const& name)
    {
        auto const w = where(name);
        return arenas_[w.set].slice(w.field, 0, size());
    }

    // values per field region: the furthest any patch reaches (in any centering), and what a
    //  region holds without growing
    MKN_KUL_FN_SIG_RET std::size_t size() const { return std::min(extent_(), capacity_); }
    MKN_KUL_FN_SIG_RET std::size_t capacity() const { return capacity_; }

    // per patch store S
    template<std::size_t S = 0>
    MKN_KUL_FN_SIG_RET Store_t<S>& store()
        requires(S < n_stores)
    {
        return std::get<S>(stores_);
    }
    // fn(S, store S), S an std::integral_constant, for every store
    void for_each_store(auto&& fn)
    {
        [&]<std::size_t... S>(std::index_sequence<S...>) {
            (fn(std::integral_constant<std::size_t, S>{}, std::get<S>(stores_)), ...);
        }(std::make_index_sequence<n_stores>{});
    }

    MKN_KUL_FN_SIG_RET std::vector<Spec> const& specs() const { return specs_; }
    MKN_KUL_FN_SIG_RET Arena& arena(std::size_t const s) { return arenas_[s]; }
    MKN_KUL_FN_SIG_RET Arena const& arena(std::size_t const s) const { return arenas_[s]; }

private:
    static constexpr std::size_t none = std::numeric_limits<std::size_t>::max();

    using Leaves = Resolver::Leaves;

    // a patch to lay out: its tiles, and per centering its leaves
    struct Patch
    {
        std::vector<Box_t> boxes;
        std::array<Leaves, n_centerings> leaves{};
    };
    // a node of a centering's layout: a patch's (its slot, its leaves) or free space (slot none)
    struct Entry
    {
        std::size_t slot;
        Leaves leaves;
    };
    // a centering's layout: its nodes in memory order, each slot's node
    struct Laid
    {
        std::vector<Entry> entries;
        std::shared_ptr<SpanLayout const> layout = Resolver::layout({});
        std::vector<std::size_t> node;
    };

    static std::size_t aligned_(std::size_t const n) { return detail::aligned(n, Arena::align); }

    // the layouts' patches, their tiles (damn's tiler: LevelTileSet, each patch its layout's
    //  tiling) and their leaves per centering
    template<typename Layout>
    std::vector<Patch> patches_(std::vector<Layout> const& layouts) const
    {
        std::vector<Box_t> boxes;
        for (auto const& l : layouts)
            boxes.push_back(l.cells);
        Tiles const tiles{boxes, Layout::ghost_width,
                          [](std::size_t, std::size_t) { return Tiles::default_padding; },
                          [&](std::size_t const p) { return damn::core::tiling_of(layouts[p]); }};
        std::vector<Patch> patches(layouts.size());
        for (std::size_t p = 0; p < layouts.size(); ++p)
        {
            auto const t = tiles.tiles(p);
            patches[p].boxes.assign(t.begin(), t.end());
            for (std::size_t c = 0; c < n_centerings; ++c)
                if (centered_[c])
                    patches[p].leaves[c] = Resolver::leaves(tiles, c, p);
        }
        return patches;
    }

    // the patch at slot, as another's to lay out
    MKN_KUL_FN_SIG_RET Patch patch_(std::size_t const slot) const
    {
        Patch patch{boxes_[slot], {}};
        for (std::size_t c = 0; c < n_centerings; ++c)
            if (centered_[c])
                patch.leaves[c] = laid_[c].entries[laid_[c].node[slot]].leaves;
        return patch;
    }

    // the patch at slot after every node
    void add_(std::size_t const slot, Patch const& patch)
    {
        if (slot >= boxes_.size())
            boxes_.resize(slot + 1);
        boxes_[slot] = patch.boxes;
        for (std::size_t c = 0; c < n_centerings; ++c)
            if (centered_[c])
                laid_[c].entries.push_back({slot, patch.leaves[c]});
    }

    // centering c's layout from its entries
    void build_(std::size_t const c)
    {
        auto& laid = laid_[c];
        std::vector<Leaves> nodes;
        laid.node.assign(boxes_.size(), none);
        for (std::size_t i = 0; i < laid.entries.size(); ++i)
        {
            nodes.push_back(laid.entries[i].leaves);
            if (laid.entries[i].slot != none)
                laid.node[laid.entries[i].slot] = i;
        }
        laid.layout = Resolver::layout(nodes);
    }

    MKN_KUL_FN_SIG_RET Spans spans_(std::size_t const s, std::size_t const f)
    {
        return {arenas_[s].slice(f, 0, 0).data, laid_[centering_(s, f)].layout};
    }

    MKN_KUL_FN_SIG_RET std::size_t centering_(std::size_t const s, std::size_t const f) const
    {
        using damn::core::centering; // a client's quantities': by ADL
        return Tiles::index_of(centering<dimension>(specs_[s].fields[f].qty));
    }

    // the furthest any centering's layout reaches, aligned
    MKN_KUL_FN_SIG_RET std::size_t extent_() const
    {
        std::size_t end = 0;
        for (auto const& laid : laid_)
            end = std::max(end, aligned_(laid.layout->size()));
        return end;
    }

    // relayout() changing the layouts (laid_, boxes_), then every set's memory for them
    //  allocated and the stores resized: nothing committed to the arenas, a throw leaves the
    //  sets as they were
    struct Staged
    {
        std::size_t capacity;
        std::vector<typename Arena::Memory> grown; // per set: Arena::grown(capacity)
    };
    Staged stage_(auto&& relayout)
    {
        auto laid             = laid_;
        auto boxes            = boxes_;
        auto const slots_were = slots();
        try
        {
            relayout();
            Staged staged{std::max(capacity_, extent_()), {}};
            for (auto const& arena : arenas_)
                staged.grown.push_back(arena.grown(staged.capacity));
            for_each_store([&](auto, auto& store) { store.resize(slots()); });
            return staged;
        }
        catch (...)
        {
            laid_  = std::move(laid);
            boxes_ = std::move(boxes);
            for_each_store([&](auto, auto& store) { store.resize(slots_were); });
            throw;
        }
    }

    // leaves in centering c's first free space they fit (a free node, else after the last within
    //  the capacity), the slot's: false if none, nothing changed. The nodes after keep their
    //  offsets: what the free node leaves is free space up to the next
    bool fit_(std::size_t const c, std::size_t const slot, Leaves const& leaves)
    {
        auto& laid      = laid_[c];
        auto const& lay = *laid.layout;
        auto const n    = Resolver::packed(leaves);
        for (std::size_t i = 0; i < laid.entries.size(); ++i)
            if (laid.entries[i].slot == none)
            {
                auto const at = lay.offset(0, i), end = at + lay.size(0, i);
                if (at + n > end)
                    continue;
                laid.entries[i] = {slot, leaves};
                if (auto const rest = aligned_(at + n); rest < end)
                    laid.entries.insert(laid.entries.begin() + i + 1,
                                        {none, Resolver::free_space(end - rest)});
                build_(c);
                return true;
            }
        if (aligned_(lay.size()) + n > capacity_)
            return false;
        laid.entries.push_back({slot, leaves});
        build_(c);
        return true;
    }

    // the n lowest slots no patch uses
    MKN_KUL_FN_SIG_RET std::vector<std::size_t> free_slots_(std::size_t const n) const
    {
        std::vector<std::size_t> slots;
        for (std::size_t slot = 0; slots.size() < n; ++slot)
            if (!used(slot))
                slots.push_back(slot);
        return slots;
    }

    // incoming in the free space, first fit per centering: their slots, or none (nothing
    //  placed) if they do not all fit
    std::optional<std::vector<std::size_t>> fit_(std::vector<Patch> const& incoming)
    {
        auto const before = laid_;
        auto const boxes  = boxes_;
        auto const slots  = free_slots_(incoming.size());
        for (std::size_t i = 0; i < incoming.size(); ++i)
        {
            if (slots[i] >= boxes_.size())
                boxes_.resize(slots[i] + 1);
            boxes_[slots[i]] = incoming[i].boxes;
            for (std::size_t c = 0; c < n_centerings; ++c)
                if (centered_[c] and !fit_(c, slots[i], incoming[i].leaves[c]))
                {
                    laid_  = before;
                    boxes_ = boxes;
                    return std::nullopt;
                }
        }
        for (std::size_t c = 0; c < n_centerings; ++c)
            if (centered_[c])
                build_(c); // every slot's node, the slots grown
        return slots;
    }

    // every patch packed down (in each centering's order) and the incoming after them: their
    //  slots; moves: the patches' values to their new offsets
    std::vector<std::size_t> pack_(std::vector<Patch> const& incoming,
                                   std::vector<std::vector<typename Arena::Move>>& moves)
    {
        for (std::size_t c = 0; c < n_centerings; ++c)
            if (centered_[c])
            {
                auto& laid = laid_[c];
                std::vector<Entry> entries;
                std::vector<std::size_t> from; // the kept nodes' old offsets
                for (std::size_t i = 0; i < laid.entries.size(); ++i)
                    if (laid.entries[i].slot != none)
                        entries.push_back(laid.entries[i]), from.push_back(i);
                auto const old = laid.layout;
                laid.entries   = std::move(entries);
                build_(c);
                for (std::size_t a = 0; a < arenas_.size(); ++a)
                    for (std::size_t f = 0; f < arenas_[a].fields(); ++f)
                        if (centering_(a, f) == c)
                        {
                            Spans const was{arenas_[a].slice(f, 0, 0).data, old};
                            for (std::size_t i = 0; i < from.size(); ++i)
                            {
                                auto const span = was.at(from[i]);
                                moves[a].push_back(
                                    {f, span.data(), laid.layout->offset(0, i), span.size()});
                            }
                        }
            }
        auto const slots = free_slots_(incoming.size());
        for (std::size_t i = 0; i < incoming.size(); ++i)
            add_(slots[i], incoming[i]);
        for (std::size_t c = 0; c < n_centerings; ++c)
            if (centered_[c])
                build_(c);
        return slots;
    }

    std::vector<Spec> specs_;
    std::vector<Arena> arenas_;
    std::array<Laid, n_centerings> laid_;
    std::vector<std::vector<Box_t>> boxes_;     // per slot, its tiles: none, no patch there
    std::array<bool, n_centerings> centered_{}; // per centering: a field has it
    std::unordered_map<std::string, Where> where_;
    std::size_t capacity_ = 0; // values per field region, every set's
    std::tuple<Stores...> stores_;
};

} // namespace damn::amr

#endif // DAMN_AMR_LEVEL_SETS_HPP
