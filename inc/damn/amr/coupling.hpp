#ifndef DAMN_AMR_COUPLING_HPP
#define DAMN_AMR_COUPLING_HPP

// a level's cells coupled to its finer level, the edge around them, and the decoupled rest:
//  doc/amr/decompose.md#coupling

#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/point.hpp"

#include "damn/amr/hierarchy.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace damn::amr
{
// coupled: a level's cells within band cells of the finer level's boxes (coarsened): what the
//  finer level reads (interpolation ghost width + 1). edge > 0: the edge cells around them too,
//  chopped apart, so stale in-step ghosts are kept off the band. band < 0: no coupling
struct Coupling
{
    int band = -1;
    int edge = 0;

    MKN_KUL_FN_SIG_RET bool on() const { return band >= 0; }
};

enum class Coupled : std::uint8_t { no, yes, edge };

// level ln's (cells) part of finer (level ln + 1's boxes, its cells): each coarsened, grown by
//  grow, across periodic boundaries, within the level's domain; a refined level's in whole coarser
//  cells. Disjoint
template<std::size_t dim, typename Lattice>
MKN_KUL_FN_SIG_RET std::vector<core::Box<int, dim>>
coupled_region(Hierarchy<dim, Lattice> const& h, int const ln,
               std::vector<core::Box<int, dim>> const& finer, int const grow)
{
    using Box_t  = core::Box<int, dim>;
    auto const r = h.ratio;
    auto domain  = h.domain;
    for (int l = 0; l < ln; ++l)
        domain = core::refine(domain, r);
    auto const extent = domain.shape();

    std::vector<Box_t> out;
    auto const add = [&](Box_t box) {
        if (ln > 0) // whole coarser cells
            box = core::refine(core::coarsen(box, r), r);
        std::vector<Box_t> parts{box};
        for (auto const& o : out)
        {
            std::vector<Box_t> left;
            for (auto const& part : parts)
                for (auto const& piece : core::minus_ordered(part, o))
                    left.push_back(piece);
            parts = std::move(left);
        }
        for (auto const& part : parts)
            out.push_back(part);
    };
    for (auto const& f : finer)
    {
        auto const grown = core::grow(core::coarsen(f, r), grow);
        // the images across periodic boundaries: -1, 0, +1 domain per periodic direction
        std::size_t images = 1;
        for (std::size_t d = 0; d < dim; ++d)
            images *= 3;
        for (std::size_t k = 0; k < images; ++k)
        {
            std::array<int, dim> shift{};
            bool skip = false;
            for (std::size_t d = 0, q = k; d < dim; ++d, q /= 3)
            {
                auto const s = static_cast<int>(q % 3) - 1;
                skip         = skip or (s != 0 and !h.periodic[d]);
                shift[d]     = s * extent[d];
            }
            if (skip)
                continue;
            if (auto const in = core::shift(grown, core::Point<int, dim>{shift}) * domain)
                add(*in);
        }
    }
    return out;
}

// boxes split into (in, out): their parts within region, and the rest
template<std::size_t dim>
MKN_KUL_FN_SIG_RET std::pair<std::vector<core::Box<int, dim>>, std::vector<core::Box<int, dim>>>
split_by(std::vector<core::Box<int, dim>> const& boxes,
         std::vector<core::Box<int, dim>> const& region)
{
    std::vector<core::Box<int, dim>> in, rest = boxes;
    for (auto const& c : region)
    {
        std::vector<core::Box<int, dim>> left;
        for (auto const& b : rest)
        {
            if (auto const o = b * c)
                in.push_back(*o);
            for (auto const& piece : core::minus_ordered(b, c))
                left.push_back(piece);
        }
        rest = std::move(left);
    }
    return {in, rest};
}

// a level's coupled and edge regions (empty: no coupling, or no finer level)
template<std::size_t dim>
struct CoupledRegions
{
    std::vector<core::Box<int, dim>> coupled{}, edge{};
};

template<std::size_t dim, typename Lattice>
MKN_KUL_FN_SIG_RET CoupledRegions<dim>
coupled_regions(Hierarchy<dim, Lattice> const& h, int const ln,
                std::vector<core::Box<int, dim>> const& finer, Coupling const& coupling)
{
    if (!coupling.on() or finer.empty())
        return {};
    CoupledRegions<dim> out;
    out.coupled = coupled_region(h, ln, finer, coupling.band);
    if (coupling.edge > 0)
        out.edge
            = split_by(coupled_region(h, ln, finer, coupling.band + coupling.edge), out.coupled)
                  .second;
    return out;
}

// boxes split by class: coupled, edge, decoupled
template<std::size_t dim>
MKN_KUL_FN_SIG_RET std::array<std::vector<core::Box<int, dim>>, 3>
split_coupled(std::vector<core::Box<int, dim>> const& boxes, CoupledRegions<dim> const& regions)
{
    auto [coupled, rest]   = split_by(boxes, regions.coupled);
    auto [edge, decoupled] = split_by(rest, regions.edge);
    return {std::move(coupled), std::move(edge), std::move(decoupled)};
}

// a patch's class on level ln, from h's finer level (none: no)
template<std::size_t dim, typename Lattice>
MKN_KUL_FN_SIG_RET Coupled coupling_of(Hierarchy<dim, Lattice> const& h, int const ln,
                                       core::Box<int, dim> const& patch, Coupling const& coupling)
{
    auto const finer = static_cast<std::size_t>(ln) + 1;
    if (!coupling.on() or finer >= h.levels.size())
        return Coupled::no;
    std::vector<core::Box<int, dim>> boxes;
    for (auto const& p : h.levels[finer].patches)
        boxes.push_back(p.box);
    auto const regions = coupled_regions(h, ln, boxes, coupling);
    auto const touches = [&](auto const& region) {
        for (auto const& b : region)
            if (b * patch)
                return true;
        return false;
    };
    if (touches(regions.coupled))
        return Coupled::yes;
    return touches(regions.edge) ? Coupled::edge : Coupled::no;
}

// a decomposed level's patches split where they cross a class (pieces keep their rank)
template<std::size_t dim>
MKN_KUL_FN_SIG_RET Level<dim> split_level(Level<dim> const& level,
                                          CoupledRegions<dim> const& regions)
{
    if (regions.coupled.empty() and regions.edge.empty())
        return level;
    std::vector<core::Box<int, dim>> boxes;
    std::vector<int> ranks;
    for (auto const& p : level.patches)
        for (auto const& part : split_coupled<dim>({p.box}, regions))
            for (auto const& piece : part)
            {
                boxes.push_back(piece);
                ranks.push_back(p.rank);
            }
    return make_level(level.number, boxes, ranks);
}
} // namespace damn::amr

#endif // DAMN_AMR_COUPLING_HPP
