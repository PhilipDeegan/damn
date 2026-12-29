#ifndef DAMN_AMR_LEVEL_TILE_SET_HPP
#define DAMN_AMR_LEVEL_TILE_SET_HPP

// a level's local patches as their tiles: the boxes of patch p its chunk, tiles 0..N-1 (untiled:
//  the patch box alone), and per centering each tile's place in the patch's slice of a field:
//  doc/amr/level_sets.md


#include "damn/core/data/tiles/tile_padding.hpp"
#include "damn/core/data/tiles/tile_set_mapper.hpp"
#include "damn/core/data/tiles/tiling_options.hpp"
#include "damn/core/geometry/box.hpp"
#include "damn/core/geometry/centering.hpp"
#include "damn/core/memory/allocators.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mkn/kul/span.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::amr
{
// a level's tile set: its dimension, and whether its patches are tiled (untiled: a tile a patch)
struct LevelTileSpec
{
    std::size_t dim = 0;
    bool tiled      = false;
};

template<LevelTileSpec spec>
class LevelTileSet
{
    static constexpr std::size_t dim = spec.dim;
    static constexpr bool tiled      = spec.tiled;

public:
    using Box_t      = damn::core::Box<int, dim>;
    using Centerings = damn::core::Centerings<dim>;

    // every centering: primal or dual per direction
    static constexpr std::size_t n_centerings = std::size_t{1} << dim;
    // today's layout: each tile's first value aligned as LevelArena's slices, nothing else
    static constexpr damn::core::TilePadding default_padding{damn::aligned_bytes / sizeof(double)};

    // the level's local patches' cell boxes, in its order; the fields' ghost width; each tile's
    //  padding: padding_of(patch, tile) (damn/core/data/tiles/tile_padding.hpp), may differ per
    //  patch or per tile; the tiles damn's, patch p's tiling tiling_of(p) (its layout's
    //  TilingSpec)
    LevelTileSet(std::vector<Box_t> const& patches, std::uint32_t const ghost_width,
                 auto&& padding_of, auto&& tiling_of)
        requires(
            !std::is_same_v<std::decay_t<decltype(tiling_of)>, damn::core::TilingSpec>
            and std::is_invocable_r_v<damn::core::TilePadding, decltype(padding_of), std::size_t,
                                      std::size_t>
            and std::is_invocable_r_v<damn::core::TilingSpec, decltype(tiling_of), std::size_t>)
        : ghost_width_{ghost_width}
    {
        std::vector<Box_t> boxes;
        std::vector<damn::core::TilePadding> paddings;
        std::vector<std::size_t> n_tiles;
        for (std::size_t p = 0; p < patches.size(); ++p)
        {
            auto const before = boxes.size();
            if constexpr (tiled)
            {
                BoxTiles tiles{patches[p]};
                damn::core::tile_set_make_tiles(tiles, tiling_of(p));
                boxes.insert(boxes.end(), tiles.tiles_.begin(), tiles.tiles_.end());
            }
            else
                boxes.push_back(patches[p]);
            n_tiles.push_back(boxes.size() - before);
            for (std::size_t t = 0; t < n_tiles.back(); ++t)
                paddings.push_back(padding_of(p, t));
        }

        for (std::size_t c = 0; c < n_centerings; ++c)
        {
            auto const centering = centering_of(c);
            std::vector<std::size_t> offsets;
            offsets.reserve(boxes.size());
            std::size_t t = 0;
            for (std::size_t p = 0; p < n_tiles.size(); ++p)
            {
                std::size_t at = 0, align = 1; // the slice's end: its tiles' largest alignment
                for (std::size_t i = 0; i < n_tiles[p]; ++i, ++t)
                {
                    align = std::max<std::size_t>(align, paddings[t].align);
                    at    = round_up_(at, paddings[t].align);
                    offsets.push_back(at);
                    at += damn::core::tile_shape(boxes[t], centering, ghost_width, paddings[t])
                              .values();
                }
                slices_[c].push_back(round_up_(at, align));
            }
            offsets_[c] = mkn::kul::owned_span_set<std::size_t>(std::move(offsets), n_tiles);
        }
        boxes_    = mkn::kul::owned_span_set<Box_t>(std::move(boxes), n_tiles);
        paddings_ = mkn::kul::owned_span_set<damn::core::TilePadding>(std::move(paddings), n_tiles);
    }

    // every patch the same tiling
    LevelTileSet(std::vector<Box_t> const& patches, std::uint32_t const ghost_width,
                 auto&& padding_of,
                 damn::core::TilingSpec const& tiling = damn::core::default_tiling())
        requires std::is_invocable_r_v<damn::core::TilePadding, decltype(padding_of), std::size_t,
                                       std::size_t>
        : LevelTileSet{patches, ghost_width, padding_of,
                       [&](std::size_t) -> damn::core::TilingSpec const& { return tiling; }}
    {
    }

    LevelTileSet(std::vector<Box_t> const& patches, std::uint32_t const ghost_width,
                 damn::core::TilePadding const& padding = default_padding,
                 damn::core::TilingSpec const& tiling   = damn::core::default_tiling())
        : LevelTileSet{patches, ghost_width, [&](std::size_t, std::size_t) { return padding; },
                       tiling}
    {
    }

    MKN_KUL_FN_SIG_RET std::size_t patches() const { return boxes_->spans(); }

    // patch p's tiles' boxes, 0..N-1
    MKN_KUL_FN_SIG_RET auto tiles(std::size_t const p) const { return (*boxes_)[p]; }

    // patch p's tiles' offsets in its slice of a field of centering c, and the slice's values
    MKN_KUL_FN_SIG_RET auto offsets(Centerings const& c, std::size_t const p) const
    {
        return (*offsets_[index_of(c)])[p];
    }
    MKN_KUL_FN_SIG_RET std::size_t slice(Centerings const& c, std::size_t const p) const
    {
        return slices_[index_of(c)][p];
    }

    // patch p's tile t: its padding, and its values' shape and pitch in a field of centering c
    MKN_KUL_FN_SIG_RET damn::core::TilePadding padding(std::size_t const p,
                                                       std::size_t const t) const
    {
        return (*paddings_)[p][t];
    }
    MKN_KUL_FN_SIG_RET damn::core::TileShape<dim> shape(Centerings const& c, std::size_t const p,
                                                        std::size_t const t) const
    {
        return damn::core::tile_shape(tiles(p)[t], c, ghost_width_, padding(p, t));
    }

    // bit d of a centering's index set: dual in direction d
    MKN_KUL_FN_SIG_RET static constexpr std::size_t index_of(Centerings const& c)
    {
        std::size_t i = 0;
        for (std::size_t d = 0; d < dim; ++d)
            if (c[d] == damn::core::Centering::dual)
                i |= std::size_t{1} << d;
        return i;
    }
    MKN_KUL_FN_SIG_RET static constexpr Centerings centering_of(std::size_t const i)
    {
        Centerings c{};
        for (std::size_t d = 0; d < dim; ++d)
            c[d] = (i >> d) & 1 ? damn::core::Centering::dual : damn::core::Centering::primal;
        return c;
    }

private:
    // damn's tiler on boxes alone: a patch's tiles as a tile set's (same options, same order),
    //  without its cells' map
    struct BoxTiles
    {
        using Box_t                     = damn::core::Box<int, dim>;
        using value_type                = Box_t;
        static constexpr auto dimension = dim;

        Box_t box_;
        std::vector<Box_t> tiles_{};

        Box_t const& box() const { return box_; }
        std::vector<Box_t>& operator()() { return tiles_; }
    };

    static std::size_t round_up_(std::size_t const n, std::size_t align)
    {
        align = std::max<std::size_t>(align, 1); // 0 packed, as 1
        return (n + align - 1) / align * align;
    }

    std::uint32_t ghost_width_;
    std::shared_ptr<mkn::kul::SpanSet<Box_t>> boxes_;
    std::shared_ptr<mkn::kul::SpanSet<damn::core::TilePadding>> paddings_;
    std::array<std::shared_ptr<mkn::kul::SpanSet<std::size_t>>, n_centerings> offsets_;
    std::array<std::vector<std::size_t>, n_centerings> slices_;
};

} // namespace damn::amr

#endif // DAMN_AMR_LEVEL_TILE_SET_HPP
