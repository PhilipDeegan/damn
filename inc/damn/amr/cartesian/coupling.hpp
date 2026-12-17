#ifndef DAMN_AMR_CARTESIAN_COUPLING_HPP
#define DAMN_AMR_CARTESIAN_COUPLING_HPP

// a level's coupling to its finer level (amr::Coupling) from what each level reads (Reach), so
//  clients give their reach, not a band: doc/amr/cartesian.md

#include "damn/amr/cartesian/links.hpp"
#include "damn/amr/coupling.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>

namespace damn::amr::cartesian
{
// band: the finer level's reach into this one (finer.coarser, in the finer level's cells), in this
//  level's cells; edge: this level's own reach (level.same) times the in-step exchanges across
//  the boundary, 0 without any
MKN_KUL_FN_SIG_RET constexpr Coupling coupling(Reach const& level, Reach const& finer,
                                               std::size_t ratio, std::size_t exchanges);



constexpr Coupling coupling(Reach const& level, Reach const& finer, std::size_t const ratio,
                            std::size_t const exchanges)
{
    return {.band = static_cast<int>((finer.coarser + ratio - 1) / ratio),
            .edge = static_cast<int>(level.same * exchanges)};
}

} // namespace damn::amr::cartesian

#endif /* DAMN_AMR_CARTESIAN_COUPLING_HPP */
