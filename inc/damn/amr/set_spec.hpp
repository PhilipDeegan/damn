#ifndef DAMN_AMR_SET_SPEC_HPP
#define DAMN_AMR_SET_SPEC_HPP

// a set of a model's scalar fields, one allocation per level (LevelSets), and what a regrid does
//  with it: doc/amr/level_sets.md

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace damn::amr
{
// what a regrid does with a set's values on the new patches: move them (the next step reads
//  them), or only lay the set out (they are set again before anything reads them)
enum class OnRegrid : std::uint8_t { move, remap };

template<typename Scalar>
struct FieldSpec
{
    std::string name; // as damn's schedules know it (for_each_resource)
    Scalar qty;
};

template<typename Scalar>
struct SetSpec
{
    std::string name;
    OnRegrid on_regrid;
    std::vector<FieldSpec<Scalar>> fields{};

    SetSpec& scalar(std::string const& field, Scalar const qty)
    {
        fields.push_back({field, qty});
        return *this;
    }
    // name_x, name_y, name_z
    SetSpec& vector(std::string const& field, std::array<Scalar, 3> const& qtys)
    {
        std::array<char const*, 3> constexpr xyz{"_x", "_y", "_z"};
        for (std::size_t c = 0; c < 3; ++c)
            fields.push_back({field + xyz[c], qtys[c]});
        return *this;
    }
};

} // namespace damn::amr

#endif // DAMN_AMR_SET_SPEC_HPP
