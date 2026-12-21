# A spec with modes: `OneOf`

`inc/damn/core/one_of.hpp`: mkn.kul's `mkn::kul::dao::OneOf` (`mkn/kul/dao/one_of.hpp`, its
`doc/mkn/kul/dao.md`), so kul's readers read it where its DAOs have `fields()` (YAML:
`{mode: greedy, max_tile_size: 8}`). An
option with several modes, each with its own parameters (a DAO), read from an input once and used
where the option applies:

```cpp
enum class Mode : std::uint8_t { greedy, other };
template<> struct mkn::kul::dao::names<Mode> { static constexpr std::string_view of[] = {"greedy", "other"}; };

using Spec = damn::core::OneOf<Mode, Greedy, Other>; // a DAO per mode, in Mode's order
auto spec  = Spec::of<Mode::greedy>({.max_tile_size = 8});
spec([](auto const& dao) { /* the active mode's DAO */ });
```

| Member | What |
|---|---|
| `mode` | the active mode: the index of its DAO |
| `specs` | `std::tuple<std::optional<Daos>...>`: more than the active one may be held, so the mode can change at run time |
| `of<m>(dao)`, `set<m>(dao)` | `m`'s DAO held and active |
| `select(name)` | the active mode by name, one of `names<Mode>::of`; another throws naming them |
| `get<m>()`, `holds<m>()` | `m`'s DAO (throws if not held), whether it is held |
| `operator()(fn)` | `fn(the active DAO)`: a table of a function per mode indexed by `mode`, one return type for every mode |

The names are kul's `dao::names<Mode>`, so an input reads a mode by name with `dao::parse`.

Used by: tiling, `TilingSpec` (`doc/core/data/tiles/tiling.md`): modes `greedy`, `fit` and
`count`. Its DAOs have no `fields()` yet, so a `TilingSpec` is not read from YAML.
