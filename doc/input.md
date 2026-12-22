# Input: grid and mesh refinement

`inc/damn/input/`: a simulation's domain and mesh refinement as DAOs (mkn.kul's `dao.hpp`:
`fields()` the schema, member initializers the defaults), filled by C++ (designated initializers)
or read by kul's readers (YAML), then `resolved`: what is derived set, everything checked. A code
on damn (plamn) adds its model's DAOs beside them.

## `Grid` (`grid.hpp`)

| Field | What |
|---|---|
| `cells`, `dl`, `domain_size` | per dimension, two of the three: from `domain_size` and `dl`, `cells` are the whole cells that fit and `dl` the domain over them; from `domain_size` and `cells`, `dl` |
| `origin` | per dimension, 0 when empty |
| `periodic` | per dimension, periodic when empty |

Checked: 1 to 3 dimensions, every list of that size, cells `>= 10` or 0 (an invariant direction,
then `dl` 0), `dl >= 0`, `dl` within `domain_size`.

## `Amr` (`amr.hpp`)

| Field | What |
|---|---|
| `max_nbr_levels` | 1 if missing; boxes: 1 + the levels given boxes |
| `smallest_patch_size` | per dimension or one for all, 3 unless given: `> 2`, at most the cells |
| `largest_patch_size` | per dimension or one for all, if given: at least `smallest_patch_size`, at most the cells |
| `nesting_buffer` | per dimension or one for all, 1 unless given, if levels past 0 may exist (else dropped): `>= 1`, at most half `smallest_patch_size`, at most the cells |
| `tag_buffer` | 1, `>= 0` |
| `clustering` | `tile` or `berger` |
| `refinement_order` | 2 (linear prolongation), the only one |
| `refinement` | a `OneOf`: `boxes` (`levels`: per level from 0 the boxes of it refined, `lower` / `upper` per dimension) or `tagging`: `method`, the models' criterion by name; `quantities`, each a `name`, its `threshold` (0.1) and the criterion's `parameters` (`name`, `value`), none: the model's default quantity at `threshold` (0.1); `tag_boxes`, per level from 1 its boxes in that level's cells, supplied for initialization (fewer levels than `max_nbr_levels`). Boxes need `lower` at most `upper`; thresholds and parameters finite |

`resolved(amr, grid)`: for a resolved grid.

```cpp
auto const grid = damn::input::resolved(damn::input::Grid{.cells = {200, 100}, .dl = {.4, .4}});
damn::input::Amr amr{.max_nbr_levels = 3};
amr.refinement.set<damn::input::Refinement::tagging>({.threshold = .2});
amr = damn::input::resolved(amr, grid); // smallest_patch_size {3, 3}, nesting_buffer {1, 1}
```

In YAML: `refinement: {mode: tagging, threshold: .2}`.
