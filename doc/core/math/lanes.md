# Lanes and fixed rounding

## Lanes

`inc/damn/core/math/lanes.hpp`: lanes of doubles and the operations a per-particle or per-cell
kernel does on them, one policy per kind. Code on lanes names the policy, never the library:

| Policy | What |
|---|---|
| `lanes::Plain<L>` | fixed arrays, loops the compiler may vectorise; every build |
| `lanes::Avx<L>` | mkn.avx's lanes, `L` of its widths (2, 4, 8); a build with it (`damn::CompileOptions::WithMknAVX`), else a compile error |
| `lanes::Build` | the build's: `Avx` at mkn.avx's widest, else `Plain<8>` |

Each has `bc`, `load`, `store`, `mask_load`, `mask_store`, `lt`, `gt`, `not_`, `any`, `select`,
`abs`, and `load_cells` / `store_cells` (a column of `int` cells as lanes); `V`'s arithmetic,
`floor` and `abs` are found by argument-dependent lookup.

## Fixed rounding

`inc/damn/core/math/fixed_fma.hpp`: sums of products rounded by one rule, not the compiler's. With
FMA contraction (gcc's default for C++ with `-march=native`) a product may or may not be fused with
its sum, differently per inlined copy of a loop, so the same sum can end an ulp apart in two call
sites.

- `mul_add(a, b, c)`: `a*b + c` fused where the hardware has FMA (`DAMN_HAVE_FAST_FMA`), the plain
  expression otherwise (`std::fma` there is a slow library call).
- `sum_of_products(a, b, c, d)`: `a*b + c*d`, `a*b` rounded first and `c*d` fused.

Tests: `tst/damn/core/math/test_lanes.cpp`.
