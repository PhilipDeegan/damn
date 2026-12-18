# Build macros (`def.hpp`)

## DAO overloads: `MKN_KUL_DAO_FN`

A function taking a parameter set as a DAO, `fn(Dao const&)`, is also callable with the DAO's
members as plain arguments, `fn(args...)`: mkn.kul's `MKN_KUL_DAO_FN(ret, fn, Dao)`
(`mkn/kul/dao/fn.hpp`, mkn.kul's `doc/mkn/kul/dao.md`) writes that overload. Call sites then pass
plain arguments and need not know the DAO. In damn:

- `ret` is `decltype(auto)` where `fn` is a template (its return type names template parameters
  the overload does not have), `[[nodiscard]] decltype(auto)` (or `MKN_KUL_FN_SIG_RET
  decltype(auto)`) where `fn`'s result is the point of calling it, and `void` for steps.
- A DAO of DAOs takes its nodes' members flat (brace elision): a tree of parameter groups, each at
  most three wide, filled from one argument list (`amr/copy_dao.hpp`). Code filling one flat
  outside the macro (a forwarding constructor) sits between `MKN_KUL_DAO_ELISION_BEGIN` and
  `MKN_KUL_DAO_ELISION_END`.
- `Dao` is a template name; its template arguments come from aggregate deduction (C++20), or from
  deduction guides where nested nodes need them. Each template argument must appear in some
  member's type, or a guide must give it.
- A DAO used on the device holds views, not references.

## Inlining

`DAMN_ALWAYS_INLINE` and `DAMN_LAMBDA_ALWAYS_INLINE` are aliases of mkn.kul's
`MKN_KUL_ALWAYS_INLINE` (a function) and `MKN_KUL_LAMBDA_ALWAYS_INLINE` (after a lambda's
parameter list), until their users move to kul's. kul's `MKN_KUL_INLINE_CALL` inlines a call.
`[[nodiscard]]` is kul's `MKN_KUL_FN_SIG_RET`; damn has no macro of its own.

## Debug checks

| Macro | On when |
|---|---|
| `DAMN_DEBUG_DO(...)` | not `NDEBUG`, or `DAMN_FORCE_DEBUG_DO`: light checks |
| `DAMN_SUPER_DEBUG_DO(...)` | `-DDAMN_SUPER_DEBUG` (1; `=0` off), in any build, `-g 0` too: heavy checks (whole level sums, per stage invariants) |
| `DAMN_ASSERT(...)` | unless `DAMN_UNDEF_ASSERT`: CUDA can fail to compile with assertions |
