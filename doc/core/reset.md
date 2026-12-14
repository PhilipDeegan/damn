# Reset (`reset.hpp`)

A reset puts what damn owns back as it was before setup: its threads joined, its memory released,
nothing left for static destruction. Setup starts again after it (`init_graph`,
`ThreadPool::configure`), as phlop's scope timer starts again after `reset_scope_timing`. A
program calls it between runs in one process, and before `MPI_Finalize`, so no thread outlives
MPI.

Resets are a tree. A leaf resets one context, a node its children in order:

| Call | Header | Resets |
|---|---|---|
| `damn::reset()` | `damn/reset.hpp` | the tree |
| `damn::core::reset()` | `damn/core/reset.hpp` | every `damn::core::Reset` id, in declaration order |
| `damn::core::reset<Reset::graph_threads>()` | `damn/core/exec/reset.hpp` | the work graph's threads (`GraphWorkers`) |
| `damn::core::reset<Reset::pool_threads>()` | `damn/core/exec/reset.hpp` | the patch thread pools (`ThreadPool`) |

A program using a part of damn calls that part's node or leaf. A namespace's ids are an enum
(`reset_ids.hpp`), its leaves `requires` overloads on the id, each in the header of what it
resets. A node walks its enum with `for_each_id<E>` (the values 0 .. `E::count` - 1): the
declaration order is the reset order, threads first, as a joined thread touches nothing after.

damn's singletons (`GraphWorkers::INSTANCE()`, `ThreadPool::INSTANCE()`) are function-local
statics in headers: a shared library loaded on its own (a python module, `RTLD_LOCAL`) has its own
copy where they bind as global symbols (`nm -D`: `B`), and shares one where they bind as
`STB_GNU_UNIQUE` (`u`). A reset is idempotent, so a host resets every library it loaded
(plamn: each simulator module), and either way every copy is reset.

## Session (`damn/session.hpp`)

A program that never calls `damn::reset()` leaves its threads to static destruction, which runs
in the reverse of the order the statics were made. A thread pool made before phlop's scope timer
is then destroyed after it, and each of its threads, as it exits, hands its timings to a timer
already gone (a use after free).

`damn::Session` is the reset left to that order, safely. One per binary at file scope (a python
module's source, a test's), it makes phlop's scope timer, the thread pools and the graph workers
in its constructor, so it is destroyed before them, and its destructor calls `damn::reset()`:

```cpp
namespace
{
auto const session = damn::make_session(); // after any static that configures the pools
} // namespace
```

`make_session()` returns it in a `std::unique_ptr`; one that cannot be made, at import, is said and
the process aborts there.

An explicit reset before then (between runs, before `MPI_Finalize`) is unchanged; the session's
is then a no op, a reset being idempotent.
