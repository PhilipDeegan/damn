# Suboptimal paths (`suboptimal.hpp`)

`DAMN_SUBOPTIMAL("what")` marks a step done the slow way for now: a host step in a device path, a
launch per item that could be one, staging through host memory. It lets a path work end to end
before every step of it is as it should be, without losing track of the steps still to do.

```cpp
void settle(auto& tiles)
{
    DAMN_SUBOPTIMAL("settle: a move_chunks per tile and neighbour, unfused");
    for (auto& tile : tiles) ...
}
```

- **In the source**: `git grep DAMN_SUBOPTIMAL` lists every step still to do. The marker is the
  list: there is no other to keep up to date.
- **Without `NDEBUG`**: the step runs. The first time a site is reached in a process it writes
  `suboptimal: what (file:line)` to `std::cout`, so a test or a run shows the slow steps it went
  through.
- **With `NDEBUG`**: the site throws `damn::SuboptimalPath` with the same text, each time it is
  reached. A release build, as benchmarks are, never runs an unfinished path.
- **Timed**: the marker opens a `DAMN_LOG_SCOPE(2, "suboptimal: what")` over the rest of its
  scope, so a timed run shows what each slow step costs.

`what` is a string literal. The marker is a statement of its own, in the scope of the slow step
(its timer lasts to the end of that scope); a site on the device is a host step by definition,
so it is never in device code.

A path is done when no marker is left in it. A test of it can check that by running it in a
release build.
