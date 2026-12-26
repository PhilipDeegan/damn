# Executor (`exec/executor.hpp`)

`Executor` runs task graphs on worker groups while the calling thread drives them. It is the
scheduling half of a step whose levels and clusters overlap: compute on workers, MPI on the
calling thread (`Threads::funneled`: one thread makes MPI calls), deferred work beside whatever
the step waits on.

## Graphs

`TaskGraph::add(fn, {.priority, .group, .runs})` adds a task, `after(task, dep)` orders two. A task
runs once its dependencies are done; among ready tasks, the lowest `priority` first, then the
most costly (`cost`, an estimate in any unit, 0 by default), submission order on ties. `runs`:

| `Runs`  | where                                                                 |
|---------|-----------------------------------------------------------------------|
| `group` | a thread of its `group` (or of a group that `also` takes it)          |
| `main`  | the calling thread (MPI posts and receives)                           |
| `poll`  | `add_poll(fn)`: the calling thread, re-run until `fn` returns `true`  |

## Groups

Each `WorkerGroup` is a kind of thread: `threads` of them, a queue of their own, an OS `nice`
added to each (Linux, per thread: a positive `nice` makes a group yield the cores to the others,
for deferred or background work), and `also`, groups whose tasks its threads take when its own
queue is empty. A thread takes another group's task the other way round: the least costly of
its most urgent priority, and none costing more than its group's `also_cost` (infinite by
default), so it is back to its own work soon; its own group takes the costly ones first, so a
phase's tail is short (`cheapestUnderTheCapToOthers`). A group of 0 threads runs its tasks on the
calling thread, in priority order.
With every group at 0 threads, a run is the synchronous reference: the same results in any
other configuration (`threadsChangeNothingButTime`).

## Driving

`submit(graph)` queues what is ready and returns a `Run`. The calling thread then drives:

- `wait(run, tasks)`: until those tasks are done; the rest of the run goes on after it returns
  (deferred work outliving a level's substeps). `wait(run)` is all of it.
- `progress()`: the pending polls once each, then the main tasks ready, without waiting: a poll
  that keeps returning `false` is called once per `progress()`.

Each round of the calling thread calls every pending poll once, lowest `priority` first
(submission order on ties), then runs the first ready main task: polls are not ordered against
main tasks. `Run::done(task)` and `Run::finished()` may be asked from any thread while the run
goes on; a task seen done has its writes visible.

Between rounds with nothing to run, the calling thread blocks on a condition variable, up to
`poll_interval` while polls are pending; it never spins a core. A task's exception stops the
tasks after it and is rethrown by `wait` once the run's running tasks have ended.

Wake-ups are what a thread costs between tasks (a futex each, contended when many sleep on one):
the calling thread is told only when a task its innermost `wait` waits for finishes, a main task
or poll is ready, or a run fails, not on every task; a readied task wakes a worker only if one
sleeps and none is already told, and a submitted graph wakes as many as its ready tasks can keep
busy, every sleeper in one call when it can use them all. A `wait` counts its tasks not done, so it knows it is done
without scanning them; a nested `wait` takes over any it shares with an outer one.

## Fan out

`fan_out(n, fn, meanwhile)` (`exec/fan_out.hpp`): `fn(k)` for every `k < n` as tasks of the group
`fan_out_to()` names (its owner sets it, `{.executor, .group, .tasks}`, and unsets it before the
executor goes), at most `tasks` of them (runs of consecutive `k`), the driving thread running
`meanwhile()` (receiving messages) and then waiting. With none installed, inside a task (not the
driving thread) or `n < 2`: `meanwhile()` then `fn(k)` in order. Loops over patches or pieces call
it once, whoever runs them: damn's refine (a fine patch a `k`), coarsen (a group of pieces a `k`:
those writing a coarse point in common, such as a primal value on two fine patches' shared edge,
in plan order) and local copies (a destination a `k`, its pieces in plan order: corners overlap)
(`fanOutRunsEachOnce`).

Without an executor, `fan_out_to()`'s `run` can take the same runs instead (after `meanwhile()`):
`run(n, task)` runs `task(t)` for every `t < n` and returns once they have, rethrowing a task's
exception. `ThreadPool::fan_out_run` is one, on the thread pools: helper tasks on the pools and the
calling thread claim the runs in turn; every one runs, the first exception rethrown after. It waits
for its own runs only, not for the pools, and keeps its own exceptions: a task the caller gave
`async()` and has not `sync()`ed yet is neither waited for (it may wait on the caller) nor has its
exception taken (`sync()` rethrows it) (`fanOutWaitsForItsOwnWorkOnly`). Where the pools cannot take
them it runs them in order on the calling thread, and stops at the first exception: in one of the
pools' own tasks (`ThreadPool::in_task()`) or on any pool's thread (a task submitted to a pool
directly: waiting on the pools would wait on itself), within a `patch_exec` or `tile_exec` on this
thread (its `make_view` or hooks: `patch_exec` does not nest), or with one thread in all
(`fanOutRunsOnThePools`, `fanOutInlineWithinADispatch`).

`amr::allocate_concurrently(level, rank, make)` (`amr/level_data.hpp`) makes a level's patch data
this way: `data[i] = make(i, patches[i])` as `fan_out`'s tasks, the prototype
`make(npos, Patch{})`; `make` may share only what it reads (`allocatesConcurrentlyTheSameData`).
`MemoryMonitoring`'s counts, which particle arrays update as they are made, take a lock.

## Granularity

A task should cost well above what the executor adds to it (`overheadPerTask` prints it: queueing
independent tasks, and handing a chain over between threads), and a phase should have a few tasks
per worker, so its tail is short. Operations too small for a task of their own (a cluster's old
fields copied at its step's start) run inside the next task of the same cluster.

## Tests

`tst/damn/core/exec/test_executor.cpp` stands in for work with `spin(d)`: arithmetic until a
deadline, a busy core as CPU monitors and the scheduler see real compute (a sleep would not
occupy a core). Tasks are 100-300 ms, so timing checks hold to 20%: makespan against the bound,
a chain waited on while a `nice` group works beside it, a poll answering while every worker
computes.
