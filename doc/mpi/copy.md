# Copies over MPI (`mpi/copy.hpp`)

`damn::mpi::copy` does the same copies as `damn/amr/copy.hpp` (`doc/amr/copy.md`), between
patches of any rank. It is collective over the ranks holding the level's patches.

```cpp
damn::mpi::copy(damn::amr::fill_ghosts, neighbours, damn::amr::same_names("Bx"), level_data);
```

The resources are reached through `access`, after the level data: `amr::by_name` (the default),
or accessors one per pair, as in `damn::amr::copy`. `amr::same_names("Bx", "rho")`: each field
into the field of the same name.

`copy` and `Copy` take a `CopyDAO` (`mpi/copy_dao.hpp`): an `amr::CopyDAO` (`doc/amr/copy.md#arguments`)
and the communicator (`comm::world()` by default). Or the leaves as plain arguments in order
(`op, n, pairs, ld[, access[, comm]]`), or an amr copy's DAO and a communicator, the DAO deduced
from them (`MKN_KUL_DAO_FN`, `doc/core/def.md`). `Copy`'s template argument is its `CopyDAO` type.

## Messages

Every rank plans the same pieces from the same global patch list. So a message holds the pieces'
data only, in plan order, with no headers: one message per peer rank and copy. A message that
does not match the receiver's plan is an error.

## Steps

| Step | What |
|---|---|
| 1. send | outgoing pieces packed per peer and sent (`comm::send`) |
| 2. local | sums' and maxes' local pieces read into the plan's buffer |
| 3. receive | per peer with pieces for this rank: received, its pieces located in the message |
| 4. moves | per destination patch once its pieces are here: ghosts assigned (local, then received), maxes (received, then local), sums folded in a fixed order (`damn::amr::detail::fold_group`); sends waited for |

Leaving items keep whole steps: local items appended, then each peer's message probed (its size
varies), received and unpacked, then each destination resource once (`cell_items::appended`).

A destination's moves wait for its own sources and every message holding them to be read, so
sums and maxes use the values from before the copy, and run in the same order for any arrival
order, so the bits are the same. They are independent per destination: with sibling threads
(`ThreadPool::Layout::siblings`) they run there, otherwise on the copying thread.

## On the device

Resources on the device (`doc/amr/device_copy.md`) never go through the host:

| Step | What |
|---|---|
| 1. receive | a receive posted per peer, into the plan's device receive buffer: a field message's size is the plan's |
| 2. send | the outgoing pieces packed into the device send buffer (one launch), a send per peer |
| 3. wait | for the receives; a message of another size than the plan's is an error |
| 4. finish | ghosts assigned, sums and maxes folded, local and received pieces in one launch; sends waited for |

MPI is handed device pointers, so it must be GPU aware (`MPIX_Query_cuda_support`,
`MPIX_Query_rocm_support`): a copy with messages throws otherwise. Messages are the host path's
bytes. Leaving items move as columns, a counts message before their blocks:
`doc/amr/device_items.md`.

## In flight

`damn::mpi::Copy` is `damn::mpi::copy` spread over the level's work, so messages go while
patches still compute (`damn::mpi::copy` is a `Copy` finished at once):

```cpp
damn::mpi::Copy c{damn::amr::sum_borders, n, pairs, ld};
pool.patch_exec(n_patches, make_view, work,
                damn::core::ThreadPool::PatchHooks{.order   = c.remote_first(),
                                                   .on_done = [&](auto i) { c.done(i); },
                                                   .idle    = [&] { c.poll(); }});
c.finish();
```

| Call | What |
|---|---|
| `remote_first()` | the local patches feeding other ranks first, then the others, each in index order: a dispatch order |
| `done(i)` | local patch `i`'s sources are final: each peer whose pieces all come from done patches is packed and sent (step 1 for that peer, the same message as `copy`'s), its local pieces read (step 2), and the destinations now ready moved (step 4) |
| `poll()` | the messages that have arrived are received, and the destinations now ready moved |
| `finish()` | the peers not sent yet: every message packed, then sent (a packing failure sends none of them); then the patches not done, the messages not received, and the moves waited for |

A destination is written once it, its sources and its messages are ready, in the same order as
`copy`, so the result is the same bits. From `done(i)` until `finish()` returns, patch `i` is the
copy's: nothing else reads or writes it.

The schedule (per peer its pieces, per local patch the peers it feeds) is built once per plan
and kept in it (`plan.in_flight`), with the per copy state, so a step does not allocate. One
`Copy` is in flight per rank at a time, and a second `Copy` throws. Its comm calls come from one thread (`Threads::funneled`), the one dispatching work.

On the device, one launch packs every piece, so `done` and `poll` do nothing and `finish` runs the
whole device copy. The constructor only decides the side (from the resources', a mix throws
there); a plan's device table, the resources' addresses, is made by its first `finish`, after the
work, and kept: the plan's resources stay where they are from then on.

`simulate_latency(fn)`, for benchmarks on one node, where shared memory delivers at once: a
message from `peer` counts as received `fn(peer, bytes)` seconds after this rank first sees it
(probed). `poll` leaves it until then, `finish` sleeps until then.

## Outbox

`mpi/outbox.hpp`: what a lane of copies keeps beyond any one `Copy`, a channel per communicator.

Every copy's messages use `copy_tag` (device items: their counts `copy_counts_tag` first) on the
communicator it is given, host or device alike, and are matched by peer and tag: every message a
finished copy posted was received by its peer's copy. A channel counts, per peer and tag, the
messages posted and received.

A `Copy` that ends unfinished (destroyed without `finish()`: an exception) parks the sends it
posted, their buffers moved out of the plan, in its channel until MPI is done with them (room
for them kept when it was made: its destructor allocates nothing), so the next copies reuse no
buffer a send still reads. If it had a peer not sent to, or a message not received, its channel
is broken: the next `Copy` on it throws, since it would match those messages. Abandoned within a
device copy's exchange, its channel is lost: what it posted is not known.

`damn::mpi::reset(comm)`, collective over `comm`, on every rank, broken or not: the ranks share
their counts, each receives and drops the messages still owed to it, waits for its parked sends,
and the channel is clean again. A lost channel on any rank throws on every rank (a fresh job).

Going on after a copy is abandoned needs every rank to know: a rank still in its `finish()` waits
for messages the others will not send, and a peer may already have applied what an abandoning
rank sent before it failed. Agreeing on a step's failure is the caller's; `reset` then retires
what the abandoned copies left.

A channel is found by its communicator's MPI handle, and MPI gives a freed communicator's handle
to the next one: an attribute deleted with the communicator drops its channel then (with parked
sends, once MPI is done with them, at a later `open`), so the next starts clean and freed
communicators leave nothing behind.

Lanes are priorities of copies (`Lane`), a channel per communicator each. One today, `level`: a
level's step's copies. Coupled and far lanes (the coupled clusters' copies first, the far ones'
behind, joined at the final coarsen) come with the clusters' schedule, each on its own
communicator.
