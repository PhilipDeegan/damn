# Communication between ranks (`damn/comm/`)

`damn::comm` is how ranks talk. Call sites name what they exchange, never the transport: the
backend is chosen per build, so the same call can go over MPI or, later, NCCL / RCCL
(PhilipDeegan/damn#150). Only `damn/comm/mpi/` calls MPI.

| Header | What |
|---|---|
| `comm.hpp` | `Comm` (the world by default; `node()`: the ranks sharing this rank's memory), `init`, `finalize`, `rank`, `size`, `barrier`, `abort`, `thread_level` |
| `reduce.hpp` | `all_reduce(span, Op)`, `reduce_to(root, ...)`, `max`, `min`, `sum`, `any`, `all` |
| `gather.hpp` | `all_gather(value)` one per rank (scalars, arrays, trivially copyable structs, strings, vectors), `all_gather_flat`, `all_gather_spans`, `gather_flat_to(root, ...)` |
| `broadcast.hpp` | `broadcast(value, root)`, `broadcast_from(root, fn)`: `fn` runs on root only |
| `exchange.hpp` | point to point: `send`, `receive`, `wait_all`, `done`; messages of a size the receiver does not know: `probe(peer, ...)` (its size, or none yet), `receive_message(peer, ...)`, `receive_any(...)` |
| `node.hpp` | `hostname`, `is_node_leader` |

Every collective takes a `Comm const&`, the world's when left out.

```cpp
auto const sizes = damn::comm::all_gather(local.size());
auto const dt    = damn::comm::min(local_dt);
auto send        = damn::comm::send(buffer, peer, tag);
damn::comm::receive_message(peer, tag, received); // probed: resized to the message
damn::comm::wait_all(std::span{&send, 1});
```

## Backends

| Backend | Carries |
|---|---|
| MPI (`comm/mpi/`) | everything: control, host data, device data where MPI is device aware (`takes_device_buffers()`), probed messages |
| NCCL / RCCL | device data of known sizes, where built (not yet) |

Types go to MPI as their own datatype (`mpi::Native`: double, float, the integers, char, byte),
a `std::array` of one as that many, and any other trivially copyable type as its bytes.
Reductions take native types only.

`Comm::mpi()` gives the MPI communicator to MPI's own clients (parallel HDF5).
