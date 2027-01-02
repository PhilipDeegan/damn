# HDF5 files (`hdf5/h5_file.hpp`)

`HighFiveFile` is an HDF5 file through HighFive. It opens serially or in parallel (MPI-IO over the world, `damn::comm::world().mpi()`),
and reads and writes datasets (flat, nested vectors, chunked, resizable) and attributes.

## Every rank creates everything

HDF5 needs every rank to create every dataset and attribute, collectively. The `*_per_mpi`
functions gather paths, sizes and values with `damn::mpi`, so each rank creates all of them,
then writes only its own. A rank with nothing to write passes a size of 0 (datasets) or an empty
path (attributes) and still takes part. Similar sized paths on every rank are best.

Missing parent groups are created on the way: HighFive does not.

## Metadata cache

A parallel file (MPI-IO or subfiling) has a fixed metadata cache, the same on every rank
(`FixedMetadataCache`): 128 MiB, the largest HDF5 takes, never resized. Serial files keep HDF5's
default.

- A collective creation reads the metadata it needs on one rank and broadcasts it to the ranks
  that do not hold it. HDF5's default adaptive cache resizes on each rank's own accesses and
  evicts, as it does, entries not used for a while, collectively read ones too. The ranks read and
  write their own patches between creations, so they resize at different times: a rank missing
  an entry waits in its broadcast while the others are past it, and the file hangs.
- With no resize there is no eviction by age: the ranks evict the same entries only while the
  cache has room for what they read.
- The limit: once the collectively read entries pass 40 % of the cache (about 51 MiB; 80 % with
  collective metadata reads on), HDF5 (1.14) takes the collective mark off half of them, and
  evictions for room may then take them, differently on each rank. A file of very many datasets
  could still hang; not reproduced.
- The cost: about 8 kB per dataset, per rank and open file. 128 MiB is HDF5's soft limit: the
  cache may hold more.
- Test: `HighFiveFile.ranksCreateTogetherAfterUnevenReads` (`tst/damn/hdf5/test_h5_file.cpp`),
  300 patch datasets created together, then 40 000 reads on one rank alone, then 300 more. With
  the adaptive cache it hangs on 2 and 4 ranks.

## Subfiling

HDF5's subfiling VFD can write parallel files as several subfiles.

| Setting | Effect |
|---|---|
| `DAMN_H5_SUB_FILES=<n>` | `n` subfiles per file, `n` the stripe count; 0 or unset: MPI-IO |
| `H5FD_SUBFILING_STRIPE_SIZE`, `H5FD_SUBFILING_IOC_PER_NODE`, `H5FD_IOC_THREAD_POOL_SIZE` | HDF5's own; otherwise its defaults (one I/O concentrator per node) |

- The I/O concentrators are threads calling MPI, so MPI must run at `MPI_THREAD_MULTIPLE`:
  `mpi_thread_multiple_required()` tells whoever starts MPI.
- Asked for and not possible (HDF5 without the VFD, MPI below `MPI_THREAD_MULTIPLE`): opening the
  file throws, saying why.
- Subfiled files are read through the same driver, or merged first with HDF5's `h5fuse`.
