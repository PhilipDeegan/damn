# Clusters

`inc/damn/core/data/clusters.hpp`: how a level's patches are grouped into clusters, a
cluster's patches worked on together. `ClustersSpec` is a `OneOf` (doc/core/one_of.md) over
`ClustersMode`, a DAO per mode:

| Mode | DAO | A cluster |
|---|---|---|
| `patch` | `ClustersPatch` | a patch |
| `all` | `ClustersAll` | every patch of the level |
| `blocks` | `ClustersBlocks{cells = 64}` | the patches whose lower corners are in one block of `cells^dim` of the level's cells (floored, so across 0 too), whatever their extents |
| `coupling` | `ClustersCoupling{margin = -1, lag = 0, retune = 0}` | two, by the finer level: the patches it reads (and `margin` cells more), then the rest |

- `cluster_key(spec, box, i)`: patches with equal keys are one cluster. A null spec gives a
  patch each. In mode coupling every key is the same: the client splits by the finer level,
  which a patch's box does not tell.
- `storage_key(spec, box)`: the storage a patch's data is in, its cluster's in modes all and
  blocks; in modes patch and coupling, or with no spec, one for the level (storage per patch
  would multiply the allocations and launches).
- `ClustersCoupling`'s `margin`, `lag` and `retune` are for the client's stepping: the cells
  kept beyond what the finer level reads (-1: the client's default), the stages the rest may run
  behind the first cluster, and how often to time both ways and keep the faster (0: off).
  `validate()` checks their ranges, as `ClustersBlocks::validate()` checks `cells` (1 to the largest `int`).

A patch's layout points at its level's spec (`PatchLayout::clusters`,
doc/core/data/grid/patch_layout.md).

Tests: `tst/damn/core/data/test_clusters.cpp`.
