# A field as a resource

`inc/damn/amr/field_resource.hpp` presents a field to damn's schedules (copies, refines,
coarsens, regrids, checkpoints) as a `BoxData` resource: `field_resource<gw>(field)`, a small
handle over the field made on the fly in a `for_each_resource`, its values on the field's nodes
(its centering, found by ADL) with `gw` ghost nodes each side.

- A C ordered field (not tiled) also gives `damn::hdf5`'s checkpoints its buffer (`box_span`):
  its values over its ghost box, written and read in place.
- In unified memory, same rank copies run on the device over that `box_span`.
- Checkpoints hold a field's ghosts too (`checkpoint_box`): a refined level's level ghosts were
  filled from the coarser level before its synchronization, so they cannot be rebuilt bit for
  bit on load.
- Tiled fields are not resources themselves: their untiled temporaries are (untiled.md).
